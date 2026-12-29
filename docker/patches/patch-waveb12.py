#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Wave B12 (`r18-waveb12`) lossless SM120 serving optimizations on top of nemochonk-vllm:r17-waveb11.

Idempotent, Level-2 sleep/wake safe, CUDA-graph safe, Dynamo (`@support_torch_compile`)
safe, strict fail-closed, env-gated patch script for Mistral 5 NemoChonk-Nano-95B-A7B
on flan (2x RTX 5090, SM120, TP=2, MTP=3, FITQ 2.0 3.15bpw, NVFP4 KV cache):

1. Target 1 — `models/mistral/mistral_large5/nvidia/flan_ml5_1m.py` (7 hunks):
   - Track 1 MXFP8 `M=64` threshold: raise `_FAST_MXFP8_LARGE_M_MAX_ELEMS` default
     from `18874368` to `28311552` so `N=9216, K=3072` hits Track 1's `BM=64 BN=64`
     SM120 kernel at `M=64`.
   - Track 6 `FLAN_ML5_PCIE_BULK_BUF_MIB` default `8 -> 16` (`slot_bytes = 8 MiB`,
     `pipe_cap = 8 MiB` -> `[1536, 3072]` BF12 `7.17 MiB` fits in 1 chunk / 1 slot).
   - Register `FLAN_ML5_PCIE_PREFILL_PINGPONG` & `FLAN_ML5_PCIE_FUSED_MTP_AR_NORM`
     in `_pcie_bulk_any_feature_enabled()`.
   - Add `use_pcie_fused_mtp_ar_norm()` and `flan_pcie_tp2_ar_add_rmsnorm(...)`
     wrapping `ws.ar_add_rmsnorm` for `0 < M <= 64`, `H % 8 == 0`, `H <= 49152`.
   - Upgrade `flan_pcie_tp2_all_reduce_bf16_dma_submit/finish` and
     `flan_pcie_tp2_all_reduce_wide_dma_submit/finish` for Track 6's 2-slot FIFO
     queue (`can_submit_async_*`, per-token `async_bf16_metas`, `slice_offset`/`slice_rows`).
   - Add `use_pcie_prefill_pingpong()`, exact BF12 1-slot sizing helpers
     (`flan_pcie_tp2_bf16_fits_one_slot`), and `flan_pcie_tp2_can_pingpong_split`.

2. Target 2 — `models/mistral/mistral_large5/nvidia/gdp.py` (6 hunks):
   - Import `prepare_chunk_indices` and `PAD_SLOT_ID`.
   - Add `@tensor_cache _householder_chunk_indices` (computes FLA chunk_indices once
     per step across all 32 GDP layers) and `_use_flan_gdp_prefill_b12_conv()`.
   - Pass cached `chunk_indices` into `chunk_gated_delta_rule` in both
     `gated_delta_net_prefill_fused` and `gated_delta_net_prefill`.
   - Track 5A fused width-4 `gdp_prefill_conv1d_expand_l2norm_sm120` in
     `MistralGDPAttention._forward_non_spec` for pure prefill (`num_decode_tokens == 0`,
     `checkpoint is None`, `conv_kernel_size == 4`), skipping standalone
     `causal_conv1d_fn`, with clean Wave B11 fallback on any ineligible case.
   - Extract `MistralGDPAttention.forward_pre_oproj(...) -> (output, norm_gate)`
     keeping `forward(...)` intact.

3. Target 3 — `third_party/flash_linear_attention/ops/chunk.py` (2 hunks):
   - Track 5B/5B+ WY dispatch (`FLAN_ML5_GDP_PREFILL_B12_WY_MODE`, default `2`):
     `2` -> ultra-fused `gdp_prefill_kkt_inv_recompute_wu_sm120` (4 Triton launches
     -> 1 SM120 CUDA kernel), `1` -> `gdp_prefill_merge_inv_recompute_wu_sm120`,
     `0` -> legacy Triton, with single `prepare_chunk_indices` guarantee.

4. Target 4 — `models/mistral/mistral_large5/nvidia/sparse_mqa.py` (1 hunk):
   - Extract `MistralSparseMQAAttention.forward_pre_oproj(...) -> attn_output`,
     keeping `forward(...)` intact.

5. Target 5 — `models/mistral/mistral_large5/nvidia/mtp.py` (4 hunks):
   - Register Dynamo-safe `torch.ops.vllm.mistral_large5_mtp_ar_add_rmsnorm` fusing
     TP=2 PCIe AR + residual add + RMSNorm for decode (`0 < M <= 64`) with exact
     non-mutating fallback for prefill (`M > 64`) / disabled / unavailable.
   - Wire `fuse_mtp_ar` into `MistralLarge5MTPModel` & `MistralLarge5MTPDecoderLayer`
     at `eagle_linear -> input_layernorm`, `self_attn -> post_attention_layernorm`,
     and dense `mlp -> model.norm`; explicitly all-reduce `x` in `forward_cache_only`
     when `not self.eagle_linear.reduce_results`.

6. Target 6 — `models/mistral/mistral_large5/nvidia/routed_moe_overlap.py` (1 hunk):
   - Add `RoutedMoEOverlap.can_submit_async_routed_ar_1slot(...)` pre-check helper.

7. Target 7 — `models/mistral/mistral_large5/nvidia/wide_residual.py` (1 hunk):
   - Extract shared `_can_use_fused_wide_reads`, `_prepare_wide_read_args`, and
     `_unpack_wide_read_outputs` helpers reused by `wide_reads`,
     `wide_reads_moe_overlap`, and `model.py`.

8. Target 8 — `models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py` (2 hunks):
   - Register Dynamo-safe `torch.ops.vllm.mistral_large5_block_tail_pp` executing:
     * Subcase A1 (Dense MLP eager prefill): exact 6-step 2-slot strict-FIFO ping-pong.
     * Subcase A2 (Routed MoE + overlap eager prefill): exact 11-step 2-slot strict-FIFO
       ping-pong (`mix0, mix1, routed, sh0, sh1`) without splitting FITQ2 or epilogue.
     * Case B (Decode CUDA-graph capture/replay & any fallback): 100% exact Wave B11
       single-batch sequence.

9. Target 9 — `models/mistral/mistral_large5/nvidia/model.py` (3 hunks):
   - Register `MistralLarge5DecoderLayer` under `f"{prefix}.block_tail_pp"` in
     `compilation_config.static_forward_context` and route static fused wide-AR
     post-mixer tail through `forward_pre_oproj` + `mistral_large5_block_tail_pp`
     with zero Dynamo graph breaks or SymInt branching.

10. Target 10 — `models/mistral/mistral_large5/nvidia/gdp_decode_prep.py` (1 hunk):
    - Astra exact split-K shrink (`FLAN_ML5_GDP_PREP_EXACT_SPLITK`, default `"1"`):
      shrinks `split_k = triton.cdiv(num_chunks, num_k_blocks)` (`16 -> 12` at
      `hidden=3072`), eliminating 512 dead GEMM CTAs/step and flipping `EVEN_K=True`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import py_compile
import sysconfig

EXPECTED_TARGET_COUNT = 10
EXPECTED_HUNK_COUNT = 28


def apply_hunk(
    path: Path,
    old: str,
    new: str,
    *,
    marker: str,
    desc: str,
    alt_olds: tuple[str, ...] = (),
) -> bool:
    text = path.read_text()
    if marker in text:
        print(f"[SKIP] {desc} ({path.name})")
        return False
    matched_old: str | None = None
    for candidate in (old, *alt_olds):
        if candidate in text:
            cnt = text.count(candidate)
            if cnt != 1:
                raise RuntimeError(
                    f"Multiple matches ({cnt}) for {desc} in {path}"
                )
            matched_old = candidate
            break
    if matched_old is None:
        raise RuntimeError(f"Target not found for {desc} in {path}")
    path.write_text(text.replace(matched_old, new, 1))
    print(f"[OK]   {desc} ({path.name})")
    return True


def _resolve_vllm_file(vllm_root: Path, *candidates: str) -> Path:
    for rel in candidates:
        p = vllm_root / rel
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"None of {candidates} found under {vllm_root}"
    )


def patch_all(vllm_root: Path) -> list[Path]:
    touched: list[Path] = []

    # =========================================================================
    # Target 1: models/mistral/mistral_large5/nvidia/flan_ml5_1m.py (7 hunks)
    # =========================================================================
    flan_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/flan_ml5_1m.py"
    )
    touched.append(flan_py)

    # H1: Track 1 MXFP8 M=64 large-M element ceiling (18874368 -> 28311552)
    apply_hunk(
        flan_py,
        old="""_FAST_MXFP8_LARGE_M_MAX_ELEMS = int(
    os.environ.get("FLAN_ML5_FAST_MXFP8_LARGE_M_MAX_ELEMS", "18874368")
)""",
        new="""_FAST_MXFP8_LARGE_M_MAX_ELEMS = int(
    os.environ.get("FLAN_ML5_FAST_MXFP8_LARGE_M_MAX_ELEMS", "28311552")
)""",
        marker='os.environ.get("FLAN_ML5_FAST_MXFP8_LARGE_M_MAX_ELEMS", "28311552")',
        desc="flan_ml5_1m: raise _FAST_MXFP8_LARGE_M_MAX_ELEMS default to 28311552",
    )

    # H2: Register FLAN_ML5_PCIE_PREFILL_PINGPONG & FLAN_ML5_PCIE_FUSED_MTP_AR_NORM
    apply_hunk(
        flan_py,
        old="""        or (
            os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") == "1"
            and os.environ.get("FLAN_ML5_PCIE_ASYNC_PREFILL_DMA", "1") == "1"
        )
    )""",
        new="""        or (
            os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") == "1"
            and os.environ.get("FLAN_ML5_PCIE_ASYNC_PREFILL_DMA", "1") == "1"
        )
        or (
            os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") == "1"
            and os.environ.get("FLAN_ML5_PCIE_PREFILL_PINGPONG", "1") == "1"
        )
        or (
            os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") == "1"
            and os.environ.get("FLAN_ML5_PCIE_FUSED_MTP_AR_NORM", "1") == "1"
        )
    )""",
        marker='os.environ.get("FLAN_ML5_PCIE_PREFILL_PINGPONG", "1") == "1"',
        desc="flan_ml5_1m: register prefill pingpong and fused MTP AR+RMSNorm in _pcie_bulk_any_feature_enabled",
    )

    # H3: Raise FLAN_ML5_PCIE_BULK_BUF_MIB default 8 -> 16
    apply_hunk(
        flan_py,
        old="""        buf_mib = max(2, int(os.environ.get("FLAN_ML5_PCIE_BULK_BUF_MIB", "8")))""",
        new="""        buf_mib = max(2, int(os.environ.get("FLAN_ML5_PCIE_BULK_BUF_MIB", "16")))""",
        marker='os.environ.get("FLAN_ML5_PCIE_BULK_BUF_MIB", "16")',
        desc="flan_ml5_1m: raise FLAN_ML5_PCIE_BULK_BUF_MIB default to 16 MiB",
    )

    # H4: Clear async_bf16_metas on destroy_flan_pcie_tp2_bulk
    apply_hunk(
        flan_py,
        old="""    _PCIE_BULK_STATE["device_idx"] = -1
    _PCIE_BULK_STATE["slot_bytes"] = 0


def flan_pcie_tp2_bulk_all_reduce_bf16(""",
        new="""    _PCIE_BULK_STATE["device_idx"] = -1
    _PCIE_BULK_STATE["slot_bytes"] = 0
    _PCIE_BULK_STATE.pop("async_bf16_meta", None)
    _PCIE_BULK_STATE.pop("async_bf16_metas", None)


def flan_pcie_tp2_bulk_all_reduce_bf16(""",
        marker='_PCIE_BULK_STATE.pop("async_bf16_metas", None)',
        desc="flan_ml5_1m: clear async_bf16_metas in destroy_flan_pcie_tp2_bulk",
    )

    # H5: Add use_pcie_fused_mtp_ar_norm & flan_pcie_tp2_ar_add_rmsnorm
    apply_hunk(
        flan_py,
        old="""    enable_pdl = os.environ.get("FLAN_ML5_PCIE_BULK_PDL", "1") == "1"
    ws.ar_f32_to_bf16_rmsnorm(inp_c, w_c, out, float(eps), enable_pdl=enable_pdl)
    return out


def use_pcie_async_prefill_dma() -> bool:""",
        new="""    enable_pdl = os.environ.get("FLAN_ML5_PCIE_BULK_PDL", "1") == "1"
    ws.ar_f32_to_bf16_rmsnorm(inp_c, w_c, out, float(eps), enable_pdl=enable_pdl)
    return out


def use_pcie_fused_mtp_ar_norm() -> bool:
    \"\"\"Return True when Wave B12 fused decode MTP AR+Add+RMSNorm is enabled.\"\"\"
    if os.environ.get("FLAN_ML5_PCIE_BULK_DISABLE", "0") == "1":
        return False
    if os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") != "1":
        return False
    if os.environ.get("FLAN_ML5_PCIE_FUSED_MTP_AR_NORM", "1") != "1":
        return False
    if _pcie_is_batch_invariant():
        return False
    ext = _get_pcie_bulk_ext()
    return ext is not None and hasattr(ext, "tp2_ar_add_rmsnorm")


def flan_pcie_tp2_ar_add_rmsnorm(
    inp: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    residual_in: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    \"\"\"Wave B12 fused TP=2 PCIe-IPC AllReduce + Residual-Add + RMSNorm (`M <= 64`).

    Computes `res_out = (residual_in + AR(inp))` (or `AR(inp)` when
    `residual_in is None`) and `out = RMSNorm(res_out, norm_weight, eps)` in 1
    CUDA-graph-safe kernel launch. Returns `(out, res_out)` or `None` on any
    ineligible case (strict fail-closed; never mutates `residual_in` or
    `residual_out` on failure).
    \"\"\"
    if not use_pcie_fused_mtp_ar_norm():
        return None
    if not _pcie_check_tp2_dcp1_if_initialized():
        return None
    if (
        not inp.is_cuda
        or inp.ndim != 2
        or inp.dtype != torch.bfloat16
        or not norm_weight.is_cuda
        or norm_weight.dtype != torch.bfloat16
        or norm_weight.ndim != 1
        or norm_weight.device != inp.device
    ):
        return None
    m, h = int(inp.shape[0]), int(inp.shape[1])
    if (
        m <= 0
        or m > 64
        or h <= 0
        or (h % 8) != 0
        or h > 49152
        or tuple(norm_weight.shape) != (h,)
    ):
        return None
    if residual_in is not None and (
        not residual_in.is_cuda
        or residual_in.device != inp.device
        or residual_in.dtype != torch.bfloat16
        or residual_in.ndim != 2
        or tuple(residual_in.shape) != (m, h)
    ):
        return None
    if residual_out is not None and (
        not residual_out.is_cuda
        or residual_out.device != inp.device
        or residual_out.dtype != torch.bfloat16
        or residual_out.ndim != 2
        or tuple(residual_out.shape) != (m, h)
    ):
        return None
    if not _PCIE_BULK_STATE["ready"] and not _pcie_try_lazy_init_workspace():
        return None
    ws = _PCIE_BULK_STATE["ws"]
    if (
        not _PCIE_BULK_STATE["ready"]
        or ws is None
        or not ws.is_connected
        or getattr(ws, "is_poisoned", False)
        or (hasattr(ws, "has_pending_async") and ws.has_pending_async())
        or not hasattr(ws, "ar_add_rmsnorm")
    ):
        return None
    if int(_PCIE_BULK_STATE["device_idx"]) >= 0 and inp.device.index != int(
        _PCIE_BULK_STATE["device_idx"]
    ):
        return None
    slot_bytes = int(_PCIE_BULK_STATE["slot_bytes"])
    if slot_bytes > 0 and slot_bytes < h * 2:
        return None
    max_optin_smem = int(getattr(ws, "max_optin_smem", 0) or 0)
    fast_shape = (h % 256) == 0 and 256 <= h <= 4096
    if not fast_shape and max_optin_smem > 0 and (h * 2 + 1024) > max_optin_smem:
        return None

    # Rank-invariant 16B alignment normalization (C++ requires 16B-aligned pointers).
    inp_c = inp if inp.is_contiguous() else inp.contiguous()
    if (inp_c.data_ptr() & 15) != 0:
        inp_c = inp_c.clone()
    w_c = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
    if (w_c.data_ptr() & 15) != 0:
        w_c = w_c.clone()
    res_in_c: torch.Tensor | None = None
    if residual_in is not None:
        res_in_c = (
            residual_in if residual_in.is_contiguous() else residual_in.contiguous()
        )
        if (res_in_c.data_ptr() & 15) != 0:
            res_in_c = res_in_c.clone()

    out = torch.empty((m, h), dtype=torch.bfloat16, device=inp.device)
    if (out.data_ptr() & 15) != 0:
        out = out.clone()

    staged_res_out = False
    if residual_out is None:
        res_out_buf = torch.empty((m, h), dtype=torch.bfloat16, device=inp.device)
        if (res_out_buf.data_ptr() & 15) != 0:
            res_out_buf = res_out_buf.clone()
    elif (
        residual_out.is_contiguous()
        and (residual_out.data_ptr() & 15) == 0
        and residual_out.data_ptr() != inp_c.data_ptr()
        and residual_out.data_ptr() != out.data_ptr()
    ):
        res_out_buf = residual_out
    else:
        res_out_buf = torch.empty((m, h), dtype=torch.bfloat16, device=inp.device)
        if (res_out_buf.data_ptr() & 15) != 0:
            res_out_buf = res_out_buf.clone()
        staged_res_out = True

    enable_pdl = os.environ.get("FLAN_ML5_PCIE_BULK_PDL", "1") == "1"
    ws.ar_add_rmsnorm(
        inp_c,
        w_c,
        out,
        float(eps),
        residual_in=res_in_c,
        residual_out=res_out_buf,
        enable_pdl=enable_pdl,
    )
    if staged_res_out:
        assert residual_out is not None
        residual_out.copy_(res_out_buf)
        return out, residual_out
    return out, res_out_buf


def use_pcie_async_prefill_dma() -> bool:""",
        marker="def flan_pcie_tp2_ar_add_rmsnorm(",
        desc="flan_ml5_1m: add use_pcie_fused_mtp_ar_norm and flan_pcie_tp2_ar_add_rmsnorm",
    )

    # H6: Upgrade bf16_dma_submit/finish for 2-slot FIFO, per-token meta dict & slice args
    apply_hunk(
        flan_py,
        old="""def flan_pcie_tp2_all_reduce_bf16_dma_submit(
    inp: torch.Tensor,
    use_bf12: bool = True,
) -> object | None:
    \"\"\"Submit Wave B11 Pair A async prefill CE-DMA BF16/BF12 AllReduce.

    Safe to invoke under `with torch.cuda.stream(fork_stream):`. Returns an
    `AsyncDmaHandle` on submission, or `None` on fail-closed rejection (never
    leaves a pending handle on rejection).
    \"\"\"
    if not use_pcie_async_prefill_dma():
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    if not _pcie_check_tp2_dcp1_if_initialized():
        return None
    if (
        not inp.is_cuda
        or inp.dtype != torch.bfloat16
        or inp.ndim != 2
        or int(inp.shape[0]) <= 64
        or int(inp.shape[1]) <= 0
        or inp.numel() <= 0
    ):
        return None
    if not _PCIE_BULK_STATE["ready"] and not _pcie_try_lazy_init_workspace():
        return None
    ws = _PCIE_BULK_STATE["ws"]
    if (
        not _PCIE_BULK_STATE["ready"]
        or ws is None
        or not ws.is_connected
        or (hasattr(ws, "has_pending_async") and ws.has_pending_async())
        or not hasattr(ws, "all_reduce_bf16_dma_submit")
        or not hasattr(ws, "all_reduce_bf16_dma_finish")
    ):
        return None
    if int(_PCIE_BULK_STATE["device_idx"]) >= 0 and inp.device.index != int(
        _PCIE_BULK_STATE["device_idx"]
    ):
        return None
    inp_c = inp if inp.is_contiguous() else inp.contiguous()
    handle = ws.all_reduce_bf16_dma_submit(
        inp_c,
        use_bf12=bool(use_bf12),
        blocks=0,
        threads=256,
    )
    _PCIE_BULK_STATE["async_bf16_meta"] = (
        tuple(int(s) for s in inp_c.shape),
        inp_c.dtype,
        inp_c.device,
        inp_c,
    )
    return handle


def flan_pcie_tp2_all_reduce_bf16_dma_finish(
    handle: object,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    \"\"\"Finish Wave B11 Pair A async prefill CE-DMA BF16/BF12 AllReduce.\"\"\"
    ws = _PCIE_BULK_STATE["ws"]
    meta = _PCIE_BULK_STATE.pop("async_bf16_meta", None)
    if (
        ws is None
        or not ws.is_connected
        or not hasattr(ws, "all_reduce_bf16_dma_finish")
    ):
        raise RuntimeError(
            "flan_pcie_tp2_all_reduce_bf16_dma_finish called without a connected workspace"
        )
    inp_ref = None
    if meta is not None and len(meta) >= 4:
        inp_ref = meta[3]
    if out is None:
        if meta is None:
            raise RuntimeError(
                "flan_pcie_tp2_all_reduce_bf16_dma_finish requires `out` when submit metadata is absent"
            )
        shape, dtype, device = meta[0], meta[1], meta[2]
        out = torch.empty(shape, dtype=dtype, device=device)
    staged_out = None
    out_target = out
    if not out.is_contiguous():
        staged_out = torch.empty_like(out, memory_format=torch.contiguous_format)
        out_target = staged_out
    ws.all_reduce_bf16_dma_finish(handle, out_target)
    if inp_ref is not None and inp_ref.is_cuda and hasattr(inp_ref, "record_stream"):
        inp_ref.record_stream(torch.cuda.current_stream())
    if staged_out is not None:
        out.copy_(staged_out)
    return out""",
        new="""def flan_pcie_tp2_all_reduce_bf16_dma_submit(
    inp: torch.Tensor,
    use_bf12: bool = True,
    slice_offset: int = 0,
    slice_rows: int = -1,
) -> object | None:
    \"\"\"Submit Wave B11/B12 2-slot FIFO async prefill CE-DMA BF16/BF12 AllReduce.

    Safe to invoke under `with torch.cuda.stream(fork_stream):`. Supports up to
    2 concurrent single-slot handles in strict FIFO order and optional dim-0
    `slice_offset`/`slice_rows`. Returns an `AsyncDmaHandle` on submission, or
    `None` on fail-closed rejection (never leaves a pending handle on rejection).
    \"\"\"
    if not use_pcie_async_prefill_dma():
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    if not _pcie_check_tp2_dcp1_if_initialized():
        return None
    if (
        not inp.is_cuda
        or inp.dtype != torch.bfloat16
        or inp.ndim != 2
        or int(inp.shape[1]) <= 0
        or inp.numel() <= 0
    ):
        return None
    d0 = int(inp.shape[0])
    off_i = int(slice_offset)
    if off_i < 0 or off_i > d0:
        return None
    eff_rows = (d0 - off_i) if int(slice_rows) < 0 else int(slice_rows)
    if eff_rows <= 64 or off_i + eff_rows > d0:
        return None
    eff_numel = eff_rows * int(inp.shape[1])
    if not _PCIE_BULK_STATE["ready"] and not _pcie_try_lazy_init_workspace():
        return None
    ws = _PCIE_BULK_STATE["ws"]
    if (
        not _PCIE_BULK_STATE["ready"]
        or ws is None
        or not ws.is_connected
        or getattr(ws, "is_poisoned", False)
        or not hasattr(ws, "all_reduce_bf16_dma_submit")
        or not hasattr(ws, "all_reduce_bf16_dma_finish")
    ):
        return None
    if hasattr(ws, "can_submit_async_bf16"):
        if not ws.can_submit_async_bf16(eff_numel, use_bf12=bool(use_bf12)):
            return None
    elif hasattr(ws, "has_pending_async") and ws.has_pending_async():
        return None
    if int(_PCIE_BULK_STATE["device_idx"]) >= 0 and inp.device.index != int(
        _PCIE_BULK_STATE["device_idx"]
    ):
        return None
    inp_c = inp if inp.is_contiguous() else inp.contiguous()
    use_slice_args = off_i != 0 or int(slice_rows) >= 0
    if use_slice_args:
        handle = ws.all_reduce_bf16_dma_submit(
            inp_c,
            use_bf12=bool(use_bf12),
            blocks=0,
            threads=256,
            slice_offset=off_i,
            slice_rows=int(slice_rows),
        )
    else:
        handle = ws.all_reduce_bf16_dma_submit(
            inp_c,
            use_bf12=bool(use_bf12),
            blocks=0,
            threads=256,
        )
    meta = (
        (eff_rows, int(inp_c.shape[1])),
        inp_c.dtype,
        inp_c.device,
        inp_c,
    )
    metas = _PCIE_BULK_STATE.setdefault("async_bf16_metas", {})
    if isinstance(metas, dict):
        meta_key = int(handle.token) if hasattr(handle, "token") else id(handle)
        metas[meta_key] = meta
    else:
        _PCIE_BULK_STATE["async_bf16_meta"] = meta
    return handle


def flan_pcie_tp2_all_reduce_bf16_dma_finish(
    handle: object,
    out: torch.Tensor | None = None,
    slice_offset: int = -1,
) -> torch.Tensor:
    \"\"\"Finish Wave B11/B12 2-slot FIFO async prefill CE-DMA BF16/BF12 AllReduce.\"\"\"
    ws = _PCIE_BULK_STATE["ws"]
    metas = _PCIE_BULK_STATE.get("async_bf16_metas")
    meta = None
    if isinstance(metas, dict):
        meta_key = int(handle.token) if hasattr(handle, "token") else id(handle)
        meta = metas.pop(meta_key, None)
    if meta is None:
        meta = _PCIE_BULK_STATE.pop("async_bf16_meta", None)
    if (
        ws is None
        or not ws.is_connected
        or not hasattr(ws, "all_reduce_bf16_dma_finish")
    ):
        raise RuntimeError(
            "flan_pcie_tp2_all_reduce_bf16_dma_finish called without a connected workspace"
        )
    inp_ref = None
    if meta is not None and len(meta) >= 4:
        inp_ref = meta[3]
    if out is None:
        if meta is None:
            raise RuntimeError(
                "flan_pcie_tp2_all_reduce_bf16_dma_finish requires `out` when submit metadata is absent"
            )
        shape, dtype, device = meta[0], meta[1], meta[2]
        out = torch.empty(shape, dtype=dtype, device=device)
    staged_out = None
    out_target = out
    off_i = int(slice_offset)
    preserve_out = off_i >= 0 or int(getattr(handle, "slice_offset", 0)) > 0
    if not out.is_contiguous():
        staged_out = (
            out.clone(memory_format=torch.contiguous_format)
            if preserve_out
            else torch.empty_like(out, memory_format=torch.contiguous_format)
        )
        out_target = staged_out
    if off_i >= 0:
        ws.all_reduce_bf16_dma_finish(handle, out_target, slice_offset=off_i)
    else:
        ws.all_reduce_bf16_dma_finish(handle, out_target)
    if inp_ref is not None and inp_ref.is_cuda and hasattr(inp_ref, "record_stream"):
        inp_ref.record_stream(torch.cuda.current_stream())
    if staged_out is not None:
        out.copy_(staged_out)
    return out""",
        marker='_PCIE_BULK_STATE.setdefault("async_bf16_metas", {})',
        desc="flan_ml5_1m: upgrade bf16_dma_submit/finish to 2-slot FIFO with per-token metadata and slicing",
    )

    # H7: Upgrade wide_dma_submit/finish for 2-slot FIFO & slicing + add ping-pong helpers
    apply_hunk(
        flan_py,
        old="""def flan_pcie_tp2_all_reduce_wide_dma_submit(
    update: torch.Tensor,
    use_bf12: bool = True,
) -> object | None:
    \"\"\"Submit Wave B11 Pair B async prefill CE-DMA wide-residual AllReduce.

    Caller MUST validate all `wide_residual` + `streams` + `next_wide_reads` +
    `extra_update` eligibility checks BEFORE calling submit so that
    `flan_pcie_tp2_all_reduce_wide_dma_finish` is 100% guaranteed to run.
    \"\"\"
    if not use_pcie_async_prefill_dma():
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    if not _pcie_check_tp2_dcp1_if_initialized():
        return None
    if (
        not update.is_cuda
        or update.dtype != torch.bfloat16
        or update.ndim != 2
        or int(update.shape[0]) <= 64
        or int(update.shape[1]) <= 0
        or (int(update.shape[1]) % 32) != 0
    ):
        return None
    if not _PCIE_BULK_STATE["ready"] and not _pcie_try_lazy_init_workspace():
        return None
    ws = _PCIE_BULK_STATE["ws"]
    if (
        not _PCIE_BULK_STATE["ready"]
        or ws is None
        or not ws.is_connected
        or (hasattr(ws, "has_pending_async") and ws.has_pending_async())
        or not hasattr(ws, "all_reduce_wide_dma_submit")
        or not hasattr(ws, "all_reduce_wide_dma_finish")
    ):
        return None
    if int(_PCIE_BULK_STATE["device_idx"]) >= 0 and update.device.index != int(
        _PCIE_BULK_STATE["device_idx"]
    ):
        return None
    # Rank-invariant 16B alignment normalization (C++ requires 16B-aligned update).
    upd_c = update if update.is_contiguous() else update.contiguous()
    if upd_c.numel() > 0 and (upd_c.data_ptr() & 15) != 0:
        upd_c = upd_c.clone()
    return ws.all_reduce_wide_dma_submit(upd_c, use_bf12=bool(use_bf12))


def flan_pcie_tp2_all_reduce_wide_dma_finish(
    handle: object,
    streams: torch.Tensor,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit1: torch.Tensor,
    weight1: torch.Tensor,
    eps1: float,
    store_normed1: bool,
    quantize1: bool,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
    store_normed2: bool,
    quantize2: bool,
    new_streams: torch.Tensor,
    out1: torch.Tensor | None,
    q1: torch.Tensor | None,
    scales1: torch.Tensor | None,
    out2: torch.Tensor | None,
    q2: torch.Tensor | None,
    scales2: torch.Tensor | None,
) -> bool:
    \"\"\"Finish Wave B11 Pair B async prefill CE-DMA wide-residual + RMSNorm (+ MXFP8).\"\"\"
    ws = _PCIE_BULK_STATE["ws"]
    if (
        handle is None
        or not _PCIE_BULK_STATE["ready"]
        or ws is None
        or not ws.is_connected
        or not hasattr(ws, "all_reduce_wide_dma_finish")
    ):
        return False
    if int(_PCIE_BULK_STATE["device_idx"]) >= 0 and streams.device.index != int(
        _PCIE_BULK_STATE["device_idx"]
    ):
        return False
    read2 = read_logit2 is not None
    if (
        not streams.is_cuda
        or not new_streams.is_cuda
        or not write_logit.is_cuda
        or not retention_logit.is_cuda
        or not read_logit1.is_cuda
        or not weight1.is_cuda
        or streams.dtype not in (torch.float32, torch.bfloat16)
        or new_streams.dtype != streams.dtype
        or write_logit.dtype != torch.float32
        or retention_logit.dtype != torch.float32
        or read_logit1.dtype != torch.float32
        or weight1.dtype != torch.bfloat16
        or (
            extra_update is not None
            and (not extra_update.is_cuda or extra_update.dtype != torch.bfloat16)
        )
        or (
            read2
            and (
                weight2 is None
                or not read_logit2.is_cuda
                or read_logit2.dtype != torch.float32
                or not weight2.is_cuda
                or weight2.dtype != torch.bfloat16
            )
        )
    ):
        return False

    def _align16_in(t: torch.Tensor) -> torch.Tensor:
        c = t if t.is_contiguous() else t.contiguous()
        if c.numel() > 0 and (c.data_ptr() & 15) != 0:
            c = c.clone()
        return c

    staged_outs: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _align_out(t: torch.Tensor | None, mask: int) -> torch.Tensor | None:
        if t is None:
            return None
        if t.is_contiguous() and (t.numel() == 0 or (t.data_ptr() & mask) == 0):
            return t
        buf = torch.empty_like(t, memory_format=torch.contiguous_format)
        staged_outs.append((t, buf))
        return buf

    eff_store2 = bool(read2 and store_normed2)
    eff_quant2 = bool(read2 and quantize2)
    ns_buf = _align_out(new_streams, 15)
    assert ns_buf is not None
    out1_buf = _align_out(out1, 15) if store_normed1 else None
    q1_buf = _align_out(q1, 7) if quantize1 else None
    sc1_buf = _align_out(scales1, 15) if quantize1 else None
    out2_buf = _align_out(out2, 15) if eff_store2 else None
    q2_buf = _align_out(q2, 7) if eff_quant2 else None
    sc2_buf = _align_out(scales2, 15) if eff_quant2 else None

    ws.all_reduce_wide_dma_finish(
        handle,
        _align16_in(streams),
        _align16_in(extra_update) if extra_update is not None else None,
        write_logit if write_logit.is_contiguous() else write_logit.contiguous(),
        retention_logit if retention_logit.is_contiguous() else retention_logit.contiguous(),
        float(max_forget),
        read_logit1 if read_logit1.is_contiguous() else read_logit1.contiguous(),
        _align16_in(weight1),
        float(eps1),
        bool(store_normed1),
        bool(quantize1),
        (read_logit2 if read_logit2.is_contiguous() else read_logit2.contiguous())
        if read2
        else None,
        _align16_in(weight2) if read2 else None,
        float(eps2),
        eff_store2,
        eff_quant2,
        ns_buf,
        out1_buf,
        q1_buf,
        sc1_buf,
        out2_buf,
        q2_buf,
        sc2_buf,
    )
    for dst, src in staged_outs:
        dst.copy_(src)
    return True""",
        new="""def flan_pcie_tp2_all_reduce_wide_dma_submit(
    update: torch.Tensor,
    use_bf12: bool = True,
    slice_offset: int = 0,
    slice_rows: int = -1,
) -> object | None:
    \"\"\"Submit Wave B11/B12 2-slot FIFO async prefill CE-DMA wide-residual AllReduce.

    Caller MUST validate all `wide_residual` + `streams` + `next_wide_reads` +
    `extra_update` eligibility checks BEFORE calling submit so that
    `flan_pcie_tp2_all_reduce_wide_dma_finish` is 100% guaranteed to run.
    \"\"\"
    if not use_pcie_async_prefill_dma():
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    if not _pcie_check_tp2_dcp1_if_initialized():
        return None
    if (
        not update.is_cuda
        or update.dtype != torch.bfloat16
        or update.ndim != 2
        or int(update.shape[1]) <= 0
        or (int(update.shape[1]) % 32) != 0
    ):
        return None
    m_full, h = int(update.shape[0]), int(update.shape[1])
    off_i = int(slice_offset)
    if off_i < 0 or off_i > m_full:
        return None
    eff_rows = (m_full - off_i) if int(slice_rows) < 0 else int(slice_rows)
    if eff_rows <= 64 or off_i + eff_rows > m_full:
        return None
    if not _PCIE_BULK_STATE["ready"] and not _pcie_try_lazy_init_workspace():
        return None
    ws = _PCIE_BULK_STATE["ws"]
    if (
        not _PCIE_BULK_STATE["ready"]
        or ws is None
        or not ws.is_connected
        or getattr(ws, "is_poisoned", False)
        or not hasattr(ws, "all_reduce_wide_dma_submit")
        or not hasattr(ws, "all_reduce_wide_dma_finish")
    ):
        return None
    if hasattr(ws, "can_submit_async_wide"):
        if not ws.can_submit_async_wide(eff_rows, h, use_bf12=bool(use_bf12)):
            return None
    elif hasattr(ws, "has_pending_async") and ws.has_pending_async():
        return None
    if int(_PCIE_BULK_STATE["device_idx"]) >= 0 and update.device.index != int(
        _PCIE_BULK_STATE["device_idx"]
    ):
        return None
    # Rank-invariant 16B alignment normalization (C++ requires 16B-aligned update).
    upd_c = update if update.is_contiguous() else update.contiguous()
    if upd_c.numel() > 0 and (upd_c.data_ptr() & 15) != 0:
        upd_c = upd_c.clone()
    if off_i != 0 or int(slice_rows) >= 0:
        return ws.all_reduce_wide_dma_submit(
            upd_c,
            use_bf12=bool(use_bf12),
            slice_offset=off_i,
            slice_rows=int(slice_rows),
        )
    return ws.all_reduce_wide_dma_submit(upd_c, use_bf12=bool(use_bf12))


def flan_pcie_tp2_all_reduce_wide_dma_finish(
    handle: object,
    streams: torch.Tensor,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit1: torch.Tensor,
    weight1: torch.Tensor,
    eps1: float,
    store_normed1: bool,
    quantize1: bool,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
    store_normed2: bool,
    quantize2: bool,
    new_streams: torch.Tensor,
    out1: torch.Tensor | None,
    q1: torch.Tensor | None,
    scales1: torch.Tensor | None,
    out2: torch.Tensor | None,
    q2: torch.Tensor | None,
    scales2: torch.Tensor | None,
    slice_offset: int = -1,
) -> bool:
    \"\"\"Finish Wave B11/B12 2-slot FIFO async prefill CE-DMA wide-residual + RMSNorm (+ MXFP8).\"\"\"
    ws = _PCIE_BULK_STATE["ws"]
    if (
        handle is None
        or not _PCIE_BULK_STATE["ready"]
        or ws is None
        or not ws.is_connected
        or not hasattr(ws, "all_reduce_wide_dma_finish")
    ):
        return False
    if int(_PCIE_BULK_STATE["device_idx"]) >= 0 and streams.device.index != int(
        _PCIE_BULK_STATE["device_idx"]
    ):
        return False
    read2 = read_logit2 is not None
    if (
        not streams.is_cuda
        or not new_streams.is_cuda
        or not write_logit.is_cuda
        or not retention_logit.is_cuda
        or not read_logit1.is_cuda
        or not weight1.is_cuda
        or streams.dtype not in (torch.float32, torch.bfloat16)
        or new_streams.dtype != streams.dtype
        or write_logit.dtype != torch.float32
        or retention_logit.dtype != torch.float32
        or read_logit1.dtype != torch.float32
        or weight1.dtype != torch.bfloat16
        or (
            extra_update is not None
            and (not extra_update.is_cuda or extra_update.dtype != torch.bfloat16)
        )
        or (
            read2
            and (
                weight2 is None
                or not read_logit2.is_cuda
                or read_logit2.dtype != torch.float32
                or not weight2.is_cuda
                or weight2.dtype != torch.bfloat16
            )
        )
    ):
        return False

    def _align16_in(t: torch.Tensor) -> torch.Tensor:
        c = t if t.is_contiguous() else t.contiguous()
        if c.numel() > 0 and (c.data_ptr() & 15) != 0:
            c = c.clone()
        return c

    off_i = int(slice_offset)
    preserve_out = off_i >= 0 or int(getattr(handle, "slice_offset", 0)) > 0
    staged_outs: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _align_out(t: torch.Tensor | None, mask: int) -> torch.Tensor | None:
        if t is None:
            return None
        if t.is_contiguous() and (t.numel() == 0 or (t.data_ptr() & mask) == 0):
            return t
        buf = (
            t.clone(memory_format=torch.contiguous_format)
            if preserve_out
            else torch.empty_like(t, memory_format=torch.contiguous_format)
        )
        staged_outs.append((t, buf))
        return buf

    eff_store2 = bool(read2 and store_normed2)
    eff_quant2 = bool(read2 and quantize2)
    ns_buf = _align_out(new_streams, 15)
    assert ns_buf is not None
    out1_buf = _align_out(out1, 15) if store_normed1 else None
    q1_buf = _align_out(q1, 7) if quantize1 else None
    sc1_buf = _align_out(scales1, 15) if quantize1 else None
    out2_buf = _align_out(out2, 15) if eff_store2 else None
    q2_buf = _align_out(q2, 7) if eff_quant2 else None
    sc2_buf = _align_out(scales2, 15) if eff_quant2 else None

    finish_args = (
        handle,
        _align16_in(streams),
        _align16_in(extra_update) if extra_update is not None else None,
        write_logit if write_logit.is_contiguous() else write_logit.contiguous(),
        retention_logit if retention_logit.is_contiguous() else retention_logit.contiguous(),
        float(max_forget),
        read_logit1 if read_logit1.is_contiguous() else read_logit1.contiguous(),
        _align16_in(weight1),
        float(eps1),
        bool(store_normed1),
        bool(quantize1),
        (read_logit2 if read_logit2.is_contiguous() else read_logit2.contiguous())
        if read2
        else None,
        _align16_in(weight2) if read2 else None,
        float(eps2),
        eff_store2,
        eff_quant2,
        ns_buf,
        out1_buf,
        q1_buf,
        sc1_buf,
        out2_buf,
        q2_buf,
        sc2_buf,
    )
    if off_i >= 0:
        ws.all_reduce_wide_dma_finish(*finish_args, slice_offset=off_i)
    else:
        ws.all_reduce_wide_dma_finish(*finish_args)
    for dst, src in staged_outs:
        dst.copy_(src)
    return True


def _pcie_bf12_packed_bytes(num_elems: int) -> int:
    \"\"\"Exact packed BF12 wire byte count matching C++ `compute_bf12_layout`.\"\"\"
    n = int(num_elems)
    if n <= 0:
        return 0
    num_groups = (n + 31) // 32
    num_warp_tiles = (n + 255) // 256
    outlier_cap = min(n, max(128, (n + 127) // 128))
    return (
        64
        + ((num_warp_tiles * 256 + 63) & ~63)
        + ((num_warp_tiles * 128 + 63) & ~63)
        + ((num_groups + 63) & ~63)
        + ((outlier_cap * 8 + 63) & ~63)
    )


def _pcie_elems_fit_one_slot(
    ws: object, num_elems: int, *, use_bf12: bool = True
) -> bool:
    \"\"\"Return True iff `num_elems` BF16 elements fit in 1 single DMA chunk / 1 slot.\"\"\"
    n = int(num_elems)
    if n <= 0:
        return False
    slot_bytes = int(
        getattr(ws, "slot_bytes", _PCIE_BULK_STATE.get("slot_bytes", 0)) or 0
    )
    if not use_bf12:
        return slot_bytes > 0 and (n * 2) <= slot_bytes
    pipe_cap = (
        int(ws.bf12_pipe_cap_bytes(n))
        if hasattr(ws, "bf12_pipe_cap_bytes")
        else slot_bytes
    )
    cap = min(slot_bytes, pipe_cap) if slot_bytes > 0 else pipe_cap
    if cap <= 0:
        return False
    aligned_elems = ((n + 255) // 256) * 256
    return _pcie_bf12_packed_bytes(aligned_elems) <= cap


def flan_pcie_tp2_bf16_fits_one_slot(
    numel: int, use_bf12: bool = True
) -> bool:
    \"\"\"Return True iff `numel` BF16 elements can be submitted as a 1-slot async op.\"\"\"
    ws = _PCIE_BULK_STATE["ws"]
    if (
        not _PCIE_BULK_STATE["ready"]
        or ws is None
        or not ws.is_connected
        or getattr(ws, "is_poisoned", False)
    ):
        return False
    if hasattr(ws, "can_submit_async_bf16") and not ws.can_submit_async_bf16(
        int(numel), use_bf12=bool(use_bf12)
    ):
        return False
    return _pcie_elems_fit_one_slot(ws, int(numel), use_bf12=bool(use_bf12))


def use_pcie_prefill_pingpong() -> bool:
    \"\"\"Return True when Wave B12 2-microbatch prefill ping-pong is enabled.\"\"\"
    if os.environ.get("FLAN_ML5_PCIE_BULK_DISABLE", "0") == "1":
        return False
    if os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") != "1":
        return False
    if os.environ.get("FLAN_ML5_PCIE_PREFILL_PINGPONG", "1") != "1":
        return False
    if not use_pcie_async_prefill_dma():
        return False
    target: object | None = _PCIE_BULK_STATE["ws"]
    if target is None:
        ext = _get_pcie_bulk_ext()
        target = getattr(ext, "PcieTp2Workspace", None) if ext is not None else None
    if target is None:
        return False
    return all(
        hasattr(target, attr)
        for attr in (
            "can_submit_async_wide",
            "free_async_slots",
            "all_reduce_wide_dma_submit",
            "all_reduce_wide_dma_finish",
        )
    )


def flan_pcie_tp2_can_pingpong_split(
    m: int, h: int, use_bf12: bool = True
) -> tuple[int, int] | None:
    \"\"\"Return 128-aligned `(m0, m1)` split when 2-microbatch ping-pong is eligible,
    else `None` (strict fail-closed).\"\"\"
    if not use_pcie_prefill_pingpong():
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    if not _pcie_check_tp2_dcp1_if_initialized():
        return None
    m_i, h_i = int(m), int(h)
    min_tokens = int(os.environ.get("FLAN_ML5_PCIE_PINGPONG_MIN_TOKENS", "512"))
    if m_i < min_tokens or h_i <= 0 or (h_i % 32) != 0:
        return None
    if not _PCIE_BULK_STATE["ready"] and not _pcie_try_lazy_init_workspace():
        return None
    ws = _PCIE_BULK_STATE["ws"]
    if (
        not _PCIE_BULK_STATE["ready"]
        or ws is None
        or not ws.is_connected
        or getattr(ws, "is_poisoned", False)
        or not hasattr(ws, "pending_async_count")
        or ws.pending_async_count() != 0
        or ws.free_async_slots() < 2
    ):
        return None
    m0 = ((m_i // 2) // 128) * 128
    m1 = m_i - m0
    if m0 < 128 or m1 < 128:
        return None
    bf12 = bool(use_bf12)
    if not ws.can_submit_async_wide(m0, h_i, use_bf12=bf12):
        return None
    if not ws.can_submit_async_wide(m1, h_i, use_bf12=bf12):
        return None
    if not _pcie_elems_fit_one_slot(ws, m0 * h_i, use_bf12=bf12):
        return None
    if not _pcie_elems_fit_one_slot(ws, m1 * h_i, use_bf12=bf12):
        return None
    return (m0, m1)""",
        marker="def flan_pcie_tp2_can_pingpong_split(",
        desc="flan_ml5_1m: upgrade wide_dma_submit/finish to 2-slot FIFO with slicing and add pingpong helpers",
    )

    # =========================================================================
    # Target 2: models/mistral/mistral_large5/nvidia/gdp.py (6 hunks)
    # =========================================================================
    gdp_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/gdp.py"
    )
    touched.append(gdp_py)

    # H8: Import prepare_chunk_indices & PAD_SLOT_ID
    apply_hunk(
        gdp_py,
        old="""from vllm.third_party.flash_linear_attention.ops.utils import (
    FLA_CHUNK_SIZE,
    tensor_cache,
)
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    async_tensor_h2d,
    current_stream,
    direct_register_custom_op,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID""",
        new="""from vllm.third_party.flash_linear_attention.ops.index import (
    prepare_chunk_indices,
)
from vllm.third_party.flash_linear_attention.ops.utils import (
    FLA_CHUNK_SIZE,
    tensor_cache,
)
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    async_tensor_h2d,
    current_stream,
    direct_register_custom_op,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID""",
        marker="from vllm.third_party.flash_linear_attention.ops.index import (",
        desc="gdp: import prepare_chunk_indices and PAD_SLOT_ID",
    )

    # H9: Add @tensor_cache _householder_chunk_indices and _use_flan_gdp_prefill_b12_conv
    apply_hunk(
        gdp_py,
        old="""@tensor_cache
def _householder_step_offsets(
    cu_seqlens: torch.Tensor, num_householder: int
) -> torch.Tensor:
    \"\"\"Step offsets of the sequences once their tokens are expanded into
    num_householder steps.
    \"\"\"
    return cu_seqlens * num_householder


_CHUNK_GDR_SUPPORTS_ODD_ROWS: bool | None = None""",
        new="""@tensor_cache
def _householder_step_offsets(
    cu_seqlens: torch.Tensor, num_householder: int
) -> torch.Tensor:
    \"\"\"Step offsets of the sequences once their tokens are expanded into
    num_householder steps.
    \"\"\"
    return cu_seqlens * num_householder


@tensor_cache
def _householder_chunk_indices(
    cu_seqlens: torch.Tensor, num_householder: int
) -> torch.Tensor:
    \"\"\"FLA chunk_indices for Householder-expanded sequences, cached once per
    step across all 32 GDP layers.\"\"\"
    return prepare_chunk_indices(
        _householder_step_offsets(cu_seqlens, num_householder),
        FLA_CHUNK_SIZE,
    )


def _use_flan_gdp_prefill_b12_conv() -> bool:
    return (
        _use_flan_gdp_prefill_fused()
        and os.environ.get("FLAN_ML5_GDP_PREFILL_B12_CONV", "1") == "1"
    )


_CHUNK_GDR_SUPPORTS_ODD_ROWS: bool | None = None""",
        marker="def _householder_chunk_indices(",
        desc="gdp: add @tensor_cache _householder_chunk_indices and _use_flan_gdp_prefill_b12_conv",
    )

    # H10: Pass cached chunk_indices in gated_delta_net_prefill_fused
    apply_hunk(
        gdp_py,
        old="""    output, final_state = chunk_gated_delta_rule(
        q=q_exp,
        k=k_exp,
        v=v_exp,
        g=g_exp,
        beta=beta_exp,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=_householder_step_offsets(cu_seqlens, num_householder),
        use_qk_l2norm_in_kernel=False,
        **extra_kwargs,
    )""",
        new="""    output, final_state = chunk_gated_delta_rule(
        q=q_exp,
        k=k_exp,
        v=v_exp,
        g=g_exp,
        beta=beta_exp,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=_householder_step_offsets(cu_seqlens, num_householder),
        chunk_indices=_householder_chunk_indices(cu_seqlens, num_householder),
        use_qk_l2norm_in_kernel=False,
        **extra_kwargs,
    )""",
        marker="""        cu_seqlens=_householder_step_offsets(cu_seqlens, num_householder),
        chunk_indices=_householder_chunk_indices(cu_seqlens, num_householder),
        use_qk_l2norm_in_kernel=False,""",
        desc="gdp: pass cached chunk_indices in gated_delta_net_prefill_fused",
    )

    # H11: Pass cached chunk_indices in gated_delta_net_prefill
    apply_hunk(
        gdp_py,
        old="""    output, final_state = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=_householder_step_offsets(cu_seqlens, num_householder),
        use_qk_l2norm_in_kernel=True,
        **extra_kwargs,
    )""",
        new="""    output, final_state = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=_householder_step_offsets(cu_seqlens, num_householder),
        chunk_indices=_householder_chunk_indices(cu_seqlens, num_householder),
        use_qk_l2norm_in_kernel=True,
        **extra_kwargs,
    )""",
        marker="""        cu_seqlens=_householder_step_offsets(cu_seqlens, num_householder),
        chunk_indices=_householder_chunk_indices(cu_seqlens, num_householder),
        use_qk_l2norm_in_kernel=True,""",
        desc="gdp: pass cached chunk_indices in gated_delta_net_prefill",
    )

    # H12: Track 5A fused conv1d + expand + gates + L2-norm in _forward_non_spec
    apply_hunk(
        gdp_py,
        old="""        state_indices = metadata.non_spec_state_indices_tensor
        query_start_loc = metadata.non_spec_query_start_loc
        assert state_indices is not None and query_start_loc is not None

        if metadata.num_prefills:
            mixed_qkv = causal_conv1d_fn(""",
        new="""        state_indices = metadata.non_spec_state_indices_tensor
        query_start_loc = metadata.non_spec_query_start_loc
        assert state_indices is not None and query_start_loc is not None

        # Wave B12 Track 5A: pure-prefill fused width-4 causal_conv1d + Householder
        # expand + gates + Q/K L2-norm + compact_q (skips standalone causal_conv1d_fn).
        if (
            metadata.num_prefills > 0
            and metadata.num_decode_tokens == 0
            and not self.prefills_in_cudnn
            and metadata.checkpoint is None
            and _use_flan_gdp_prefill_b12_conv()
            and self.conv_kernel_size == 4
            and num_tokens > 0
        ):
            _gdp_pf_ext = _get_flan_gdp_prefill_ext()
            prefill_indices = metadata.prefill_state_indices
            prefill_has_state = metadata.prefill_has_initial_state
            prefill_starts = metadata.prefill_query_start_loc
            qsl_c = query_start_loc.contiguous()
            num_seqs_b12 = int(qsl_c.shape[0]) - 1 if qsl_c.ndim == 1 else 0
            has_init_b12 = metadata.has_initial_state
            if (
                _gdp_pf_ext is not None
                and hasattr(_gdp_pf_ext, "gdp_prefill_conv1d_expand_l2norm_sm120")
                and prefill_indices is not None
                and prefill_has_state is not None
                and prefill_starts is not None
                and num_seqs_b12 > 0
                and qsl_c.is_cuda
                and qsl_c.device == mixed_qkv.device
                and qsl_c.dtype in (torch.int32, torch.int64)
                and prefill_starts.ndim == 1
                and int(prefill_starts.shape[0]) == int(qsl_c.shape[0])
                and state_indices.is_cuda
                and state_indices.device == mixed_qkv.device
                and state_indices.ndim == 1
                and int(state_indices.shape[0]) == num_seqs_b12
                and state_indices.dtype in (torch.int32, torch.int64)
                and (
                    has_init_b12 is None
                    or (
                        has_init_b12.is_cuda
                        and has_init_b12.device == mixed_qkv.device
                        and has_init_b12.ndim == 1
                        and int(has_init_b12.shape[0]) == num_seqs_b12
                        and has_init_b12.dtype in (torch.bool, torch.uint8)
                    )
                )
                and mixed_qkv.is_cuda
                and mixed_qkv.ndim == 2
                and mixed_qkv.dtype == torch.bfloat16
                and conv_weight.is_cuda
                and conv_weight.dtype == torch.bfloat16
                and tuple(conv_weight.shape) == (int(mixed_qkv.shape[1]), 4)
                and conv_state.is_cuda
                and conv_state.dtype == torch.bfloat16
                and conv_state.ndim == 3
                and int(conv_state.shape[1]) == int(mixed_qkv.shape[1])
                and int(conv_state.shape[2]) >= 3
                and decay.is_cuda
                and decay.dtype in (torch.bfloat16, torch.float32)
                and beta.is_cuda
                and beta.dtype in (torch.bfloat16, torch.float32)
                and self.A_log.is_cuda
                and self.A_log.dtype == torch.float32
                and self.dt_bias.is_cuda
                and self.dt_bias.dtype == torch.float32
            ):
                use_last_step = (
                    _use_flan_gdp_prefill_odd_o()
                    and self.num_householder >= 2
                    and FLA_CHUNK_SIZE >= self.num_householder
                    and _chunk_gdr_supports_last_step()
                )
                use_odd_o = (
                    not use_last_step
                    and _use_flan_gdp_prefill_odd_o()
                    and self.num_householder == 2
                    and (FLA_CHUNK_SIZE % 2 == 0)
                    and _chunk_gdr_supports_odd_rows()
                )
                has_lb = self.decay_lower_bound is not None
                lb_val = float(self.decay_lower_bound) if has_lb else 0.0
                q_exp, k_exp, v_exp, g_exp, beta_exp = (
                    _gdp_pf_ext.gdp_prefill_conv1d_expand_l2norm_sm120(
                        mixed_qkv,
                        conv_weight,
                        None,
                        conv_state,
                        qsl_c,
                        cache_indices=state_indices,
                        has_initial_state=has_init_b12,
                        decay=decay,
                        beta_logits=self._beta_logits(beta),
                        a_log=self.A_log,
                        dt_bias=self.dt_bias,
                        num_k_heads=self.local_k_heads,
                        num_v_heads=self.local_v_heads,
                        head_k_dim=self.head_k_dim,
                        head_v_dim=self.head_v_dim,
                        num_householder=self.num_householder,
                        lower_bound=lb_val,
                        has_lower_bound=has_lb,
                        l2norm_eps=1e-6,
                        do_l2norm=True,
                        compact_q=use_last_step,
                        silu_activation=True,
                        pad_slot_id=int(PAD_SLOT_ID),
                        null_block_id=int(NULL_BLOCK_ID),
                    )
                )
                if q_exp.ndim == 3:
                    q_exp = q_exp.unsqueeze(0)
                if k_exp.ndim == 3:
                    k_exp = k_exp.unsqueeze(0)
                if v_exp.ndim == 3:
                    v_exp = v_exp.unsqueeze(0)
                if g_exp.ndim == 2:
                    g_exp = g_exp.unsqueeze(0)
                if beta_exp.ndim == 2:
                    beta_exp = beta_exp.unsqueeze(0)
                used_compact_q = bool(use_last_step and q_exp.shape[1] == num_tokens)
                initial_state = ssm_state[prefill_indices]
                initial_state[~prefill_has_state] = 0
                extra_kwargs: dict[str, object] = {}
                if use_last_step:
                    extra_kwargs["last_step_nh"] = self.num_householder
                    extra_kwargs["compact_q"] = used_compact_q
                    if (
                        output.is_contiguous()
                        and output.dtype == q_exp.dtype
                        and output.shape
                        == (num_tokens, self.local_v_heads, self.head_v_dim)
                    ):
                        extra_kwargs["core_attn_out"] = output
                elif use_odd_o:
                    extra_kwargs["odd_rows_only"] = True
                    if (
                        output.is_contiguous()
                        and output.dtype == q_exp.dtype
                        and output.shape
                        == (num_tokens, self.local_v_heads, self.head_v_dim)
                    ):
                        extra_kwargs["core_attn_out"] = output
                prefill_out_raw, final_state = chunk_gated_delta_rule(
                    q=q_exp,
                    k=k_exp,
                    v=v_exp,
                    g=g_exp,
                    beta=beta_exp,
                    initial_state=initial_state,
                    output_final_state=True,
                    cu_seqlens=_householder_step_offsets(
                        prefill_starts, self.num_householder
                    ),
                    chunk_indices=_householder_chunk_indices(
                        prefill_starts, self.num_householder
                    ),
                    use_qk_l2norm_in_kernel=False,
                    **extra_kwargs,
                )
                assert final_state is not None, (
                    "GDN kernel did not return its final state"
                )
                if use_last_step or use_odd_o:
                    prefill_output = prefill_out_raw[0]
                else:
                    prefill_output = prefill_out_raw[0].unflatten(
                        0, (-1, self.num_householder)
                    )[:, -1]
                if prefill_output.data_ptr() != output.data_ptr():
                    output.copy_(prefill_output)
                ssm_state[prefill_indices] = final_state.to(ssm_state.dtype)
                return

        if metadata.num_prefills:
            mixed_qkv = causal_conv1d_fn(""",
        marker="gdp_prefill_conv1d_expand_l2norm_sm120",
        desc="gdp: wire Wave B12 Track 5A fused conv1d+expand+L2norm in _forward_non_spec",
    )

    # H13: Extract MistralGDPAttention.forward_pre_oproj
    apply_hunk(
        gdp_py,
        old="""    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        qkv_gate_input: torch.Tensor | QuantizedActivation,
    ) -> torch.Tensor:
        \"\"\"Gated DeltaNet reads no positions. `qkv_gate_input` is wqkv_gate's input:
        hidden_states, or the same tensor pre-quantized.\"\"\"
        del positions
        qkv_gate, _ = self.wqkv_gate(qkv_gate_input)
        mixed_qkv, gate = qkv_gate.split(
            [
                (self.q_dim + self.k_dim + self.v_dim) // self.tp_size,
                self.output_dim // self.tp_size,
            ],
            dim=-1,
        )
        layer_name = _encode_layer_name(self.prefix)
        decay_beta = (
            torch.ops.vllm.mistral_large5_gdp_decay_beta(
                hidden_states,
                layer_name=layer_name,
                num_outputs=self.local_v_heads * (1 + self.num_householder),
            )
            if torch.compiler.is_compiling()
            else self._decay_beta(hidden_states)
        )
        decay, beta = decay_beta.split(
            [self.local_v_heads, self.local_v_heads * self.num_householder], dim=-1
        )
        # `new_empty` avoids inserting a memset between `wqkv_gate` and
        # `gdn_decode_prep` (which would block PDL overlap); `_forward_core`
        # zeroes any unwritten trailing rows.
        output = hidden_states.new_empty(
            hidden_states.shape[0], self.output_dim // self.tp_size
        )
        use_gate_out = self.fuse_gate_copy and (
            torch.compiler.is_compiling() or self._use_fused_decode_prep()
        )
        if use_gate_out:
            gate_out = hidden_states.new_empty(
                hidden_states.shape[0], self.output_dim // self.tp_size
            )
        else:
            gate_out = hidden_states.new_empty(0)
        torch.ops.vllm.mistral_large5_gdp_attention(
            mixed_qkv,
            decay,
            beta,
            hidden_states,
            gate,
            output,
            gate_out,
            layer_name=layer_name,
        )
        # In the compiled graph: the norm's custom op still picks its launch
        # configuration from the batch size at run time.
        norm_gate = gate_out if use_gate_out else gate
        output, _ = call_row_parallel(self.o_proj, self.o_norm(output, norm_gate))
        return output""",
        new="""    def forward_pre_oproj(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        qkv_gate_input: torch.Tensor | QuantizedActivation,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        \"\"\"Run Gated DeltaNet up to right before `o_norm` and `o_proj`, returning
        `(output, norm_gate)` so the decoder block tail can microbatch `o_norm`/`o_proj`.\"\"\"
        del positions
        qkv_gate, _ = self.wqkv_gate(qkv_gate_input)
        mixed_qkv, gate = qkv_gate.split(
            [
                (self.q_dim + self.k_dim + self.v_dim) // self.tp_size,
                self.output_dim // self.tp_size,
            ],
            dim=-1,
        )
        layer_name = _encode_layer_name(self.prefix)
        decay_beta = (
            torch.ops.vllm.mistral_large5_gdp_decay_beta(
                hidden_states,
                layer_name=layer_name,
                num_outputs=self.local_v_heads * (1 + self.num_householder),
            )
            if torch.compiler.is_compiling()
            else self._decay_beta(hidden_states)
        )
        decay, beta = decay_beta.split(
            [self.local_v_heads, self.local_v_heads * self.num_householder], dim=-1
        )
        # `new_empty` avoids inserting a memset between `wqkv_gate` and
        # `gdn_decode_prep` (which would block PDL overlap); `_forward_core`
        # zeroes any unwritten trailing rows.
        output = hidden_states.new_empty(
            hidden_states.shape[0], self.output_dim // self.tp_size
        )
        use_gate_out = self.fuse_gate_copy and (
            torch.compiler.is_compiling() or self._use_fused_decode_prep()
        )
        if use_gate_out:
            gate_out = hidden_states.new_empty(
                hidden_states.shape[0], self.output_dim // self.tp_size
            )
        else:
            gate_out = hidden_states.new_empty(0)
        torch.ops.vllm.mistral_large5_gdp_attention(
            mixed_qkv,
            decay,
            beta,
            hidden_states,
            gate,
            output,
            gate_out,
            layer_name=layer_name,
        )
        # In the compiled graph: the norm's custom op still picks its launch
        # configuration from the batch size at run time.
        norm_gate = gate_out if use_gate_out else gate
        return output, norm_gate

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        qkv_gate_input: torch.Tensor | QuantizedActivation,
    ) -> torch.Tensor:
        \"\"\"Gated DeltaNet reads no positions. `qkv_gate_input` is wqkv_gate's input:
        hidden_states, or the same tensor pre-quantized.\"\"\"
        output, norm_gate = self.forward_pre_oproj(
            positions, hidden_states, qkv_gate_input
        )
        output, _ = call_row_parallel(self.o_proj, self.o_norm(output, norm_gate))
        return output""",
        marker="def forward_pre_oproj(",
        desc="gdp: add MistralGDPAttention.forward_pre_oproj",
    )

    # =========================================================================
    # Target 3: third_party/flash_linear_attention/ops/chunk.py (2 hunks)
    # =========================================================================
    chunk_py = _resolve_vllm_file(
        vllm_root, "third_party/flash_linear_attention/ops/chunk.py"
    )
    touched.append(chunk_py)

    # H14: Import os, prepare_chunk_indices and add _get_flan_gdp_prefill_b12_wy
    apply_hunk(
        chunk_py,
        old="""import torch

from .chunk_delta_h import chunk_gated_delta_rule_fwd_h
from .chunk_o import chunk_fwd_o
from .chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from .cumsum import chunk_local_cumsum
from .l2norm import l2norm_fwd
from .solve_tril import solve_tril
from .utils import FLA_CHUNK_SIZE, SUPPRESS_LEVEL, input_guard
from .wy_fast import recompute_w_u_fwd""",
        new="""import os

import torch

from .chunk_delta_h import chunk_gated_delta_rule_fwd_h
from .chunk_o import chunk_fwd_o
from .chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from .cumsum import chunk_local_cumsum
from .index import prepare_chunk_indices
from .l2norm import l2norm_fwd
from .solve_tril import solve_tril
from .utils import FLA_CHUNK_SIZE, SUPPRESS_LEVEL, input_guard
from .wy_fast import recompute_w_u_fwd


def _get_flan_gdp_prefill_b12_wy() -> tuple[int, object | None]:
    \"\"\"Return `(mode, ext)` for Wave B12 Track 5B/5B+ SM120 WY fusion.

    `FLAN_ML5_GDP_PREFILL_B12_WY_MODE`:
      - `2` (default): ultra-fused `gdp_prefill_kkt_inv_recompute_wu_sm120`
      - `1`: fused `gdp_prefill_merge_inv_recompute_wu_sm120`
      - `0`: legacy Triton path
    \"\"\"
    try:
        mode = int(os.environ.get("FLAN_ML5_GDP_PREFILL_B12_WY_MODE", "2"))
    except ValueError:
        return 0, None
    if mode <= 0:
        return 0, None
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            _get_gdp_prefill_ext,
        )

        ext = _get_gdp_prefill_ext()
    except Exception:
        ext = None
    if ext is None:
        return 0, None
    return mode, ext""",
        marker="def _get_flan_gdp_prefill_b12_wy(",
        desc="chunk: add _get_flan_gdp_prefill_b12_wy and prepare_chunk_indices import",
    )

    # H15: Wire Track 5B/5B+ SM120 WY fusion in chunk_gated_delta_rule_fwd
    apply_hunk(
        chunk_py,
        old="""    g = chunk_local_cumsum(
        g, chunk_size=FLA_CHUNK_SIZE, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
    )
    # obtain WY representation. u is actually the new v.
    A = chunk_scaled_dot_kkt_fwd(
        k=k,
        beta=beta,
        g=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        output_dtype=torch.float32,
    )
    A = solve_tril(
        A=A, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, output_dtype=k.dtype
    )
    w, u = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=A,
        g_cumsum=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )""",
        new="""    if cu_seqlens is not None and chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, FLA_CHUNK_SIZE)
    _wy_mode, _wy_ext = _get_flan_gdp_prefill_b12_wy()
    _wy_eligible = False
    if (
        _wy_ext is not None
        and _wy_mode in (1, 2)
        and not torch.is_grad_enabled()
        and k.is_cuda
        and v.is_cuda
        and beta.is_cuda
        and g.is_cuda
        and v.device == k.device
        and beta.device == k.device
        and g.device == k.device
        and k.dtype == torch.bfloat16
        and v.dtype == torch.bfloat16
        and beta.dtype in (torch.float32, torch.bfloat16)
        and g.dtype in (torch.float32, torch.bfloat16)
        and k.ndim == 4
        and v.ndim == 4
        and beta.ndim == 3
        and g.ndim == 3
        and FLA_CHUNK_SIZE == 64
    ):
        _wy_b = int(k.shape[0])
        _wy_t = int(k.shape[1])
        _wy_hg = int(k.shape[2])
        _wy_k = int(k.shape[3])
        _wy_h = int(v.shape[2])
        _wy_v = int(v.shape[3])
        _wy_eligible = (
            _wy_b == 1
            and _wy_k == 128
            and _wy_v == 64
            and int(v.shape[0]) == _wy_b
            and int(v.shape[1]) == _wy_t
            and tuple(int(s) for s in beta.shape) == (_wy_b, _wy_t, _wy_h)
            and tuple(int(s) for s in g.shape) == (_wy_b, _wy_t, _wy_h)
            and _wy_hg > 0
            and _wy_h > 0
            and (_wy_h % _wy_hg) == 0
            and (_wy_b * _wy_h) <= 65535
            and (
                cu_seqlens is None
                or (
                    cu_seqlens.is_cuda
                    and cu_seqlens.device == k.device
                    and cu_seqlens.ndim == 1
                    and cu_seqlens.is_contiguous()
                    and cu_seqlens.dtype in (torch.int32, torch.int64)
                )
            )
            and (
                chunk_indices is None
                or (
                    chunk_indices.is_cuda
                    and chunk_indices.device == k.device
                    and chunk_indices.ndim == 2
                    and int(chunk_indices.shape[1]) == 2
                    and chunk_indices.dtype in (torch.int32, torch.int64)
                )
            )
        )
    if (
        _wy_eligible
        and _wy_mode == 2
        and hasattr(_wy_ext, "gdp_prefill_kkt_inv_recompute_wu_sm120")
    ):
        g, w, u = _wy_ext.gdp_prefill_kkt_inv_recompute_wu_sm120(
            k, v, beta, g, cu_seqlens, chunk_indices, False
        )
        A = None
    elif (
        _wy_eligible
        and _wy_mode in (1, 2)
        and hasattr(_wy_ext, "gdp_prefill_merge_inv_recompute_wu_sm120")
    ):
        g = chunk_local_cumsum(
            g,
            chunk_size=FLA_CHUNK_SIZE,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        A = chunk_scaled_dot_kkt_fwd(
            k=k,
            beta=beta,
            g=g,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            output_dtype=torch.float32,
        )
        w, u = _wy_ext.gdp_prefill_merge_inv_recompute_wu_sm120(
            A, k, v, beta, g, cu_seqlens, chunk_indices
        )
    else:
        g = chunk_local_cumsum(
            g,
            chunk_size=FLA_CHUNK_SIZE,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        # obtain WY representation. u is actually the new v.
        A = chunk_scaled_dot_kkt_fwd(
            k=k,
            beta=beta,
            g=g,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            output_dtype=torch.float32,
        )
        A = solve_tril(
            A=A,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            output_dtype=k.dtype,
        )
        w, u = recompute_w_u_fwd(
            k=k,
            v=v,
            beta=beta,
            A=A,
            g_cumsum=g,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )""",
        marker="_wy_mode, _wy_ext = _get_flan_gdp_prefill_b12_wy()",
        desc="chunk: dispatch WY_MODE 2/1/0 in chunk_gated_delta_rule_fwd",
    )

    # =========================================================================
    # Target 4: models/mistral/mistral_large5/nvidia/sparse_mqa.py (1 hunk)
    # =========================================================================
    smqa_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/sparse_mqa.py"
    )
    touched.append(smqa_py)

    # H16: Extract MistralSparseMQAAttention.forward_pre_oproj
    apply_hunk(
        smqa_py,
        old="""    def forward(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
        normed_hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        query, key, value = qkv.split([self.q_size, self.kv_size, self.v_size], dim=-1)
        if self.indexer is not None:
            indexer_input = (
                normed_hidden_states
                if normed_hidden_states is not None
                else hidden_states
            )
            assert isinstance(indexer_input, torch.Tensor)
            self.indexer(indexer_input)
        attn_output = self.attn(query, key, value)
        output, _ = call_row_parallel(self.o_proj, attn_output)
        return output""",
        new="""    def forward_pre_oproj(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
        normed_hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        \"\"\"Run Sparse-MQA up to right before `o_proj` so the decoder block tail
        can microbatch `o_proj`.\"\"\"
        qkv, _ = self.qkv_proj(hidden_states)
        query, key, value = qkv.split([self.q_size, self.kv_size, self.v_size], dim=-1)
        if self.indexer is not None:
            indexer_input = (
                normed_hidden_states
                if normed_hidden_states is not None
                else hidden_states
            )
            assert isinstance(indexer_input, torch.Tensor)
            self.indexer(indexer_input)
        return self.attn(query, key, value)

    def forward(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
        normed_hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn_output = self.forward_pre_oproj(
            hidden_states, normed_hidden_states=normed_hidden_states
        )
        output, _ = call_row_parallel(self.o_proj, attn_output)
        return output""",
        marker="def forward_pre_oproj(",
        desc="sparse_mqa: add MistralSparseMQAAttention.forward_pre_oproj",
    )

    # =========================================================================
    # Target 5: models/mistral/mistral_large5/nvidia/mtp.py (4 hunks)
    # =========================================================================
    mtp_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/mtp.py"
    )
    touched.append(mtp_py)

    # H17: Import direct_register_custom_op & register mistral_large5_mtp_ar_add_rmsnorm
    apply_hunk(
        mtp_py,
        old="""from vllm.platforms import current_platform

logger = init_logger(__name__)
_MTP_LAYER_WEIGHT = re.compile(r"^mtp_layers\\.(\\d+)\\.(.+)$")""",
        new="""from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)
_MTP_LAYER_WEIGHT = re.compile(r"^mtp_layers\\.(\\d+)\\.(.+)$")


def _should_fuse_mtp_ar_norm(num_hidden_layers: int) -> bool:
    \"\"\"Return True when TP=2 DCP=1 single-layer MTP should fuse AR+Add+RMSNorm.\"\"\"
    if num_hidden_layers != 1:
        return False
    try:
        from vllm.distributed.parallel_state import (
            get_dcp_world_size_and_rank,
            get_tp_group,
            model_parallel_is_initialized,
        )
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            use_pcie_fused_mtp_ar_norm,
        )

        if not model_parallel_is_initialized():
            return False
        return (
            get_tp_group().world_size == 2
            and get_dcp_world_size_and_rank()[0] == 1
            and use_pcie_fused_mtp_ar_norm()
        )
    except Exception:
        return False


def _rmsnorm_fallback(
    x: torch.Tensor, norm_weight: torch.Tensor, eps: float
) -> torch.Tensor:
    \"\"\"Non-mutating RMSNorm fallback matching vLLM `RMSNorm` semantics.\"\"\"
    if (
        x.is_cuda
        and hasattr(torch, "ops")
        and hasattr(torch.ops, "_C")
        and hasattr(torch.ops._C, "rms_norm")
    ):
        out = torch.empty(x.shape, dtype=norm_weight.dtype, device=x.device)
        torch.ops._C.rms_norm(out, x.contiguous(), norm_weight, float(eps))
        return out
    x_f32 = x.float()
    var = x_f32.pow(2).mean(dim=-1, keepdim=True)
    return (
        x_f32 * torch.rsqrt(var + float(eps)) * norm_weight.float()
    ).to(norm_weight.dtype)


def _mistral_large5_mtp_ar_add_rmsnorm_fake(
    partial: torch.Tensor,
    residual_in: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    del residual_in, eps
    return (
        torch.empty(partial.shape, dtype=norm_weight.dtype, device=partial.device),
        torch.empty(partial.shape, dtype=partial.dtype, device=partial.device),
    )


def _mistral_large5_mtp_ar_add_rmsnorm(
    partial: torch.Tensor,
    residual_in: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    \"\"\"Dynamo-safe Wave B12 fused MTP TP=2 AllReduce + Residual-Add + RMSNorm.

    For decode (`0 < M <= 64`) invokes `flan_pcie_tp2_ar_add_rmsnorm` (1 kernel).
    For prefill (`M > 64`) or disabled/ineligible falls back to TP all-reduce +
    non-mutating RMSNorm with fresh outputs (zero hidden mutation of `residual_in`).
    \"\"\"
    if partial.numel() == 0:
        return (
            torch.empty(partial.shape, dtype=norm_weight.dtype, device=partial.device),
            torch.empty(partial.shape, dtype=partial.dtype, device=partial.device),
        )
    if (
        partial.is_cuda
        and partial.ndim == 2
        and 0 < int(partial.shape[0]) <= 64
    ):
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            flan_pcie_tp2_ar_add_rmsnorm,
            use_pcie_fused_mtp_ar_norm,
        )

        if use_pcie_fused_mtp_ar_norm():
            fused = flan_pcie_tp2_ar_add_rmsnorm(
                partial,
                norm_weight,
                float(eps),
                residual_in=residual_in,
                residual_out=None,
            )
            if fused is not None:
                return fused
    reduced = tensor_model_parallel_all_reduce(partial)
    if residual_in is None:
        return _rmsnorm_fallback(reduced, norm_weight, float(eps)), reduced
    if (
        reduced.is_cuda
        and hasattr(torch, "ops")
        and hasattr(torch.ops, "_C")
        and hasattr(torch.ops._C, "fused_add_rms_norm")
    ):
        x_buf = reduced.clone(memory_format=torch.contiguous_format)
        res_buf = residual_in.clone(memory_format=torch.contiguous_format)
        torch.ops._C.fused_add_rms_norm(x_buf, res_buf, norm_weight, float(eps))
        return x_buf, res_buf
    new_res = residual_in + reduced
    return _rmsnorm_fallback(new_res, norm_weight, float(eps)), new_res


direct_register_custom_op(
    op_name="mistral_large5_mtp_ar_add_rmsnorm",
    op_func=_mistral_large5_mtp_ar_add_rmsnorm,
    fake_impl=_mistral_large5_mtp_ar_add_rmsnorm_fake,
)""",
        marker="mistral_large5_mtp_ar_add_rmsnorm",
        desc="mtp: register Dynamo-safe mistral_large5_mtp_ar_add_rmsnorm custom op",
    )

    # H18: Wire fuse_mtp_ar in MistralLarge5MTPDecoderLayer.__init__ & forward
    apply_hunk(
        mtp_py,
        old="""    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        is_moe: bool,
        topk_indices_buffer: torch.Tensor,
        prefix: str,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        if getattr(config, "index_topk", None) is None:
            raise ValueError(
                "MistralLarge5MTP requires mtp.dsa with index_topk configured"
            )
        self.self_attn = MistralSparseMQAAttention(
            vllm_config=vllm_config,
            config=config,
            has_indexer=True,
            topk_indices_buffer=topk_indices_buffer,
            prefix=f"{prefix}.self_attn",
        )
        self.has_shortcut = bool(getattr(config, "latent_moe_shortcut", False))
        self.mlp: MistralLatentMoE | ClampedReLU2FeedForward
        if is_moe:
            self.mlp = MistralLatentMoE(
                vllm_config=vllm_config,
                config=config,
                prefix=f"{prefix}.mlp",
                has_shortcut=self.has_shortcut,
                uses_wide_residual=False,
            )
        else:
            self.mlp = ClampedReLU2FeedForward(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                clamp_scale=config.activation_tanh_clamp_scale,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            normed_attn = self.input_layernorm(hidden_states)
        else:
            normed_attn, residual = self.input_layernorm(hidden_states, residual)

        shortcut_in = residual if self.has_shortcut else None
        attn_out = self.self_attn(normed_attn)
        normed_ffn, residual = self.post_attention_layernorm(attn_out, residual)""",
        new="""    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        is_moe: bool,
        topk_indices_buffer: torch.Tensor,
        prefix: str,
        fuse_mtp_ar: bool = False,
    ) -> None:
        super().__init__()
        self.fuse_mtp_ar = bool(fuse_mtp_ar)
        self.fuse_mlp_ar = bool(fuse_mtp_ar and not is_moe)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        if getattr(config, "index_topk", None) is None:
            raise ValueError(
                "MistralLarge5MTP requires mtp.dsa with index_topk configured"
            )
        self.self_attn = MistralSparseMQAAttention(
            vllm_config=vllm_config,
            config=config,
            has_indexer=True,
            topk_indices_buffer=topk_indices_buffer,
            prefix=f"{prefix}.self_attn",
            reduce_results=not self.fuse_mtp_ar,
        )
        self.has_shortcut = bool(getattr(config, "latent_moe_shortcut", False))
        self.mlp: MistralLatentMoE | ClampedReLU2FeedForward
        if is_moe:
            self.mlp = MistralLatentMoE(
                vllm_config=vllm_config,
                config=config,
                prefix=f"{prefix}.mlp",
                has_shortcut=self.has_shortcut,
                uses_wide_residual=False,
            )
        else:
            self.mlp = ClampedReLU2FeedForward(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                clamp_scale=config.activation_tanh_clamp_scale,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
                reduce_results=not self.fuse_mlp_ar,
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.fuse_mtp_ar:
            normed_attn, residual = torch.ops.vllm.mistral_large5_mtp_ar_add_rmsnorm(
                hidden_states,
                residual,
                self.input_layernorm.weight,
                self.input_layernorm.variance_epsilon,
            )
        elif residual is None:
            residual = hidden_states
            normed_attn = self.input_layernorm(hidden_states)
        else:
            normed_attn, residual = self.input_layernorm(hidden_states, residual)

        shortcut_in = residual if self.has_shortcut else None
        attn_out = self.self_attn(normed_attn)
        if self.fuse_mtp_ar:
            normed_ffn, residual = torch.ops.vllm.mistral_large5_mtp_ar_add_rmsnorm(
                attn_out,
                residual,
                self.post_attention_layernorm.weight,
                self.post_attention_layernorm.variance_epsilon,
            )
        else:
            normed_ffn, residual = self.post_attention_layernorm(attn_out, residual)""",
        marker="self.fuse_mlp_ar = bool(fuse_mtp_ar and not is_moe)",
        desc="mtp: wire fuse_mtp_ar into MistralLarge5MTPDecoderLayer",
    )

    # H19: Wire fuse_mtp_ar in MistralLarge5MTPModel.__init__ & forward
    apply_hunk(
        mtp_py,
        old="""        self.eagle_linear = MistralLarge5MTPInputProjection(
            hidden_size * 2,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "eagle_linear"),
        )

        topk = getattr(config, "index_topk", None)
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.topk_indices_buffer = torch.empty(
            max_tokens,
            topk if topk is not None else 1,
            dtype=torch.int32,
            device=current_platform.device_type,
        )

        ffn_types = getattr(
            config, "ffn_layer_types", ["moe"] * config.num_hidden_layers
        )
        self.layers = nn.ModuleDict(
            {
                str(layer_offset + i): MistralLarge5MTPDecoderLayer(
                    vllm_config=vllm_config,
                    config=config,
                    is_moe=(ffn_types[i] == "moe"),
                    topk_indices_buffer=self.topk_indices_buffer,
                    prefix=maybe_prefix(prefix, f"layers.{layer_offset + i}"),
                )
                for i in range(config.num_hidden_layers)
            }
        )
        self.norm = RMSNorm(hidden_size, eps=config.rms_norm_eps)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del positions
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        if self.norm_e is not None:
            assert self.norm_h is not None
            inputs_embeds = self.norm_e(inputs_embeds)
            hidden_states = self.norm_h(hidden_states)

        x = self.eagle_linear(inputs_embeds, hidden_states)
        residual: torch.Tensor | None = None
        for i in range(self.config.num_hidden_layers):
            layer = self.layers[str(self.layer_offset + i)]
            x, residual = layer(x, residual)
        if residual is not None:
            x, _ = self.norm(x, residual)
        else:
            x = self.norm(x)
        return x""",
        new="""        self.fuse_mtp_ar = _should_fuse_mtp_ar_norm(config.num_hidden_layers)
        self.eagle_linear = MistralLarge5MTPInputProjection(
            hidden_size * 2,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            reduce_results=not self.fuse_mtp_ar,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "eagle_linear"),
        )

        topk = getattr(config, "index_topk", None)
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.topk_indices_buffer = torch.empty(
            max_tokens,
            topk if topk is not None else 1,
            dtype=torch.int32,
            device=current_platform.device_type,
        )

        ffn_types = getattr(
            config, "ffn_layer_types", ["moe"] * config.num_hidden_layers
        )
        self.layers = nn.ModuleDict(
            {
                str(layer_offset + i): MistralLarge5MTPDecoderLayer(
                    vllm_config=vllm_config,
                    config=config,
                    is_moe=(ffn_types[i] == "moe"),
                    topk_indices_buffer=self.topk_indices_buffer,
                    prefix=maybe_prefix(prefix, f"layers.{layer_offset + i}"),
                    fuse_mtp_ar=self.fuse_mtp_ar,
                )
                for i in range(config.num_hidden_layers)
            }
        )
        self.norm = RMSNorm(hidden_size, eps=config.rms_norm_eps)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del positions
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        if self.norm_e is not None:
            assert self.norm_h is not None
            inputs_embeds = self.norm_e(inputs_embeds)
            hidden_states = self.norm_h(hidden_states)

        x = self.eagle_linear(inputs_embeds, hidden_states)
        residual: torch.Tensor | None = None
        last_fuse_mlp_ar = False
        for i in range(self.config.num_hidden_layers):
            layer = self.layers[str(self.layer_offset + i)]
            x, residual = layer(x, residual)
            last_fuse_mlp_ar = bool(getattr(layer, "fuse_mlp_ar", False))
        if last_fuse_mlp_ar:
            x, _ = torch.ops.vllm.mistral_large5_mtp_ar_add_rmsnorm(
                x,
                residual,
                self.norm.weight,
                self.norm.variance_epsilon,
            )
        elif residual is not None:
            x, _ = self.norm(x, residual)
        else:
            x = self.norm(x)
        return x""",
        marker="self.fuse_mtp_ar = _should_fuse_mtp_ar_norm(",
        desc="mtp: wire fuse_mtp_ar into MistralLarge5MTPModel.__init__ and forward",
    )

    # H20: Explicitly reduce eagle_linear output in MistralLarge5MTPModel.forward_cache_only
    apply_hunk(
        mtp_py,
        old="""        x = self.eagle_linear(inputs_embeds, hidden_states)
        layer = self.layers[str(self.layer_offset)]
        layer.forward_cache_only(x)""",
        new="""        x = self.eagle_linear(inputs_embeds, hidden_states)
        if not self.eagle_linear.reduce_results:
            x = tensor_model_parallel_all_reduce(x)
        layer = self.layers[str(self.layer_offset)]
        layer.forward_cache_only(x)""",
        marker="if not self.eagle_linear.reduce_results:",
        desc="mtp: reduce eagle_linear output in forward_cache_only when reduce_results=False",
    )

    # =========================================================================
    # Target 6: models/mistral/mistral_large5/nvidia/routed_moe_overlap.py (1 hunk)
    # =========================================================================
    overlap_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/routed_moe_overlap.py"
    )
    touched.append(overlap_py)

    # H21: Add can_submit_async_routed_ar_1slot helper on RoutedMoEOverlap
    apply_hunk(
        overlap_py,
        old="""    def submit_async_routed_ar(self) -> tuple[object, torch.Tensor] | None:""",
        new="""    def can_submit_async_routed_ar_1slot(
        self, use_bf12: bool | None = None
    ) -> bool:
        \"\"\"Return True iff `self.pending` is eligible for Wave B12 2-microbatch
        ping-pong single-slot async routed AR (`M > 64`, BF16 2D, fits 1 slot).\"\"\"
        if (
            torch.cuda.is_current_stream_capturing()
            or self.deferred
            or self.deferred_side_epilogue
            or self.pending_final
            or self._async_routed_ar is not None
        ):
            return False
        pending = self.pending
        if (
            pending is None
            or not pending.is_cuda
            or pending.ndim != 2
            or int(pending.shape[0]) <= 64
            or int(pending.shape[1]) <= 0
            or pending.dtype != torch.bfloat16
        ):
            return False
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            flan_pcie_tp2_bf16_fits_one_slot,
            use_pcie_async_prefill_dma,
        )

        if not use_pcie_async_prefill_dma():
            return False
        if use_bf12 is None:
            use_bf12 = os.getenv("FLAN_ML5_PCIE_BULK_AR_DMA_BF12", "1") == "1"
        return flan_pcie_tp2_bf16_fits_one_slot(
            int(pending.numel()), use_bf12=bool(use_bf12)
        )

    def submit_async_routed_ar(self) -> tuple[object, torch.Tensor] | None:""",
        marker="def can_submit_async_routed_ar_1slot(",
        desc="routed_moe_overlap: add can_submit_async_routed_ar_1slot helper",
    )

    # =========================================================================
    # Target 7: models/mistral/mistral_large5/nvidia/wide_residual.py (1 hunk)
    # =========================================================================
    wide_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/wide_residual.py"
    )
    touched.append(wide_py)

    # H22: Extract shared _can_use_fused_wide_reads, _prepare_wide_read_args, _unpack_wide_read_outputs
    apply_hunk(
        wide_py,
        old="""def wide_reads(
    streams: torch.Tensor,
    reads: tuple[WideRead, ...],
    write: tuple[WideResidualConnection, torch.Tensor, torch.Tensor | None]
    | None = None,
    *,
    reduce_update: bool = False,
) -> tuple[torch.Tensor, tuple[WideReadResult, ...]]:
    \"\"\"Optional write, then up to two read+RMSNorms (+ MXFP8 quant) in one kernel.\"\"\"
    connection, update, extra_update = write if write is not None else (None,) * 3
    weight = reads[0].norm.weight
    if not (
        current_platform.is_cuda()
        and not envs.VLLM_BATCH_INVARIANT
        and weight.dtype in (torch.bfloat16, torch.float16)
        and streams.dtype in (torch.float32, weight.dtype)
    ):
        if connection is not None:
            assert update is not None, "a write needs an update"
            if reduce_update:
                update = tensor_model_parallel_all_reduce(update)
            if extra_update is not None:
                update = update + extra_update
            streams = connection.write(streams, update)
        normed = [read.readout.read_normed(streams, read.norm) for read in reads]
        return streams, tuple((x, x) for x in normed)
    import os as _os
    _fast_gemv_max_m = (
        int(_os.environ.get("FLAN_ML5_FAST_MXFP8_MAX_M", "64"))
        if _os.environ.get("FLAN_ML5_FAST_MXFP8_GEMV", "0") == "1"
        else 0
    )
    _allow_fused_quant = streams.shape[0] > _fast_gemv_max_m
    quantize = [
        _allow_fused_quant
        and r.linear is not None
        and weight.dtype == torch.bfloat16
        and weight.shape[0] % 128 == 0
        and get_input_quant_key(r.linear) == kMxfp8Dynamic
        for r in reads
    ]
    store_normed = [
        r.store_normed or not q for r, q in zip(reads, quantize, strict=True)
    ]
    args = [
        (r.readout.read_logit, r.norm.weight, r.norm.variance_epsilon, s, q)
        for r, s, q in zip(reads, store_normed, quantize, strict=True)
    ]
    if connection is not None and reduce_update:
        # Ensure the fused AR+wide-residual custom op is registered.
        import vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual  # noqa: F401, E501

        op = torch.ops.vllm.mistral_large5_fused_allreduce_wide_write_read_rms_norm
    else:
        op = torch.ops.vllm.mistral_large5_fused_wide_write_read_rms_norm
    new_streams, *outputs = op(
        streams,
        update,
        extra_update,
        connection.write_logit if connection is not None else None,
        connection.retention_logit if connection is not None else None,
        connection.max_forget if connection is not None else 0.0,
        *args[0],
        *(args[1] if len(args) == 2 else (None, None, 0.0, False, False)),
    )
    results = tuple(
        (
            normed if s else None,
            QuantizedActivation(
                data=data,
                scale=scale,
                orig_dtype=weight.dtype,
                orig_shape=data.shape,
                quant_key=kMxfp8Dynamic,
            )
            if q
            else normed,
        )
        for s, q, (normed, data, scale) in zip(
            store_normed, quantize, (outputs[:3], outputs[3:]), strict=False
        )
    )
    return (new_streams if connection is not None else streams), results


def wide_reads_moe_overlap(
    streams: torch.Tensor,
    reads: tuple[WideRead, ...],
    connection: WideResidualConnection,
    shared_output: torch.Tensor,
    *,
    token: torch.Tensor,
    overlap_shortcut: torch.Tensor,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    layer_name: object,
) -> tuple[torch.Tensor, tuple[WideReadResult, ...]]:
    \"\"\"MoE-overlap fused write_and_read supporting Wave B11 Pair A/B async CE-DMA.\"\"\"
    weight = reads[0].norm.weight
    if not (
        current_platform.is_cuda()
        and not envs.VLLM_BATCH_INVARIANT
        and weight.dtype in (torch.bfloat16, torch.float16)
        and streams.dtype in (torch.float32, weight.dtype)
    ):
        from vllm.models.mistral.mistral_large5.nvidia.routed_moe_overlap import (
            _get_overlap,
        )

        overlap = _get_overlap(layer_name)  # type: ignore[arg-type]
        routed_output, shared_reduced = overlap.join_ordered(shared_output, True)
        streams = connection.write(streams, shared_reduced + routed_output)
        normed = [read.readout.read_normed(streams, read.norm) for read in reads]
        return streams, tuple((x, x) for x in normed)
    import os as _os

    _fast_gemv_max_m = (
        int(_os.environ.get("FLAN_ML5_FAST_MXFP8_MAX_M", "64"))
        if _os.environ.get("FLAN_ML5_FAST_MXFP8_GEMV", "0") == "1"
        else 0
    )
    _allow_fused_quant = streams.shape[0] > _fast_gemv_max_m
    quantize = [
        _allow_fused_quant
        and r.linear is not None
        and weight.dtype == torch.bfloat16
        and weight.shape[0] % 128 == 0
        and get_input_quant_key(r.linear) == kMxfp8Dynamic
        for r in reads
    ]
    store_normed = [
        r.store_normed or not q for r, q in zip(reads, quantize, strict=True)
    ]
    args = [
        (r.readout.read_logit, r.norm.weight, r.norm.variance_epsilon, s, q)
        for r, s, q in zip(reads, store_normed, quantize, strict=True)
    ]
    # Ensure the Wave B11 MoE-overlap fused AR+wide custom op is registered.
    import vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual  # noqa: F401, E501

    new_streams, *outputs = torch.ops.vllm.mistral_large5_fused_ar_wide_moe_overlap(
        streams,
        shared_output,
        token,
        overlap_shortcut,
        quant_data,
        quant_scale,
        layer_name,
        connection.write_logit,
        connection.retention_logit,
        connection.max_forget,
        *args[0],
        *(args[1] if len(args) == 2 else (None, None, 0.0, False, False)),
    )
    results = tuple(
        (
            normed if s else None,
            QuantizedActivation(
                data=data,
                scale=scale,
                orig_dtype=weight.dtype,
                orig_shape=data.shape,
                quant_key=kMxfp8Dynamic,
            )
            if q
            else normed,
        )
        for s, q, (normed, data, scale) in zip(
            store_normed, quantize, (outputs[:3], outputs[3:]), strict=False
        )
    )
    return new_streams, results""",
        new="""def _can_use_fused_wide_reads(
    streams: torch.Tensor, weight: torch.Tensor
) -> bool:
    \"\"\"Static platform/dtype guard shared by `wide_reads`, `wide_reads_moe_overlap`,
    and `block_tail_pp`.\"\"\"
    return (
        current_platform.is_cuda()
        and not envs.VLLM_BATCH_INVARIANT
        and weight.dtype in (torch.bfloat16, torch.float16)
        and streams.dtype in (torch.float32, weight.dtype)
    )


def _prepare_wide_read_args(
    streams: torch.Tensor,
    reads: tuple[WideRead, ...],
) -> tuple[
    list[bool],
    list[bool],
    list[tuple[torch.Tensor, torch.Tensor, float, bool, bool]],
]:
    \"\"\"Resolve `(store_normed, quantize, op_args)` for up to two `WideRead` specs.\"\"\"
    import os as _os

    weight = reads[0].norm.weight
    _fast_gemv_max_m = (
        int(_os.environ.get("FLAN_ML5_FAST_MXFP8_MAX_M", "64"))
        if _os.environ.get("FLAN_ML5_FAST_MXFP8_GEMV", "0") == "1"
        else 0
    )
    _allow_fused_quant = streams.shape[0] > _fast_gemv_max_m
    quantize = [
        _allow_fused_quant
        and r.linear is not None
        and weight.dtype == torch.bfloat16
        and weight.shape[0] % 128 == 0
        and get_input_quant_key(r.linear) == kMxfp8Dynamic
        for r in reads
    ]
    store_normed = [
        r.store_normed or not q for r, q in zip(reads, quantize, strict=True)
    ]
    args = [
        (r.readout.read_logit, r.norm.weight, r.norm.variance_epsilon, s, q)
        for r, s, q in zip(reads, store_normed, quantize, strict=True)
    ]
    return store_normed, quantize, args


def _unpack_wide_read_outputs(
    outputs: tuple[torch.Tensor, ...],
    store_normed: list[bool],
    quantize: list[bool],
    weight_dtype: torch.dtype,
) -> tuple[WideReadResult, ...]:
    \"\"\"Unpack the 6 read-output tensors of `_Outputs[1:]` into `WideReadResult`s.\"\"\"
    return tuple(
        (
            normed if s else None,
            QuantizedActivation(
                data=data,
                scale=scale,
                orig_dtype=weight_dtype,
                orig_shape=data.shape,
                quant_key=kMxfp8Dynamic,
            )
            if q
            else normed,
        )
        for s, q, (normed, data, scale) in zip(
            store_normed, quantize, (outputs[:3], outputs[3:]), strict=False
        )
    )


def wide_reads(
    streams: torch.Tensor,
    reads: tuple[WideRead, ...],
    write: tuple[WideResidualConnection, torch.Tensor, torch.Tensor | None]
    | None = None,
    *,
    reduce_update: bool = False,
) -> tuple[torch.Tensor, tuple[WideReadResult, ...]]:
    \"\"\"Optional write, then up to two read+RMSNorms (+ MXFP8 quant) in one kernel.\"\"\"
    connection, update, extra_update = write if write is not None else (None,) * 3
    weight = reads[0].norm.weight
    if not _can_use_fused_wide_reads(streams, weight):
        if connection is not None:
            assert update is not None, "a write needs an update"
            if reduce_update:
                update = tensor_model_parallel_all_reduce(update)
            if extra_update is not None:
                update = update + extra_update
            streams = connection.write(streams, update)
        normed = [read.readout.read_normed(streams, read.norm) for read in reads]
        return streams, tuple((x, x) for x in normed)
    store_normed, quantize, args = _prepare_wide_read_args(streams, reads)
    if connection is not None and reduce_update:
        # Ensure the fused AR+wide-residual custom op is registered.
        import vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual  # noqa: F401, E501

        op = torch.ops.vllm.mistral_large5_fused_allreduce_wide_write_read_rms_norm
    else:
        op = torch.ops.vllm.mistral_large5_fused_wide_write_read_rms_norm
    new_streams, *outputs = op(
        streams,
        update,
        extra_update,
        connection.write_logit if connection is not None else None,
        connection.retention_logit if connection is not None else None,
        connection.max_forget if connection is not None else 0.0,
        *args[0],
        *(args[1] if len(args) == 2 else (None, None, 0.0, False, False)),
    )
    results = _unpack_wide_read_outputs(
        tuple(outputs), store_normed, quantize, weight.dtype
    )
    return (new_streams if connection is not None else streams), results


def wide_reads_moe_overlap(
    streams: torch.Tensor,
    reads: tuple[WideRead, ...],
    connection: WideResidualConnection,
    shared_output: torch.Tensor,
    *,
    token: torch.Tensor,
    overlap_shortcut: torch.Tensor,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    layer_name: object,
) -> tuple[torch.Tensor, tuple[WideReadResult, ...]]:
    \"\"\"MoE-overlap fused write_and_read supporting Wave B11 Pair A/B async CE-DMA.\"\"\"
    weight = reads[0].norm.weight
    if not _can_use_fused_wide_reads(streams, weight):
        from vllm.models.mistral.mistral_large5.nvidia.routed_moe_overlap import (
            _get_overlap,
        )

        overlap = _get_overlap(layer_name)  # type: ignore[arg-type]
        routed_output, shared_reduced = overlap.join_ordered(shared_output, True)
        streams = connection.write(streams, shared_reduced + routed_output)
        normed = [read.readout.read_normed(streams, read.norm) for read in reads]
        return streams, tuple((x, x) for x in normed)
    store_normed, quantize, args = _prepare_wide_read_args(streams, reads)
    # Ensure the Wave B11 MoE-overlap fused AR+wide custom op is registered.
    import vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual  # noqa: F401, E501

    new_streams, *outputs = torch.ops.vllm.mistral_large5_fused_ar_wide_moe_overlap(
        streams,
        shared_output,
        token,
        overlap_shortcut,
        quant_data,
        quant_scale,
        layer_name,
        connection.write_logit,
        connection.retention_logit,
        connection.max_forget,
        *args[0],
        *(args[1] if len(args) == 2 else (None, None, 0.0, False, False)),
    )
    results = _unpack_wide_read_outputs(
        tuple(outputs), store_normed, quantize, weight.dtype
    )
    return new_streams, results""",
        marker="def _unpack_wide_read_outputs(",
        desc="wide_residual: extract _can_use_fused_wide_reads, _prepare_wide_read_args, _unpack_wide_read_outputs",
    )

    # =========================================================================
    # Target 8: models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py (2 hunks)
    # =========================================================================
    ar_wide_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py"
    )
    touched.append(ar_wide_py)

    # H23: Update imports in all_reduce_wide_residual.py
    apply_hunk(
        ar_wide_py,
        old="""from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
    flan_pcie_tp2_all_reduce_wide_dma_finish,
    flan_pcie_tp2_all_reduce_wide_dma_submit,
    flan_pcie_tp2_all_reduce_wide_write_read_rms_norm,
    use_pcie_async_prefill_dma,
    use_pcie_fused_ar_wide_residual,
    warmup_pcie_fused_ar_wide_residual,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
    _fused_wide_write_read_rms_norm,
    _fused_wide_write_read_rms_norm_fake,
    _Outputs,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import LayerNameType, direct_register_custom_op""",
        new="""from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
    _PCIE_BULK_STATE,
    flan_pcie_tp2_all_reduce_wide_dma_finish,
    flan_pcie_tp2_all_reduce_wide_dma_submit,
    flan_pcie_tp2_all_reduce_wide_write_read_rms_norm,
    flan_pcie_tp2_can_pingpong_split,
    use_pcie_async_prefill_dma,
    use_pcie_fused_ar_wide_residual,
    use_pcie_prefill_pingpong,
    warmup_pcie_fused_ar_wide_residual,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
    _fused_wide_write_read_rms_norm,
    _fused_wide_write_read_rms_norm_fake,
    _Outputs,
    _read_outputs,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)""",
        marker="flan_pcie_tp2_can_pingpong_split,",
        desc="all_reduce_wide_residual: add imports for Wave B12 block_tail_pp",
    )

    # H24: Register mistral_large5_block_tail_pp (6-step Dense & 11-step MoE ping-pong + exact B11 fallback)
    apply_hunk(
        ar_wide_py,
        old="""direct_register_custom_op(
    op_name="mistral_large5_fused_ar_wide_moe_overlap",
    op_func=_fused_allreduce_wide_moe_overlap,
    fake_impl=_fused_allreduce_wide_moe_overlap_fake,
)""",
        new="""def _get_block_tail_pp_layer(pp_layer_name: LayerNameType) -> object:
    return get_forward_context().no_compile_layers[_resolve_layer_name(pp_layer_name)]


def _run_mixer_oproj(
    layer: object,
    attn_out: torch.Tensor,
    norm_gate: torch.Tensor | None,
) -> torch.Tensor:
    from vllm.models.mistral.mistral_large5.nvidia.sp_residual import (
        call_row_parallel,
    )

    self_attn = layer.self_attn  # type: ignore[attr-defined]
    if norm_gate is not None:
        normed = self_attn.o_norm(attn_out, norm_gate)
        out, _ = call_row_parallel(self_attn.o_proj, normed)
        return out
    out, _ = call_row_parallel(self_attn.o_proj, attn_out)
    return out


def _can_use_block_tail_pp(
    *,
    layer: object,
    attn_out: torch.Tensor,
    norm_gate: torch.Tensor | None,
    streams: torch.Tensor,
    w_attn_write: torch.Tensor,
    w_attn_ret: torch.Tensor,
    ffn_read_logit: torch.Tensor,
    ffn_norm_w: torch.Tensor,
    ffn_quantize: bool,
    w_ffn_write: torch.Tensor,
    w_ffn_ret: torch.Tensor,
    next_read_logit1: torch.Tensor,
    next_w1: torch.Tensor,
    next_quant1: bool,
    next_read_logit2: torch.Tensor | None,
    next_w2: torch.Tensor | None,
    next_quant2: bool,
    use_bf12: bool,
) -> tuple[tuple[int, int], bool] | None:
    \"\"\"Strict fail-closed pre-check BEFORE Step 1 of 2-microbatch ping-pong.

    Returns `((m0, m1), is_moe_pp)` when EVERY precondition across ALL steps
    (6-step Dense or 11-step MoE) is satisfied, else `None` (never leaves an
    orphaned pending handle on `PcieTp2Workspace`).
    \"\"\"
    if torch.cuda.is_current_stream_capturing():
        return None
    if envs.VLLM_BATCH_INVARIANT:
        return None
    if os.getenv("VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL") == "0":
        return None
    if not (use_pcie_fused_ar_wide_residual() and use_pcie_prefill_pingpong()):
        return None
    if not (
        model_parallel_is_initialized()
        and get_tp_group().world_size == 2
        and get_dcp_world_size_and_rank()[0] == 1
    ):
        return None
    if (
        not streams.is_cuda
        or not attn_out.is_cuda
        or streams.ndim != 2
        or not streams.is_contiguous()
        or streams.dtype not in (torch.float32, torch.bfloat16)
        or attn_out.device != streams.device
        or int(attn_out.shape[0]) != int(streams.shape[0])
    ):
        return None
    if norm_gate is not None and (
        not norm_gate.is_cuda
        or norm_gate.device != streams.device
        or int(norm_gate.shape[0]) != int(streams.shape[0])
    ):
        return None
    num_tokens, width = int(streams.shape[0]), int(streams.shape[1])
    hidden_size = int(next_w1.shape[0]) if next_w1.ndim == 1 else 0
    if (
        hidden_size <= 0
        or (hidden_size % 32) != 0
        or width <= 0
        or (width % hidden_size) != 0
    ):
        return None
    num_streams = width // hidden_size
    if not (1 <= num_streams <= 8):
        return None
    if (
        ffn_quantize
        or next_quant1
        or (next_read_logit2 is not None and next_quant2)
    ) and (hidden_size % 128) != 0:
        return None
    dev = streams.device
    for logit in (w_attn_write, w_attn_ret, ffn_read_logit, w_ffn_write, w_ffn_ret, next_read_logit1):
        if (
            not logit.is_cuda
            or logit.device != dev
            or logit.dtype != torch.float32
            or tuple(logit.shape) != (num_streams,)
        ):
            return None
    for w in (ffn_norm_w, next_w1):
        if (
            not w.is_cuda
            or w.device != dev
            or w.dtype != torch.bfloat16
            or tuple(w.shape) != (hidden_size,)
        ):
            return None
    if next_read_logit2 is not None and (
        next_w2 is None
        or not next_read_logit2.is_cuda
        or next_read_logit2.device != dev
        or next_read_logit2.dtype != torch.float32
        or tuple(next_read_logit2.shape) != (num_streams,)
        or not next_w2.is_cuda
        or next_w2.device != dev
        or next_w2.dtype != torch.bfloat16
        or tuple(next_w2.shape) != (hidden_size,)
    ):
        return None
    if _get_or_create_workspace(hidden_size, num_streams) is not None:
        return None

    from vllm.models.mistral.mistral_large5.nvidia.mlp import (
        ClampedReLU2FeedForward,
    )
    from vllm.models.mistral.mistral_large5.nvidia.moe import MistralLatentMoE

    mlp = getattr(layer, "mlp", None)
    overlap = getattr(layer, "routed_moe_overlap", None)
    self_attn = getattr(layer, "self_attn", None)
    if self_attn is None or getattr(
        getattr(self_attn, "o_proj", None), "reduce_results", True
    ):
        return None

    is_moe_pp = False
    if isinstance(mlp, ClampedReLU2FeedForward):
        if overlap is not None or getattr(mlp.w2, "reduce_results", True):
            return None
    elif isinstance(mlp, MistralLatentMoE):
        if overlap is None or getattr(mlp.shared_experts.w2, "reduce_results", True):
            return None
        if not overlap.can_submit_async_routed_ar_1slot(use_bf12=use_bf12):
            return None
        pending = overlap.pending
        if (
            pending is None
            or pending.device != dev
            or int(pending.shape[0]) != num_tokens
        ):
            return None
        is_moe_pp = True
    else:
        return None

    split = flan_pcie_tp2_can_pingpong_split(
        num_tokens, hidden_size, use_bf12=use_bf12
    )
    if split is None:
        return None
    ws_dev_idx = int(_PCIE_BULK_STATE.get("device_idx", -1))
    if ws_dev_idx >= 0 and dev.index != ws_dev_idx:
        return None
    return split, is_moe_pp


def _mistral_large5_block_tail_pp_fake(
    attn_out: torch.Tensor,
    norm_gate: torch.Tensor | None,
    streams: torch.Tensor,
    token: torch.Tensor | None,
    overlap_shortcut: torch.Tensor | None,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    pp_layer_name: LayerNameType,
    w_attn_write: torch.Tensor,
    w_attn_ret: torch.Tensor,
    max_forget: float,
    ffn_read_logit: torch.Tensor,
    ffn_norm_w: torch.Tensor,
    ffn_eps: float,
    ffn_store_normed: bool,
    ffn_quantize: bool,
    w_ffn_write: torch.Tensor,
    w_ffn_ret: torch.Tensor,
    next_read_logit1: torch.Tensor,
    next_w1: torch.Tensor,
    next_eps1: float,
    next_store1: bool,
    next_quant1: bool,
    next_read_logit2: torch.Tensor | None,
    next_w2: torch.Tensor | None,
    next_eps2: float,
    next_store2: bool,
    next_quant2: bool,
) -> _Outputs:
    del (
        attn_out,
        norm_gate,
        token,
        overlap_shortcut,
        quant_data,
        quant_scale,
        pp_layer_name,
        w_attn_write,
        w_attn_ret,
        ffn_read_logit,
        ffn_norm_w,
        ffn_eps,
        ffn_store_normed,
        ffn_quantize,
    )
    hidden_size = next_w1.shape[0]
    return _fused_wide_write_read_rms_norm_fake(
        streams,
        streams[:, :hidden_size],
        None,
        w_ffn_write,
        w_ffn_ret,
        max_forget,
        next_read_logit1,
        next_w1,
        next_eps1,
        next_store1,
        next_quant1,
        next_read_logit2,
        next_w2,
        next_eps2,
        next_store2,
        next_quant2,
    )


def _mistral_large5_block_tail_pp(
    attn_out: torch.Tensor,
    norm_gate: torch.Tensor | None,
    streams: torch.Tensor,
    token: torch.Tensor | None,
    overlap_shortcut: torch.Tensor | None,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    pp_layer_name: LayerNameType,
    w_attn_write: torch.Tensor,
    w_attn_ret: torch.Tensor,
    max_forget: float,
    ffn_read_logit: torch.Tensor,
    ffn_norm_w: torch.Tensor,
    ffn_eps: float,
    ffn_store_normed: bool,
    ffn_quantize: bool,
    w_ffn_write: torch.Tensor,
    w_ffn_ret: torch.Tensor,
    next_read_logit1: torch.Tensor,
    next_w1: torch.Tensor,
    next_eps1: float,
    next_store1: bool,
    next_quant1: bool,
    next_read_logit2: torch.Tensor | None,
    next_w2: torch.Tensor | None,
    next_eps2: float,
    next_store2: bool,
    next_quant2: bool,
) -> _Outputs:
    \"\"\"Dynamo-safe Wave B12 decoder block tail supporting 2-microbatch prefill ping-pong.

    - Case A1 (Dense MLP eager prefill): 6-step strict-FIFO 2-slot ping-pong
      overlapping `o_proj(mb1)`, `dense(mb0)`, `dense(mb1)` with PCIe CE-DMA.
    - Case A2 (Routed MoE + overlap eager prefill): 11-step strict-FIFO 2-slot
      ping-pong (`mix0, mix1, routed, sh0, sh1`) without splitting FITQ2 or epilogue.
    - Case B (Decode CUDA graphs `M <= 64` & any fallback): 100% exact Wave B11
      single-batch execution sequence.
    \"\"\"
    layer = _get_block_tail_pp_layer(pp_layer_name)
    use_bf12 = os.getenv("FLAN_ML5_PCIE_BULK_AR_DMA_BF12", "1") == "1"
    pp_plan = _can_use_block_tail_pp(
        layer=layer,
        attn_out=attn_out,
        norm_gate=norm_gate,
        streams=streams,
        w_attn_write=w_attn_write,
        w_attn_ret=w_attn_ret,
        ffn_read_logit=ffn_read_logit,
        ffn_norm_w=ffn_norm_w,
        ffn_quantize=ffn_quantize,
        w_ffn_write=w_ffn_write,
        w_ffn_ret=w_ffn_ret,
        next_read_logit1=next_read_logit1,
        next_w1=next_w1,
        next_quant1=next_quant1,
        next_read_logit2=next_read_logit2,
        next_w2=next_w2,
        next_quant2=next_quant2,
        use_bf12=use_bf12,
    )

    if pp_plan is not None:
        (m0, _m1), is_moe_pp = pp_plan
        mlp = layer.mlp  # type: ignore[attr-defined]
        read2 = next_read_logit2 is not None

        def _make_ffn_in(
            out_f: torch.Tensor, q_f: torch.Tensor, sc_f: torch.Tensor
        ) -> torch.Tensor | QuantizedActivation:
            if ffn_quantize:
                return QuantizedActivation(
                    data=q_f,
                    scale=sc_f,
                    orig_dtype=ffn_norm_w.dtype,
                    orig_shape=q_f.shape,
                    quant_key=kMxfp8Dynamic,
                )
            return out_f

        # Step 1: o_proj(mb0) -> submit h_mix0 (slot 0)
        m0_out = _run_mixer_oproj(
            layer,
            attn_out[:m0],
            norm_gate[:m0] if norm_gate is not None else None,
        )
        h_mix0 = flan_pcie_tp2_all_reduce_wide_dma_submit(
            m0_out, use_bf12=use_bf12
        )
        if h_mix0 is None:
            raise RuntimeError("block_tail_pp: h_mix0 submit failed after pre-check")

        # Step 2: o_proj(mb1) -> submit h_mix1 (slot 1)
        m1_out = _run_mixer_oproj(
            layer,
            attn_out[m0:],
            norm_gate[m0:] if norm_gate is not None else None,
        )
        h_mix1 = flan_pcie_tp2_all_reduce_wide_dma_submit(
            m1_out, use_bf12=use_bf12
        )
        if h_mix1 is None:
            raise RuntimeError("block_tail_pp: h_mix1 submit failed after pre-check")

        mid_streams = torch.empty_like(
            streams, memory_format=torch.contiguous_format
        )
        out_f0, q_f0, sc_f0 = _read_outputs(
            streams[:m0], ffn_norm_w, ffn_store_normed, ffn_quantize
        )

        # Step 3: finish h_mix0 into mid_streams[:m0] + ffn0 (slot 0 freed)
        ok = flan_pcie_tp2_all_reduce_wide_dma_finish(
            handle=h_mix0,
            streams=streams[:m0],
            extra_update=None,
            write_logit=w_attn_write,
            retention_logit=w_attn_ret,
            max_forget=max_forget,
            read_logit1=ffn_read_logit,
            weight1=ffn_norm_w,
            eps1=ffn_eps,
            store_normed1=ffn_store_normed,
            quantize1=ffn_quantize,
            read_logit2=None,
            weight2=None,
            eps2=0.0,
            store_normed2=False,
            quantize2=False,
            new_streams=mid_streams[:m0],
            out1=out_f0 if ffn_store_normed else None,
            q1=q_f0 if ffn_quantize else None,
            scales1=sc_f0 if ffn_quantize else None,
            out2=None,
            q2=None,
            scales2=None,
        )
        if not ok:
            raise RuntimeError("block_tail_pp: h_mix0 finish failed")
        ffn0 = _make_ffn_in(out_f0, q_f0, sc_f0)

        if not is_moe_pp:
            # --- Subcase A1: Dense MLP 6-step strict-FIFO ping-pong ---
            # Step 3b: dense(mb0) (overlaps h_mix1) -> submit h_den0 (slot 0)
            d0_out = mlp(ffn0)
            h_den0 = flan_pcie_tp2_all_reduce_wide_dma_submit(
                d0_out, use_bf12=use_bf12
            )
            if h_den0 is None:
                raise RuntimeError("block_tail_pp(dense): h_den0 submit failed")

            # Step 4: finish h_mix1 -> dense(mb1) (overlaps h_den0) -> submit h_den1 (slot 1)
            out_f1, q_f1, sc_f1 = _read_outputs(
                streams[m0:], ffn_norm_w, ffn_store_normed, ffn_quantize
            )
            ok = flan_pcie_tp2_all_reduce_wide_dma_finish(
                handle=h_mix1,
                streams=streams[m0:],
                extra_update=None,
                write_logit=w_attn_write,
                retention_logit=w_attn_ret,
                max_forget=max_forget,
                read_logit1=ffn_read_logit,
                weight1=ffn_norm_w,
                eps1=ffn_eps,
                store_normed1=ffn_store_normed,
                quantize1=ffn_quantize,
                read_logit2=None,
                weight2=None,
                eps2=0.0,
                store_normed2=False,
                quantize2=False,
                new_streams=mid_streams[m0:],
                out1=out_f1 if ffn_store_normed else None,
                q1=q_f1 if ffn_quantize else None,
                scales1=sc_f1 if ffn_quantize else None,
                out2=None,
                q2=None,
                scales2=None,
            )
            if not ok:
                raise RuntimeError("block_tail_pp(dense): h_mix1 finish failed")
            ffn1 = _make_ffn_in(out_f1, q_f1, sc_f1)
            d1_out = mlp(ffn1)
            h_den1 = flan_pcie_tp2_all_reduce_wide_dma_submit(
                d1_out, use_bf12=use_bf12
            )
            if h_den1 is None:
                raise RuntimeError("block_tail_pp(dense): h_den1 submit failed")

            # Step 5: finish h_den0 into full outputs [0:m0] (slot 0 freed)
            outputs = _fused_wide_write_read_rms_norm_fake(
                mid_streams,
                d0_out,
                None,
                w_ffn_write,
                w_ffn_ret,
                max_forget,
                next_read_logit1,
                next_w1,
                next_eps1,
                next_store1,
                next_quant1,
                next_read_logit2,
                next_w2,
                next_eps2,
                next_store2,
                next_quant2,
            )
            new_streams, out1, q1, scales1, out2, q2, scales2 = outputs
            ok = flan_pcie_tp2_all_reduce_wide_dma_finish(
                handle=h_den0,
                streams=mid_streams,
                extra_update=None,
                write_logit=w_ffn_write,
                retention_logit=w_ffn_ret,
                max_forget=max_forget,
                read_logit1=next_read_logit1,
                weight1=next_w1,
                eps1=next_eps1,
                store_normed1=next_store1,
                quantize1=next_quant1,
                read_logit2=next_read_logit2,
                weight2=next_w2,
                eps2=next_eps2,
                store_normed2=read2 and next_store2,
                quantize2=read2 and next_quant2,
                new_streams=new_streams,
                out1=out1 if next_store1 else None,
                q1=q1 if next_quant1 else None,
                scales1=scales1 if next_quant1 else None,
                out2=out2 if (read2 and next_store2) else None,
                q2=q2 if (read2 and next_quant2) else None,
                scales2=scales2 if (read2 and next_quant2) else None,
                slice_offset=0,
            )
            if not ok:
                raise RuntimeError("block_tail_pp(dense): h_den0 finish failed")

            # Step 6: finish h_den1 into full outputs [m0:M] (drains queue 1 -> 0)
            ok = flan_pcie_tp2_all_reduce_wide_dma_finish(
                handle=h_den1,
                streams=mid_streams,
                extra_update=None,
                write_logit=w_ffn_write,
                retention_logit=w_ffn_ret,
                max_forget=max_forget,
                read_logit1=next_read_logit1,
                weight1=next_w1,
                eps1=next_eps1,
                store_normed1=next_store1,
                quantize1=next_quant1,
                read_logit2=next_read_logit2,
                weight2=next_w2,
                eps2=next_eps2,
                store_normed2=read2 and next_store2,
                quantize2=read2 and next_quant2,
                new_streams=new_streams,
                out1=out1 if next_store1 else None,
                q1=q1 if next_quant1 else None,
                scales1=scales1 if next_quant1 else None,
                out2=out2 if (read2 and next_store2) else None,
                q2=q2 if (read2 and next_quant2) else None,
                scales2=scales2 if (read2 and next_quant2) else None,
                slice_offset=m0,
            )
            if not ok:
                raise RuntimeError("block_tail_pp(dense): h_den1 finish failed")
            return outputs

        # --- Subcase A2: Routed MoE 11-step strict-FIFO ping-pong ---
        overlap = layer.routed_moe_overlap  # type: ignore[attr-defined]
        assert overlap is not None

        # Step 3b: submit h_routed on overlap._pending_stream immediately into freed
        # slot 0 (queue=[h_mix1, h_routed]) so h_routed DMA overlaps sh0, h_mix1
        # finish, AND sh1!
        h_routed_pair = overlap.submit_async_routed_ar()
        if h_routed_pair is None:
            raise RuntimeError("block_tail_pp(moe): h_routed submit failed after pre-check")
        handle_a, raw_pending = h_routed_pair

        # Step 4: shared_experts(mb0) (overlaps h_mix1 + h_routed!)
        sh0_out = mlp.shared_experts(ffn0)

        # Step 5: finish h_mix1 into mid_streams[m0:] + ffn1 (slot 1 freed; queue=[h_routed])
        out_f1, q_f1, sc_f1 = _read_outputs(
            streams[m0:], ffn_norm_w, ffn_store_normed, ffn_quantize
        )
        ok = flan_pcie_tp2_all_reduce_wide_dma_finish(
            handle=h_mix1,
            streams=streams[m0:],
            extra_update=None,
            write_logit=w_attn_write,
            retention_logit=w_attn_ret,
            max_forget=max_forget,
            read_logit1=ffn_read_logit,
            weight1=ffn_norm_w,
            eps1=ffn_eps,
            store_normed1=ffn_store_normed,
            quantize1=ffn_quantize,
            read_logit2=None,
            weight2=None,
            eps2=0.0,
            store_normed2=False,
            quantize2=False,
            new_streams=mid_streams[m0:],
            out1=out_f1 if ffn_store_normed else None,
            q1=q_f1 if ffn_quantize else None,
            scales1=sc_f1 if ffn_quantize else None,
            out2=None,
            q2=None,
            scales2=None,
        )
        if not ok:
            raise RuntimeError("block_tail_pp(moe): h_mix1 finish failed")
        ffn1 = _make_ffn_in(out_f1, q_f1, sc_f1)

        # Step 6: submit h_sh0 (slot 1; queue=[h_routed, h_sh0])
        h_sh0 = flan_pcie_tp2_all_reduce_wide_dma_submit(
            sh0_out, use_bf12=use_bf12
        )
        if h_sh0 is None:
            raise RuntimeError("block_tail_pp(moe): h_sh0 submit failed")

        # Step 7: shared_experts(mb1) (overlaps h_routed + h_sh0!)
        sh1_out = mlp.shared_experts(ffn1)

        # Step 8: finish h_routed (slot 0 freed; queue=[h_sh0])
        routed_reduced = overlap.finish_async_routed_ar(handle_a, raw_pending)

        # Step 9: submit h_sh1 (slot 0; queue=[h_sh0, h_sh1])
        h_sh1 = flan_pcie_tp2_all_reduce_wide_dma_submit(
            sh1_out, use_bf12=use_bf12
        )
        if h_sh1 is None:
            raise RuntimeError("block_tail_pp(moe): h_sh1 submit failed")

        # Step 10: routed_epilogue(reduced=True) (overlaps h_sh0 + h_sh1!) + finish h_sh0 [0:m0]
        routed_output = overlap.epilogue(routed_reduced, True)
        if routed_output.dtype != torch.bfloat16:
            routed_output = routed_output.to(torch.bfloat16)
        outputs = _fused_wide_write_read_rms_norm_fake(
            mid_streams,
            sh0_out,
            routed_output,
            w_ffn_write,
            w_ffn_ret,
            max_forget,
            next_read_logit1,
            next_w1,
            next_eps1,
            next_store1,
            next_quant1,
            next_read_logit2,
            next_w2,
            next_eps2,
            next_store2,
            next_quant2,
        )
        new_streams, out1, q1, scales1, out2, q2, scales2 = outputs
        ok = flan_pcie_tp2_all_reduce_wide_dma_finish(
            handle=h_sh0,
            streams=mid_streams,
            extra_update=routed_output,
            write_logit=w_ffn_write,
            retention_logit=w_ffn_ret,
            max_forget=max_forget,
            read_logit1=next_read_logit1,
            weight1=next_w1,
            eps1=next_eps1,
            store_normed1=next_store1,
            quantize1=next_quant1,
            read_logit2=next_read_logit2,
            weight2=next_w2,
            eps2=next_eps2,
            store_normed2=read2 and next_store2,
            quantize2=read2 and next_quant2,
            new_streams=new_streams,
            out1=out1 if next_store1 else None,
            q1=q1 if next_quant1 else None,
            scales1=scales1 if next_quant1 else None,
            out2=out2 if (read2 and next_store2) else None,
            q2=q2 if (read2 and next_quant2) else None,
            scales2=scales2 if (read2 and next_quant2) else None,
            slice_offset=0,
        )
        if not ok:
            raise RuntimeError("block_tail_pp(moe): h_sh0 finish failed")

        # Step 11: finish h_sh1 [m0:M] (drains queue 1 -> 0, wait_exit=true)
        ok = flan_pcie_tp2_all_reduce_wide_dma_finish(
            handle=h_sh1,
            streams=mid_streams,
            extra_update=routed_output,
            write_logit=w_ffn_write,
            retention_logit=w_ffn_ret,
            max_forget=max_forget,
            read_logit1=next_read_logit1,
            weight1=next_w1,
            eps1=next_eps1,
            store_normed1=next_store1,
            quantize1=next_quant1,
            read_logit2=next_read_logit2,
            weight2=next_w2,
            eps2=next_eps2,
            store_normed2=read2 and next_store2,
            quantize2=read2 and next_quant2,
            new_streams=new_streams,
            out1=out1 if next_store1 else None,
            q1=q1 if next_quant1 else None,
            scales1=scales1 if next_quant1 else None,
            out2=out2 if (read2 and next_store2) else None,
            q2=q2 if (read2 and next_quant2) else None,
            scales2=scales2 if (read2 and next_quant2) else None,
            slice_offset=m0,
        )
        if not ok:
            raise RuntimeError("block_tail_pp(moe): h_sh1 finish failed")
        return outputs

    # --- Case B: Exact Wave B11 single-batch / decode CUDA-graph path ---
    from vllm.models.mistral.mistral_large5.nvidia.moe import MistralLatentMoE

    overlap = getattr(layer, "routed_moe_overlap", None)
    mlp = layer.mlp  # type: ignore[attr-defined]
    mixer_out = _run_mixer_oproj(layer, attn_out, norm_gate)
    if overlap is not None:
        assert overlap_shortcut is not None
        overlap.late_fork(overlap_shortcut, 1)
    mid_streams, ffn_out1, ffn_q1, ffn_sc1, _, _, _ = (
        _fused_allreduce_wide_write_read_rms_norm(
            streams,
            mixer_out,
            None,
            w_attn_write,
            w_attn_ret,
            max_forget,
            ffn_read_logit,
            ffn_norm_w,
            ffn_eps,
            ffn_store_normed,
            ffn_quantize,
            None,
            None,
            0.0,
            False,
            False,
        )
    )
    if overlap is not None and overlap.runs_side_all_reduce:
        assert overlap_shortcut is not None
        overlap.late_fork(overlap_shortcut, 2)
    ffn_input: torch.Tensor | QuantizedActivation = (
        QuantizedActivation(
            data=ffn_q1,
            scale=ffn_sc1,
            orig_dtype=ffn_norm_w.dtype,
            orig_shape=ffn_q1.shape,
            quant_key=kMxfp8Dynamic,
        )
        if ffn_quantize
        else ffn_out1
    )
    if isinstance(mlp, MistralLatentMoE):
        if overlap is not None:
            overlap.maybe_submit_async_routed_ar()
            shared_output = mlp.shared_experts(ffn_input)
            assert token is not None and overlap_shortcut is not None
            return _fused_allreduce_wide_moe_overlap(
                mid_streams,
                shared_output,
                token,
                overlap_shortcut,
                quant_data,
                quant_scale,
                _encode_layer_name(overlap.name),
                w_ffn_write,
                w_ffn_ret,
                max_forget,
                next_read_logit1,
                next_w1,
                next_eps1,
                next_store1,
                next_quant1,
                next_read_logit2,
                next_w2,
                next_eps2,
                next_store2,
                next_quant2,
            )
        assert overlap_shortcut is not None
        down_proj_in: torch.Tensor | QuantizedActivation = (
            QuantizedActivation(
                data=quant_data,
                scale=quant_scale,
                orig_dtype=overlap_shortcut.dtype,
                orig_shape=overlap_shortcut.shape,
                quant_key=kMxfp8Dynamic,
            )
            if (quant_data is not None and quant_scale is not None)
            else overlap_shortcut
        )
        routed_output, shared_output = mlp(
            ffn_input, overlap_shortcut, down_proj_in
        )
        return _fused_allreduce_wide_write_read_rms_norm(
            mid_streams,
            shared_output,
            routed_output,
            w_ffn_write,
            w_ffn_ret,
            max_forget,
            next_read_logit1,
            next_w1,
            next_eps1,
            next_store1,
            next_quant1,
            next_read_logit2,
            next_w2,
            next_eps2,
            next_store2,
            next_quant2,
        )
    dense_update = mlp(ffn_input)
    return _fused_allreduce_wide_write_read_rms_norm(
        mid_streams,
        dense_update,
        None,
        w_ffn_write,
        w_ffn_ret,
        max_forget,
        next_read_logit1,
        next_w1,
        next_eps1,
        next_store1,
        next_quant1,
        next_read_logit2,
        next_w2,
        next_eps2,
        next_store2,
        next_quant2,
    )


direct_register_custom_op(
    op_name="mistral_large5_fused_ar_wide_moe_overlap",
    op_func=_fused_allreduce_wide_moe_overlap,
    fake_impl=_fused_allreduce_wide_moe_overlap_fake,
)
direct_register_custom_op(
    op_name="mistral_large5_block_tail_pp",
    op_func=_mistral_large5_block_tail_pp,
    fake_impl=_mistral_large5_block_tail_pp_fake,
)""",
        marker="mistral_large5_block_tail_pp",
        desc="all_reduce_wide_residual: register Dynamo-safe mistral_large5_block_tail_pp custom op",
    )

    # =========================================================================
    # Target 9: models/mistral/mistral_large5/nvidia/model.py (3 hunks)
    # =========================================================================
    model_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/model.py"
    )
    touched.append(model_py)

    # H25: Update imports in model.py
    apply_hunk(
        model_py,
        old="""from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
    WideRead,
    WideReadResult,
    WideResidualConnection,
    WideResidualReadout,
    wide_reads,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import _encode_layer_name""",
        new="""from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
    WideRead,
    WideReadResult,
    WideResidualConnection,
    WideResidualReadout,
    _can_use_fused_wide_reads,
    _prepare_wide_read_args,
    _unpack_wide_read_outputs,
    wide_reads,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import LayerNameType, _encode_layer_name""",
        marker="_unpack_wide_read_outputs,",
        desc="model: import wide_residual helpers and LayerNameType",
    )

    # H26: Register MistralLarge5DecoderLayer for block_tail_pp in __init__
    apply_hunk(
        model_py,
        old="""        # Populated by MistralLarge5Model to fuse this block's final write with
        # the next block's reads (or the final readout on the last block).
        self.next_wide_reads: Callable[[], tuple[WideRead, ...]] | None = None""",
        new="""        # Populated by MistralLarge5Model to fuse this block's final write with
        # the next block's reads (or the final readout on the last block).
        self.next_wide_reads: Callable[[], tuple[WideRead, ...]] | None = None

        self._pp_layer_name: LayerNameType | None = None
        compilation_config = getattr(vllm_config, "compilation_config", None)
        if (
            self.fuse_wide_ar
            and self.mlp is not None
            and compilation_config is not None
        ):
            pp_name = f"{prefix}.block_tail_pp"
            if pp_name in compilation_config.static_forward_context:
                raise ValueError(f"Duplicate layer name: {pp_name}")
            compilation_config.static_forward_context[pp_name] = self
            self._pp_layer_name = _encode_layer_name(pp_name)""",
        marker='pp_name = f"{prefix}.block_tail_pp"',
        desc="model: register MistralLarge5DecoderLayer under block_tail_pp in static_forward_context",
    )

    # H27: Route static fused wide-AR post-mixer tail through mistral_large5_block_tail_pp
    apply_hunk(
        model_py,
        old="""        if isinstance(self.self_attn, MistralGDPAttention):
            assert normed is not None
            mixer_output = self.self_attn(
                positions, normed, qkv_gate_input=linear_input
            )
        else:
            mixer_output = self.self_attn(linear_input, normed_hidden_states=normed)""",
        new="""        if (
            self._pp_layer_name is not None
            and scatter is None
            and reduce_update
            and self.mlp is not None
            and self.next_wide_reads is not None
        ):
            next_reads = self.next_wide_reads()
            _pp_weight = next_reads[0].norm.weight
            if _can_use_fused_wide_reads(residual_streams, _pp_weight):
                assert self.ffn_wide_residual is not None
                assert self.post_attention_layernorm is not None
                if isinstance(self.self_attn, MistralGDPAttention):
                    assert normed is not None
                    attn_out, norm_gate = self.self_attn.forward_pre_oproj(
                        positions, normed, qkv_gate_input=linear_input
                    )
                else:
                    attn_out = self.self_attn.forward_pre_oproj(
                        linear_input, normed_hidden_states=normed
                    )
                    norm_gate = None

                ffn_w1 = (
                    self.mlp.shared_experts.w1
                    if isinstance(self.mlp, MistralLatentMoE)
                    else self.mlp.w1
                )
                ffn_read = WideRead(
                    self.ffn_wide_residual,
                    self.post_attention_layernorm,
                    ffn_w1,
                    store_normed=False,
                )
                _, _, ffn_args = _prepare_wide_read_args(
                    residual_streams, (ffn_read,)
                )
                next_store_normed, next_quantize, next_args = _prepare_wide_read_args(
                    residual_streams, next_reads
                )
                pp_token: torch.Tensor | None = None
                pp_shortcut: torch.Tensor | None = None
                pp_quant_data: torch.Tensor | None = None
                pp_quant_scale: torch.Tensor | None = None
                if overlap is not None:
                    pp_token = token
                    pp_shortcut = overlap_shortcut
                    pp_quant_data = quant_data
                    pp_quant_scale = quant_scale
                elif isinstance(self.mlp, MistralLatentMoE):
                    shortcut_opt, down_proj_input = block_input[1]
                    assert shortcut_opt is not None
                    pp_shortcut = shortcut_opt
                    if isinstance(down_proj_input, QuantizedActivation):
                        pp_quant_data = down_proj_input.data
                        pp_quant_scale = down_proj_input.scale
                new_streams, *pp_outputs = torch.ops.vllm.mistral_large5_block_tail_pp(
                    attn_out,
                    norm_gate,
                    residual_streams,
                    pp_token,
                    pp_shortcut,
                    pp_quant_data,
                    pp_quant_scale,
                    self._pp_layer_name,
                    self.attention_wide_residual.write_logit,
                    self.attention_wide_residual.retention_logit,
                    self.attention_wide_residual.max_forget,
                    *ffn_args[0],
                    self.ffn_wide_residual.write_logit,
                    self.ffn_wide_residual.retention_logit,
                    *next_args[0],
                    *(
                        next_args[1]
                        if len(next_args) == 2
                        else (None, None, 0.0, False, False)
                    ),
                )
                return new_streams, _unpack_wide_read_outputs(
                    tuple(pp_outputs),
                    next_store_normed,
                    next_quantize,
                    _pp_weight.dtype,
                )

        if isinstance(self.self_attn, MistralGDPAttention):
            assert normed is not None
            mixer_output = self.self_attn(
                positions, normed, qkv_gate_input=linear_input
            )
        else:
            mixer_output = self.self_attn(linear_input, normed_hidden_states=normed)""",
        marker="torch.ops.vllm.mistral_large5_block_tail_pp(",
        desc="model: route fused wide-AR post-mixer tail through mistral_large5_block_tail_pp",
    )

    # =========================================================================
    # Target 10: models/mistral/mistral_large5/nvidia/gdp_decode_prep.py (1 hunk)
    # =========================================================================
    gdp_prep_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/gdp_decode_prep.py"
    )
    touched.append(gdp_prep_py)

    # H28: Astra exact split-K shrink (eliminates 512 dead CTAs/step & flips EVEN_K=True)
    apply_hunk(
        gdp_prep_py,
        old="""    num_chunks = triton.cdiv(hidden, _GEMM_BLOCK_K)
    split_k = min(split_k, num_chunks)
    num_k_blocks = triton.cdiv(num_chunks, split_k)""",
        new="""    num_chunks = triton.cdiv(hidden, _GEMM_BLOCK_K)
    split_k = min(split_k, num_chunks)
    num_k_blocks = triton.cdiv(num_chunks, split_k)
    if os.environ.get("FLAN_ML5_GDP_PREP_EXACT_SPLITK", "1") == "1":
        split_k = triton.cdiv(num_chunks, num_k_blocks)""",
        marker="FLAN_ML5_GDP_PREP_EXACT_SPLITK",
        desc="gdp_decode_prep: shrink split_k to exact cdiv(num_chunks, num_k_blocks)",
    )

    return touched


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vllm-root",
        type=Path,
        default=Path(sysconfig.get_paths()["purelib"]) / "vllm",
        help="Path to the vllm package directory to patch.",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Skip py_compile validation after patching.",
    )
    args = parser.parse_args()
    touched = patch_all(args.vllm_root)
    if len(touched) != EXPECTED_TARGET_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_TARGET_COUNT} target files, got {len(touched)}"
        )
    if not args.no_compile:
        for p in touched:
            py_compile.compile(str(p), doraise=True)
    print(f"Patched & verified {len(touched)} files under {args.vllm_root}")


if __name__ == "__main__":
    main()
