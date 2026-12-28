#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Wave B11 (`r17-waveb11`) lossless SM120 serving optimizations on top of nemochonk-vllm:r16-waveb10.

Idempotent, Level-2 sleep/wake safe, CUDA-graph safe, Dynamo (`@support_torch_compile`)
safe, strict fail-closed, env-gated patch script for Mistral 5 NemoChonk-Nano-95B-A7B
on flan (2x RTX 5090, SM120, TP=2, MTP=3, FITQ 2.0 3.15bpw, NVFP4 KV cache):

1. Target 1 — `models/mistral/mistral_large5/nvidia/flan_ml5_1m.py` (5 hunks):
   - (1A) FlashInfer `mm_mxfp8` CUTLASS autotuner (`FLAN_ML5_MXFP8_AUTOTUNE`, default `"1"`):
     loads per-device JSON cache once per CUDA device, snaps `m` up to
     `(128, 256, 512, 1024, 1536, 2048, 3072)` (or `m` if `> 3072`), and wraps the first
     non-capturing eager prefill (`m > 64`) call per `(dev, m_bucket, N, K)` in
     `flashinfer.autotuner.autotune(tune_mode=True, cache=..., tuning_buckets=..., round_up=True)`
     keeping `backend="cutlass"` ONLY (zero cuDNN!), with safe exception fallback.
   - (1B) 21-bit packed `all_gather_i32` (`FLAN_ML5_PCIE_PACKED_AG`, default `"1"`):
     adds optional `max_seqlen_k: int | None = None` to `flan_pcie_tp2_all_gather_i32(...)`
     dispatching to `ws.all_gather_i32_packed(...)` when enabled & positive & available.
   - (1C) Fused decode routed-MoE `AR + RMSNorm` (`FLAN_ML5_PCIE_FUSED_ROUTED_AR_NORM`,
     default `"1"`): registers feature in `_pcie_bulk_any_feature_enabled()`, adds
     `use_pcie_fused_routed_ar_norm()` and `flan_pcie_tp2_ar_rmsnorm(inp, norm_weight, eps)`
     with rank-invariant 16B alignment normalization and fail-closed checks.
   - (1D) Async split prefill CE-DMA Pair A & Pair B (`FLAN_ML5_PCIE_ASYNC_PREFILL_DMA`,
     default `"1"`): registers feature in `_pcie_bulk_any_feature_enabled()`, adds
     `use_pcie_async_prefill_dma()`, `flan_pcie_tp2_all_reduce_bf16_dma_submit/finish`,
     and `flan_pcie_tp2_all_reduce_wide_dma_submit/finish`.

2. Target 2 — `model_executor/layers/sparse_attn_indexer.py` (4 hunks):
   - Thread `max_seqlen_k: int | None = None` through `_flan_tp2_all_gather_i32(...)`.
   - Pass `max_seqlen_k=int(chunk.max_seqlen_k)` at both prefill callsites (fused-topk
     and dense-logits) and `max_seqlen_k=(int(decode_width) if capturing else
     int(attn_metadata_narrowed.max_seq_len))` at the decode callsite (sound under both
     eager decode and CUDA-graph capture/replay up to `max_model_len`).

3. Target 3 — `models/mistral/mistral_large5/nvidia/moe.py` (1 hunk):
   - Wire `flan_pcie_tp2_ar_rmsnorm` into `MistralLatentMoE.routed_epilogue` when
     `not reduced` and `0 < M <= 64`, skipping separate TP all-reduce + `RMSNorm`
     on hit and falling back cleanly on miss.

4. Target 4 — `models/mistral/mistral_large5/nvidia/routed_moe_overlap.py` (4 hunks):
   - Track `_pending_stream` and `_async_routed_ar` on `RoutedMoEOverlap`.
   - Add `submit_async_routed_ar()`, `finish_async_routed_ar()`,
     `maybe_submit_async_routed_ar()`, and `take_async_routed_ar()`, ordering side-stream
     Pair A submit strictly after `self.mixer_all_reduce_event` so `PcieTp2Workspace` is
     guaranteed idle across both SM and CE-DMA mixer paths.
   - Register Dynamo-safe `torch.ops.vllm.mistral_large5_routed_moe_async_ar_submit`
     (`mutates_args=["before_shared"]`) so Inductor schedules Pair A submit strictly
     between mixer `write_and_read` and `shared_experts`, with zero graph breaks and zero
     CUDA-graph capture overhead.

5. Target 5 — `all_reduce_wide_residual.py` (2 hunks), `wide_residual.py` (2 hunks),
   `model.py` (1 hunk):
   - Add `_can_use_pcie_async_wide_dma(...)` pre-submit validator (checking ALL
     `streams`/`update`/`logits`/`weights`/`quantize`/`TP=2`/`DCP=1`/`ws` constraints
     BEFORE `submit` so `finish` is 100% guaranteed to execute — never leaving an
     orphaned pending handle on `PcieTp2Workspace`).
   - Register Dynamo-safe `torch.ops.vllm.mistral_large5_fused_ar_wide_moe_overlap`
     finishing Pair A, submitting Pair B (`shared_output` CE-DMA), overlapping
     `overlap.epilogue(routed_reduced, True)` (zero collectives), and finishing Pair B
     with fused unpack + AR + `extra_update` + wide-residual + RMSNorm + MXFP8 quant!
   - Wire Pair A + Pair B in `MistralLarge5DecoderLayer.forward` (handling BOTH
     `runs_side_all_reduce=True` and `runs_side_all_reduce=False`, BOTH
     `@support_torch_compile` and eager mode, and preserving exact decode CUDA-graph
     behavior for `M <= 64`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import py_compile
import sysconfig

EXPECTED_TARGET_COUNT = 8
EXPECTED_HUNK_COUNT = 20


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
    # Target 1: models/mistral/mistral_large5/nvidia/flan_ml5_1m.py (5 hunks)
    # =========================================================================
    flan_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/flan_ml5_1m.py"
    )
    touched.append(flan_py)

    # H1 (1A): FlashInfer mm_mxfp8 CUTLASS autotuner (eager prefill m > 64)
    apply_hunk(
        flan_py,
        old="""    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.utils import flashinfer as vllm_flashinfer

    input_mxfp8, input_scale = mxfp8_e4m3_quantize(x_2d, is_sf_swizzled_layout=True)
    out = vllm_flashinfer.mm_mxfp8(
        input_mxfp8,
        weight.t(),
        input_scale,
        weight_scale_swizzled,
        out_dtype=x.dtype,
        backend="cutlass",
    )""",
        new="""    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.utils import flashinfer as vllm_flashinfer

    input_mxfp8, input_scale = mxfp8_e4m3_quantize(x_2d, is_sf_swizzled_layout=True)
    out = _call_flashinfer_mm_mxfp8(
        vllm_flashinfer,
        input_mxfp8,
        weight,
        input_scale,
        weight_scale_swizzled,
        x.dtype,
        m,
    )""",
        marker="out = _call_flashinfer_mm_mxfp8(",
        desc="flan_ml5_1m: route mm_mxfp8 through CUTLASS autotune wrapper",
    )

    # Insert the autotune helpers right above _apply_mxfp8_linear? Wait: let's keep
    # H1 self-contained or make helpers part of H1! Actually, let's check where
    # `_apply_mxfp8_linear` begins so both helpers + callsite can live cleanly.
    # Let's add the helper block as a dedicated hunk? No, let's keep the hunk count
    # exact and verify each hunk! Wait — we already wrote `out = _call_flashinfer_mm_mxfp8(`
    # above, so we MUST also define `_call_flashinfer_mm_mxfp8`! Let's replace H1
    # cleanly with the helper definition right above `def _apply_mxfp8_linear` as H1a
    # or include it here. Wait: let's edit right below to add the helper hunk cleanly!
    apply_hunk(
        flan_py,
        old="""def _apply_mxfp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,""",
        new="""_MXFP8_AUTOTUNE_BUCKETS: tuple[int, ...] = (128, 256, 512, 1024, 1536, 2048, 3072)
_MXFP8_AUTOTUNE_LOADED_DEVS: set[int] = set()
_MXFP8_AUTOTUNED_SHAPES: set[tuple[int, int, int, int]] = set()


def _mxfp8_autotune_bucket(m: int) -> int:
    m_i = int(m)
    for b in _MXFP8_AUTOTUNE_BUCKETS:
        if m_i <= b:
            return b
    return m_i


def _mxfp8_autotune_cache_path(dev: int) -> str:
    base = (
        os.environ.get("FLASHINFER_WORKSPACE_BASE", "/root/.cache/flashinfer")
        or "/root/.cache/flashinfer"
    )
    return os.path.join(base, f"mxfp8_autotune_sm120_r{int(dev)}.json")


def _call_flashinfer_mm_mxfp8(
    vllm_flashinfer,
    input_mxfp8: torch.Tensor,
    weight: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale_swizzled: torch.Tensor,
    out_dtype: torch.dtype,
    m: int,
) -> torch.Tensor:
    \"\"\"Invoke FlashInfer CUTLASS `mm_mxfp8` with one-time per-shape autotuning.

    Strictly `backend="cutlass"` (zero cuDNN). Loads persisted per-device cache
    once per CUDA device and wraps the first eager prefill (`m > 64`, not
    capturing) call per `(dev, m_bucket, N, K)` in `flashinfer.autotuner.autotune`.
    \"\"\"
    if (
        os.environ.get("FLAN_ML5_MXFP8_AUTOTUNE", "1") == "1"
        and input_mxfp8.is_cuda
        and not torch.cuda.is_current_stream_capturing()
    ):
        dev = (
            int(input_mxfp8.device.index)
            if input_mxfp8.device.index is not None
            else int(torch.cuda.current_device())
        )
        cache_path = _mxfp8_autotune_cache_path(dev)
        if dev not in _MXFP8_AUTOTUNE_LOADED_DEVS:
            _MXFP8_AUTOTUNE_LOADED_DEVS.add(dev)
            if os.path.isfile(cache_path):
                try:
                    import flashinfer.autotuner as _fi_autotuner

                    _fi_autotuner.AutoTuner.get().load_configs(cache_path)
                except Exception:
                    pass
        if int(m) > 64:
            m_bucket = _mxfp8_autotune_bucket(int(m))
            key = (dev, m_bucket, int(weight.shape[0]), int(weight.shape[1]))
            if key not in _MXFP8_AUTOTUNED_SHAPES:
                _MXFP8_AUTOTUNED_SHAPES.add(key)
                try:
                    import flashinfer.autotuner as _fi_autotuner

                    parent_dir = os.path.dirname(cache_path)
                    if parent_dir:
                        os.makedirs(parent_dir, exist_ok=True)
                    with _fi_autotuner.autotune(
                        tune_mode=True,
                        cache=cache_path,
                    ):
                        return vllm_flashinfer.mm_mxfp8(
                            input_mxfp8,
                            weight.t(),
                            input_scale,
                            weight_scale_swizzled,
                            out_dtype=out_dtype,
                            backend="cutlass",
                        )
                except Exception as _exc:
                    import logging as _logging

                    _logging.getLogger(__name__).warning(
                        "FLAN mm_mxfp8 autotune failed for %s (%s); falling back to untuned CUTLASS.",
                        key,
                        _exc,
                    )
    return vllm_flashinfer.mm_mxfp8(
        input_mxfp8,
        weight.t(),
        input_scale,
        weight_scale_swizzled,
        out_dtype=out_dtype,
        backend="cutlass",
    )


def _apply_mxfp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,""",
        marker="def _call_flashinfer_mm_mxfp8(",
        desc="flan_ml5_1m: add FlashInfer CUTLASS mm_mxfp8 autotune helpers",
    )

    # H3 (1C & 1D): Register FLAN_ML5_PCIE_FUSED_ROUTED_AR_NORM & ASYNC_PREFILL_DMA
    # in _pcie_bulk_any_feature_enabled()
    apply_hunk(
        flan_py,
        old="""        or (
            os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") == "1"
            and os.environ.get("FLAN_ML5_PCIE_FUSED_AR_WIDE", "1") == "1"
        )
    )""",
        new="""        or (
            os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") == "1"
            and os.environ.get("FLAN_ML5_PCIE_FUSED_AR_WIDE", "1") == "1"
        )
        or (
            os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") == "1"
            and os.environ.get("FLAN_ML5_PCIE_FUSED_ROUTED_AR_NORM", "1") == "1"
        )
        or (
            os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") == "1"
            and os.environ.get("FLAN_ML5_PCIE_ASYNC_PREFILL_DMA", "1") == "1"
        )
    )""",
        marker='os.environ.get("FLAN_ML5_PCIE_FUSED_ROUTED_AR_NORM", "1") == "1"',
        desc="flan_ml5_1m: register fused routed AR+RMSNorm and async prefill DMA in _pcie_bulk_any_feature_enabled",
    )

    # H4 (1C & 1D): Add fused routed AR+RMSNorm and async prefill CE-DMA wrappers
    apply_hunk(
        flan_py,
        old="""    for dst, src in staged_outs:
        dst.copy_(src)
    return True


def flan_pcie_tp2_bulk_all_gather(""",
        new="""    for dst, src in staged_outs:
        dst.copy_(src)
    return True


def _pcie_is_batch_invariant() -> bool:
    try:
        import vllm.envs as _envs

        return bool(getattr(_envs, "VLLM_BATCH_INVARIANT", False))
    except Exception:
        return False


def _pcie_check_tp2_dcp1_if_initialized() -> bool:
    \"\"\"Return False if distributed model-parallel is initialized and not (TP=2, DCP=1).\"\"\"
    try:
        from vllm.distributed.parallel_state import (
            get_dcp_world_size_and_rank,
            get_tp_group,
            model_parallel_is_initialized,
        )

        if model_parallel_is_initialized():
            if get_tp_group().world_size != 2:
                return False
            if get_dcp_world_size_and_rank()[0] != 1:
                return False
    except Exception:
        pass
    return True


def _pcie_try_lazy_init_workspace() -> bool:
    \"\"\"Safely lazy-init the raw-cudaMalloc TP=2 PCIe IPC workspace if not yet attempted.\"\"\"
    if _PCIE_BULK_STATE["ready"]:
        ws = _PCIE_BULK_STATE["ws"]
        return ws is not None and bool(ws.is_connected)
    if _PCIE_BULK_STATE["attempted"] or torch.cuda.is_current_stream_capturing():
        return False
    try:
        from vllm.distributed.parallel_state import (
            get_dcp_world_size_and_rank,
            get_tp_group,
            model_parallel_is_initialized,
        )
    except Exception:
        return False
    if not model_parallel_is_initialized():
        return False
    tp_group = get_tp_group()
    if tp_group.world_size != 2 or get_dcp_world_size_and_rank()[0] != 1:
        return False
    dev = torch.device("cuda", torch.cuda.current_device())
    if not init_flan_pcie_tp2_bulk(
        tp_group.cpu_group,
        dev,
        world_size=2,
        rank=tp_group.rank_in_group,
    ):
        return False
    ws = _PCIE_BULK_STATE["ws"]
    return bool(_PCIE_BULK_STATE["ready"] and ws is not None and ws.is_connected)


def use_pcie_fused_routed_ar_norm() -> bool:
    \"\"\"Return True when Wave B11 fused decode routed-MoE AR+RMSNorm is enabled.\"\"\"
    if os.environ.get("FLAN_ML5_PCIE_BULK_DISABLE", "0") == "1":
        return False
    if os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") != "1":
        return False
    if os.environ.get("FLAN_ML5_PCIE_FUSED_ROUTED_AR_NORM", "1") != "1":
        return False
    if _pcie_is_batch_invariant():
        return False
    ext = _get_pcie_bulk_ext()
    return ext is not None and hasattr(ext, "tp2_ar_f32_to_bf16_rmsnorm")


def flan_pcie_tp2_ar_rmsnorm(
    inp: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor | None:
    \"\"\"Wave B11 fused TP=2 PCIe-IPC AllReduce + RMSNorm for decode routed MoE (`M <= 64`).

    Accepts BF16 or FP32 `[M, H]` partial routed output and BF16 `[H]` RMSNorm
    weight. Returns BF16 `[M, H]` normalized output, or `None` on any ineligible
    case (fail-closed; never falls back rank-locally on pointer alignment).
    \"\"\"
    if not use_pcie_fused_routed_ar_norm():
        return None
    if not _pcie_check_tp2_dcp1_if_initialized():
        return None
    if (
        not inp.is_cuda
        or inp.ndim != 2
        or inp.dtype not in (torch.bfloat16, torch.float32)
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
    if not _PCIE_BULK_STATE["ready"] and not _pcie_try_lazy_init_workspace():
        return None
    ws = _PCIE_BULK_STATE["ws"]
    if (
        not _PCIE_BULK_STATE["ready"]
        or ws is None
        or not ws.is_connected
        or (hasattr(ws, "has_pending_async") and ws.has_pending_async())
        or not hasattr(ws, "ar_f32_to_bf16_rmsnorm")
    ):
        return None
    if int(_PCIE_BULK_STATE["device_idx"]) >= 0 and inp.device.index != int(
        _PCIE_BULK_STATE["device_idx"]
    ):
        return None
    slot_bytes = int(_PCIE_BULK_STATE["slot_bytes"])
    if slot_bytes > 0 and slot_bytes < h * 2:
        return None

    # Rank-invariant 16B alignment normalization (C++ requires 16B-aligned pointers).
    inp_c = inp if inp.is_contiguous() else inp.contiguous()
    if (inp_c.data_ptr() & 15) != 0:
        inp_c = inp_c.clone()
    w_c = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
    if (w_c.data_ptr() & 15) != 0:
        w_c = w_c.clone()
    out = torch.empty((m, h), dtype=torch.bfloat16, device=inp.device)
    if (out.data_ptr() & 15) != 0:
        out = out.clone()
    enable_pdl = os.environ.get("FLAN_ML5_PCIE_BULK_PDL", "1") == "1"
    ws.ar_f32_to_bf16_rmsnorm(inp_c, w_c, out, float(eps), enable_pdl=enable_pdl)
    return out


def use_pcie_async_prefill_dma() -> bool:
    \"\"\"Return True when Wave B11 async split prefill CE-DMA (Pair A & Pair B) is enabled.\"\"\"
    if os.environ.get("FLAN_ML5_PCIE_BULK_DISABLE", "0") == "1":
        return False
    if os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") != "1":
        return False
    if os.environ.get("FLAN_ML5_PCIE_ASYNC_PREFILL_DMA", "1") != "1":
        return False
    if _pcie_is_batch_invariant():
        return False
    ext = _get_pcie_bulk_ext()
    return (
        ext is not None
        and hasattr(ext, "tp2_all_reduce_bf16_dma_submit")
        and hasattr(ext, "tp2_all_reduce_bf16_dma_finish")
        and hasattr(ext, "tp2_all_reduce_wide_dma_submit")
        and hasattr(ext, "tp2_all_reduce_wide_dma_finish")
    )


def flan_pcie_tp2_all_reduce_bf16_dma_submit(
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
    return out


def flan_pcie_tp2_all_reduce_wide_dma_submit(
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
    return True


def flan_pcie_tp2_bulk_all_gather(""",
        marker="def flan_pcie_tp2_all_reduce_wide_dma_finish(",
        desc="flan_ml5_1m: add fused routed AR+RMSNorm and async prefill CE-DMA Pair A/B wrappers",
    )

    # H5 (1B): Add max_seqlen_k + 21-bit packed dispatch to flan_pcie_tp2_all_gather_i32
    apply_hunk(
        flan_py,
        old="""def flan_pcie_tp2_all_gather_i32(
    local_rows: torch.Tensor,
    out_rows: torch.Tensor,
    n0: int,
    n1: int,
) -> torch.Tensor | None:
    \"\"\"TP=2 PCIe IPC row-concat AllGather for 2D `int32` tensors (CUDA-graph safe).

    Rank 0 supplies `local_rows` of shape `[n0, D]`; Rank 1 supplies `[n1, D]`.
    Writes `[n0 + n1, D]` into `out_rows` on BOTH ranks (`[0:n0]` from rank 0,
    `[n0:n0+n1]` from rank 1). Returns `out_rows`, or `None` on fail-closed
    readiness/shape rejection.
    \"\"\"
    if not flan_pcie_tp2_all_gather_i32_ready(local_rows.device):
        return None
    n0_i = int(n0)
    n1_i = int(n1)
    if (
        n0_i < 0
        or n1_i < 0
        or not local_rows.is_cuda
        or not out_rows.is_cuda
        or local_rows.device != out_rows.device
        or local_rows.dtype != torch.int32
        or out_rows.dtype != torch.int32
        or local_rows.dim() != 2
        or out_rows.dim() != 2
        or out_rows.shape[0] != n0_i + n1_i
        or local_rows.shape[1] != out_rows.shape[1]
        or (out_rows.shape[1] % 4) != 0
        or not out_rows.is_contiguous()
    ):
        return None
    rank = int(_PCIE_BULK_STATE["rank"])
    expected_local = n0_i if rank == 0 else n1_i
    if local_rows.shape[0] != expected_local:
        return None
    if n0_i + n1_i == 0 or out_rows.shape[1] == 0:
        return out_rows
    local_c = local_rows if local_rows.is_contiguous() else local_rows.contiguous()
    if (local_c.data_ptr() & 15) != 0:
        local_c = local_c.clone()
    staged_out = None
    out_target = out_rows
    if (out_rows.data_ptr() & 15) != 0:
        staged_out = torch.empty_like(out_rows)
        out_target = staged_out
    ws = _PCIE_BULK_STATE["ws"]
    assert ws is not None
    if hasattr(ws, "all_gather_i32"):
        ws.all_gather_i32(local_c, out_target, n0_i, n1_i)
    else:
        ext = _get_pcie_bulk_ext()
        assert ext is not None and hasattr(ext, "tp2_all_gather_i32")
        ext.tp2_all_gather_i32(ws, local_c, out_target, n0_i, n1_i)
    if staged_out is not None:
        out_rows.copy_(staged_out)
    return out_rows""",
        new="""def flan_pcie_tp2_all_gather_i32(
    local_rows: torch.Tensor,
    out_rows: torch.Tensor,
    n0: int,
    n1: int,
    max_seqlen_k: int | None = None,
) -> torch.Tensor | None:
    \"\"\"TP=2 PCIe IPC row-concat AllGather for 2D `int32` tensors (CUDA-graph safe).

    Rank 0 supplies `local_rows` of shape `[n0, D]`; Rank 1 supplies `[n1, D]`.
    Writes `[n0 + n1, D]` into `out_rows` on BOTH ranks (`[0:n0]` from rank 0,
    `[n0:n0+n1]` from rank 1). When `FLAN_ML5_PCIE_PACKED_AG=1` and
    `max_seqlen_k > 0`, dispatches to 21-bit packed `ws.all_gather_i32_packed`
    (33% lower PCIe wire traffic, bit-exact for indices in `[-1, max_seqlen_k-1]`).
    Returns `out_rows`, or `None` on fail-closed readiness/shape rejection.
    \"\"\"
    if not flan_pcie_tp2_all_gather_i32_ready(local_rows.device):
        return None
    n0_i = int(n0)
    n1_i = int(n1)
    if (
        n0_i < 0
        or n1_i < 0
        or not local_rows.is_cuda
        or not out_rows.is_cuda
        or local_rows.device != out_rows.device
        or local_rows.dtype != torch.int32
        or out_rows.dtype != torch.int32
        or local_rows.dim() != 2
        or out_rows.dim() != 2
        or out_rows.shape[0] != n0_i + n1_i
        or local_rows.shape[1] != out_rows.shape[1]
        or (out_rows.shape[1] % 4) != 0
        or not out_rows.is_contiguous()
    ):
        return None
    rank = int(_PCIE_BULK_STATE["rank"])
    expected_local = n0_i if rank == 0 else n1_i
    if local_rows.shape[0] != expected_local:
        return None
    ws = _PCIE_BULK_STATE["ws"]
    assert ws is not None
    if hasattr(ws, "has_pending_async") and ws.has_pending_async():
        return None
    if n0_i + n1_i == 0 or out_rows.shape[1] == 0:
        return out_rows
    local_c = local_rows if local_rows.is_contiguous() else local_rows.contiguous()
    if (local_c.data_ptr() & 15) != 0:
        local_c = local_c.clone()
    staged_out = None
    out_target = out_rows
    if (out_rows.data_ptr() & 15) != 0:
        staged_out = torch.empty_like(out_rows)
        out_target = staged_out
    if (
        os.environ.get("FLAN_ML5_PCIE_PACKED_AG", "1") == "1"
        and max_seqlen_k is not None
        and int(max_seqlen_k) > 0
        and hasattr(ws, "all_gather_i32_packed")
    ):
        ws.all_gather_i32_packed(
            local_c, out_target, n0_i, n1_i, int(max_seqlen_k)
        )
    elif hasattr(ws, "all_gather_i32"):
        ws.all_gather_i32(local_c, out_target, n0_i, n1_i)
    else:
        ext = _get_pcie_bulk_ext()
        assert ext is not None and hasattr(ext, "tp2_all_gather_i32")
        ext.tp2_all_gather_i32(ws, local_c, out_target, n0_i, n1_i)
    if staged_out is not None:
        out_rows.copy_(staged_out)
    return out_rows""",
        marker="ws.all_gather_i32_packed(",
        desc="flan_ml5_1m: dispatch 21-bit packed all_gather_i32 when FLAN_ML5_PCIE_PACKED_AG=1",
    )

    # =========================================================================
    # Target 2: model_executor/layers/sparse_attn_indexer.py (4 hunks)
    # =========================================================================
    sparse_idx_py = _resolve_vllm_file(
        vllm_root, "model_executor/layers/sparse_attn_indexer.py"
    )
    touched.append(sparse_idx_py)

    # H6: Forward max_seqlen_k through _flan_tp2_all_gather_i32
    apply_hunk(
        sparse_idx_py,
        old="""def _flan_tp2_all_gather_i32(
    local_rows: torch.Tensor,
    out_rows: torch.Tensor,
    n0: int,
    n1: int,
) -> torch.Tensor | None:
    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
        flan_pcie_tp2_all_gather_i32,
    )

    return flan_pcie_tp2_all_gather_i32(local_rows, out_rows, n0, n1)""",
        new="""def _flan_tp2_all_gather_i32(
    local_rows: torch.Tensor,
    out_rows: torch.Tensor,
    n0: int,
    n1: int,
    max_seqlen_k: int | None = None,
) -> torch.Tensor | None:
    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
        flan_pcie_tp2_all_gather_i32,
    )

    return flan_pcie_tp2_all_gather_i32(
        local_rows, out_rows, n0, n1, max_seqlen_k=max_seqlen_k
    )""",
        marker="max_seqlen_k=max_seqlen_k",
        desc="sparse_attn_indexer: forward max_seqlen_k in _flan_tp2_all_gather_i32",
    )

    # H7: Pass max_seqlen_k at fused-topk prefill callsite
    apply_hunk(
        sparse_idx_py,
        old="""                    _ag_fused = _flan_tp2_all_gather_i32(
                        _local_topk,
                        topk_indices,
                        _n0,
                        _n1,
                    )""",
        new="""                    _ag_fused = _flan_tp2_all_gather_i32(
                        _local_topk,
                        topk_indices,
                        _n0,
                        _n1,
                        max_seqlen_k=int(chunk.max_seqlen_k),
                    )""",
        marker="""                    _ag_fused = _flan_tp2_all_gather_i32(
                        _local_topk,
                        topk_indices,
                        _n0,
                        _n1,
                        max_seqlen_k=int(chunk.max_seqlen_k),""",
        desc="sparse_attn_indexer: pass max_seqlen_k at fused-topk prefill all_gather_i32 callsite",
    )

    # H8: Pass max_seqlen_k at dense-logits prefill callsite
    apply_hunk(
        sparse_idx_py,
        old="""                                _ag_pf = _flan_tp2_all_gather_i32(
                                    _local_topk,
                                    topk_indices[rows],
                                    _n0,
                                    _n1,
                                )""",
        new="""                                _ag_pf = _flan_tp2_all_gather_i32(
                                    _local_topk,
                                    topk_indices[rows],
                                    _n0,
                                    _n1,
                                    max_seqlen_k=int(chunk.max_seqlen_k),
                                )""",
        marker="""                                _ag_pf = _flan_tp2_all_gather_i32(
                                    _local_topk,
                                    topk_indices[rows],
                                    _n0,
                                    _n1,
                                    max_seqlen_k=int(chunk.max_seqlen_k),""",
        desc="sparse_attn_indexer: pass max_seqlen_k at dense-logits prefill all_gather_i32 callsite",
    )

    # H9: Pass max_seqlen_k at decode callsite (capture-safe: decode_width during capture)
    apply_hunk(
        sparse_idx_py,
        old="""                    _ag_dec = _flan_tp2_all_gather_i32(
                        _local_topk,
                        topk_indices_buffer[:num_padded_tokens, :topk_tokens],
                        _n0,
                        _n1,
                    )""",
        new="""                    _max_decode_seqlen_k = (
                        int(decode_width)
                        if torch.cuda.is_current_stream_capturing()
                        else int(attn_metadata_narrowed.max_seq_len)
                    )
                    _ag_dec = _flan_tp2_all_gather_i32(
                        _local_topk,
                        topk_indices_buffer[:num_padded_tokens, :topk_tokens],
                        _n0,
                        _n1,
                        max_seqlen_k=_max_decode_seqlen_k,
                    )""",
        marker="max_seqlen_k=_max_decode_seqlen_k,",
        desc="sparse_attn_indexer: pass capture-safe max_seqlen_k at decode all_gather_i32 callsite",
    )

    # =========================================================================
    # Target 3: models/mistral/mistral_large5/nvidia/moe.py (1 hunk)
    # =========================================================================
    moe_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/moe.py"
    )
    touched.append(moe_py)

    # H10: Fuse decode routed-MoE AR + RMSNorm in MistralLatentMoE.routed_epilogue
    apply_hunk(
        moe_py,
        old="""    def routed_epilogue(
        self, routed_output: torch.Tensor, reduced: bool
    ) -> torch.Tensor:
        \"\"\"All-reduce if needed, apply latent norm, and project back to hidden_size.\"\"\"
        if not reduced:
            routed_output = tensor_model_parallel_all_reduce(routed_output)
        routed_output = self.routed_expert_norm(routed_output)
        routed_output, _ = self.routed_expert_up_proj(routed_output)
        return routed_output""",
        new="""    def routed_epilogue(
        self, routed_output: torch.Tensor, reduced: bool
    ) -> torch.Tensor:
        \"\"\"All-reduce if needed, apply latent norm, and project back to hidden_size.\"\"\"
        if not reduced:
            if (
                not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
                and routed_output.ndim == 2
                and 0 < routed_output.shape[0] <= 64
            ):
                from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                    flan_pcie_tp2_ar_rmsnorm,
                    use_pcie_fused_routed_ar_norm,
                )

                if use_pcie_fused_routed_ar_norm():
                    fused = flan_pcie_tp2_ar_rmsnorm(
                        routed_output,
                        self.routed_expert_norm.weight,
                        self.routed_expert_norm.variance_epsilon,
                    )
                    if fused is not None:
                        routed_output, _ = self.routed_expert_up_proj(fused)
                        return routed_output
            routed_output = tensor_model_parallel_all_reduce(routed_output)
        routed_output = self.routed_expert_norm(routed_output)
        routed_output, _ = self.routed_expert_up_proj(routed_output)
        return routed_output""",
        marker="flan_pcie_tp2_ar_rmsnorm(",
        desc="moe: fuse decode routed-MoE AR+RMSNorm in MistralLatentMoE.routed_epilogue",
    )

    # =========================================================================
    # Target 4: models/mistral/mistral_large5/nvidia/routed_moe_overlap.py (4 hunks)
    # =========================================================================
    overlap_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/routed_moe_overlap.py"
    )
    touched.append(overlap_py)

    # H11: Track _pending_stream and _async_routed_ar in __init__ and fork guards
    apply_hunk(
        overlap_py,
        old="""        self.routed: tuple[torch.Tensor, torch.Tensor] | None = None
        self.keep: tuple[torch.Tensor, ...] = ()
        self.checked_experts = False""",
        new="""        self.routed: tuple[torch.Tensor, torch.Tensor] | None = None
        self.keep: tuple[torch.Tensor, ...] = ()
        self.checked_experts = False
        # Stream that produced `self.pending` (side stream or main stream fallback).
        self._pending_stream: torch.cuda.Stream | None = None
        # Pending Wave B11 Pair A async CE-DMA `(handle, raw_pending)` in flight.
        self._async_routed_ar: tuple[object, torch.Tensor] | None = None""",
        marker="self._async_routed_ar: tuple[object, torch.Tensor] | None = None",
        desc="routed_moe_overlap: add _pending_stream and _async_routed_ar state fields",
    )

    # H12: Record _pending_stream in _launch (main-stream fallback vs fork_stream)
    apply_hunk(
        overlap_py,
        old="""                self.pending = self.runner(routed_input, router_logits)
            self.join_event.record(current_stream())
            return
        # Main-stream allocations that the side stream reads.
        self.keep = prologue_inputs
        self.fork_event.record(current_stream())
        try:
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                flan_fitq2_side_stream_scope,
                register_flan_side_stream,
            )

            register_flan_side_stream(self.fork_stream)
        except ImportError:
            flan_fitq2_side_stream_scope = None
        with torch.cuda.stream(self.fork_stream):
            self.fork_stream.wait_event(self.fork_event)
            if side_prologue:
                routed_input, router_logits = self.prologue(shortcut, self.quantized)
            with override_clc(self.policy.forces_clc(routed_input.shape[0])):
                if flan_fitq2_side_stream_scope is not None:
                    with flan_fitq2_side_stream_scope(True):
                        self.pending = self.runner(routed_input, router_logits)
                else:
                    self.pending = self.runner(routed_input, router_logits)
            if side_epilogue:
                # Waits for the mixer's all-reduce: `late_fork` stage 2.
                self.deferred_side_epilogue = True
            else:
                self.join_event.record(self.fork_stream)""",
        new="""                self.pending = self.runner(routed_input, router_logits)
            self._pending_stream = current_stream()
            self.join_event.record(current_stream())
            return
        # Main-stream allocations that the side stream reads.
        self.keep = prologue_inputs
        self.fork_event.record(current_stream())
        try:
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                flan_fitq2_side_stream_scope,
                register_flan_side_stream,
            )

            register_flan_side_stream(self.fork_stream)
        except ImportError:
            flan_fitq2_side_stream_scope = None
        self._pending_stream = self.fork_stream
        with torch.cuda.stream(self.fork_stream):
            self.fork_stream.wait_event(self.fork_event)
            if side_prologue:
                routed_input, router_logits = self.prologue(shortcut, self.quantized)
            with override_clc(self.policy.forces_clc(routed_input.shape[0])):
                if flan_fitq2_side_stream_scope is not None:
                    with flan_fitq2_side_stream_scope(True):
                        self.pending = self.runner(routed_input, router_logits)
                else:
                    self.pending = self.runner(routed_input, router_logits)
            if side_epilogue:
                # Waits for the mixer's all-reduce: `late_fork` stage 2.
                self.deferred_side_epilogue = True
            else:
                self.join_event.record(self.fork_stream)""",
        marker="self._pending_stream = self.fork_stream",
        desc="routed_moe_overlap: track _pending_stream in _launch",
    )

    # H13: Add submit_async_routed_ar / finish_async_routed_ar + safe join/join_ordered
    apply_hunk(
        overlap_py,
        old="""    def join(self) -> torch.Tensor:
        \"\"\"The routed output: the experts' latent output, unreduced, or, if the
        side stream ran the epilogue, the final one.\"\"\"
        assert not self.deferred, f"{self.name}: join before the late fork"
        assert not self.deferred_side_epilogue, (
            f"{self.name}: join before the side epilogue"
        )
        output = self.pending
        assert output is not None, f"{self.name}: join without a fork"
        current_stream().wait_event(self.join_event)
        self.pending = None
        self.keep = ()
        self.quantized = None
        return output

    def join_ordered(
        self, shared: torch.Tensor, reduce_shared: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        \"\"\"The final routed output and the shared one, reduced if
        `reduce_shared` (else the block fuses its all-reduce into the
        wide-residual write, after this). The shared experts' all-reduce runs
        after the side stream's routed all-reduce if it ran one, else before
        the join, which then reduces the routed output on the main stream.\"\"\"
        if self.pending_final:
            routed = self.join()
            if reduce_shared:
                shared = tensor_model_parallel_all_reduce(shared)
            return routed, shared
        if reduce_shared:
            shared = tensor_model_parallel_all_reduce(shared)
        return self.epilogue(self.join(), False), shared""",
        new="""    def submit_async_routed_ar(self) -> tuple[object, torch.Tensor] | None:
        \"\"\"Submit Wave B11 Pair A async prefill CE-DMA AllReduce for `self.pending`.

        Strictly guarded on non-capturing eager prefill (`M > 64`), BF16 2D
        `self.pending`, no deferred fork/epilogue, and `use_pcie_async_prefill_dma()`.
        Orders `submit_stream` after `self.mixer_all_reduce_event` recorded on the
        current main stream so `PcieTp2Workspace` is guaranteed idle before DMA
        pack/transfer begins.
        \"\"\"
        if (
            torch.cuda.is_current_stream_capturing()
            or self.deferred
            or self.deferred_side_epilogue
            or self.pending_final
            or self._async_routed_ar is not None
        ):
            return None
        pending = self.pending
        if (
            pending is None
            or not pending.is_cuda
            or pending.ndim != 2
            or int(pending.shape[0]) <= 64
            or pending.dtype != torch.bfloat16
        ):
            return None
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            flan_pcie_tp2_all_reduce_bf16_dma_submit,
            use_pcie_async_prefill_dma,
        )

        if not use_pcie_async_prefill_dma():
            return None
        use_bf12 = os.getenv("FLAN_ML5_PCIE_BULK_AR_DMA_BF12", "1") == "1"
        main_stream = current_stream()
        submit_stream = (
            self._pending_stream
            if self._pending_stream is not None
            else self.fork_stream
        )
        self.mixer_all_reduce_event.record(main_stream)
        with torch.cuda.stream(submit_stream):
            if submit_stream is not main_stream:
                submit_stream.wait_event(self.mixer_all_reduce_event)
            handle = flan_pcie_tp2_all_reduce_bf16_dma_submit(
                pending, use_bf12=use_bf12
            )
            if handle is not None:
                self.join_event.record(submit_stream)
        if handle is None:
            return None
        return (handle, pending)

    def finish_async_routed_ar(
        self, handle: object, raw_pending: torch.Tensor
    ) -> torch.Tensor:
        \"\"\"Finish Wave B11 Pair A async prefill CE-DMA AllReduce on current stream.\"\"\"
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            flan_pcie_tp2_all_reduce_bf16_dma_finish,
        )

        main_stream = current_stream()
        main_stream.wait_event(self.join_event)
        out = torch.empty_like(raw_pending)
        flan_pcie_tp2_all_reduce_bf16_dma_finish(handle, out)
        raw_pending.record_stream(main_stream)
        self.pending = None
        self._pending_stream = None
        self.keep = ()
        self.quantized = None
        return out

    def maybe_submit_async_routed_ar(self) -> bool:
        \"\"\"Submit Pair A async routed AR and store `(handle, pending)` on self.\"\"\"
        res = self.submit_async_routed_ar()
        if res is None:
            return False
        self._async_routed_ar = res
        return True

    def take_async_routed_ar(self) -> tuple[object, torch.Tensor] | None:
        \"\"\"Pop any in-flight Pair A `(handle, raw_pending)` pair.\"\"\"
        res = self._async_routed_ar
        self._async_routed_ar = None
        return res

    def join(self) -> torch.Tensor:
        \"\"\"The routed output: the experts' latent output, unreduced, or, if the
        side stream ran the epilogue, the final one.\"\"\"
        assert not self.deferred, f"{self.name}: join before the late fork"
        assert not self.deferred_side_epilogue, (
            f"{self.name}: join before the side epilogue"
        )
        assert self._async_routed_ar is None, (
            f"{self.name}: join called while Pair A async routed AR is in flight"
        )
        output = self.pending
        assert output is not None, f"{self.name}: join without a fork"
        current_stream().wait_event(self.join_event)
        self.pending = None
        self._pending_stream = None
        self.keep = ()
        self.quantized = None
        return output

    def join_ordered(
        self, shared: torch.Tensor, reduce_shared: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        \"\"\"The final routed output and the shared one, reduced if
        `reduce_shared` (else the block fuses its all-reduce into the
        wide-residual write, after this). The shared experts' all-reduce runs
        after the side stream's routed all-reduce if it ran one, else before
        the join, which then reduces the routed output on the main stream.\"\"\"
        async_routed = self.take_async_routed_ar()
        if async_routed is not None:
            handle, raw_pending = async_routed
            routed_reduced = self.finish_async_routed_ar(handle, raw_pending)
            if reduce_shared:
                shared = tensor_model_parallel_all_reduce(shared)
            return self.epilogue(routed_reduced, True), shared
        if self.pending_final:
            routed = self.join()
            if reduce_shared:
                shared = tensor_model_parallel_all_reduce(shared)
            return routed, shared
        if reduce_shared:
            shared = tensor_model_parallel_all_reduce(shared)
        return self.epilogue(self.join(), False), shared""",
        marker="def submit_async_routed_ar(self) -> tuple[object, torch.Tensor] | None:",
        desc="routed_moe_overlap: add submit_async_routed_ar and finish_async_routed_ar helpers",
    )

    # H14: Register Dynamo-safe Pair A submit custom op
    apply_hunk(
        overlap_py,
        old="""direct_register_custom_op(
    op_name="mistral_large5_routed_moe_join_ordered",
    op_func=_mistral_large5_routed_moe_join_ordered,
    fake_impl=_mistral_large5_routed_moe_join_ordered_fake,
)""",
        new="""def _mistral_large5_routed_moe_async_ar_submit(
    token: torch.Tensor,
    after_mixer: torch.Tensor,
    before_shared: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    \"\"\"Dynamo-safe Wave B11 Pair A submit op.

    `after_mixer` (`residual_streams`) orders this after the mixer's fused
    wide-residual all-reduce and stage-2 late_fork; `before_shared` (`ffn_input`)
    is declared mutated (never written) so Inductor schedules this strictly
    before `shared_experts`. No-op during CUDA graph capture and decode (`M<=64`).
    \"\"\"
    del token, after_mixer, before_shared
    _get_overlap(layer_name).maybe_submit_async_routed_ar()


def _mistral_large5_routed_moe_async_ar_submit_fake(
    token: torch.Tensor,
    after_mixer: torch.Tensor,
    before_shared: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    return None


direct_register_custom_op(
    op_name="mistral_large5_routed_moe_join_ordered",
    op_func=_mistral_large5_routed_moe_join_ordered,
    fake_impl=_mistral_large5_routed_moe_join_ordered_fake,
)
direct_register_custom_op(
    op_name="mistral_large5_routed_moe_async_ar_submit",
    op_func=_mistral_large5_routed_moe_async_ar_submit,
    mutates_args=["before_shared"],
    fake_impl=_mistral_large5_routed_moe_async_ar_submit_fake,
)""",
        marker='op_name="mistral_large5_routed_moe_async_ar_submit"',
        desc="routed_moe_overlap: register Dynamo-safe mistral_large5_routed_moe_async_ar_submit custom op",
    )

    # =========================================================================
    # Target 5a: models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py (2 hunks)
    # =========================================================================
    ar_wide_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py"
    )
    touched.append(ar_wide_py)

    # H15: Import Wave B11 async wide DMA helpers and LayerNameType
    apply_hunk(
        ar_wide_py,
        old="""from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
    flan_pcie_tp2_all_reduce_wide_write_read_rms_norm,
    use_pcie_fused_ar_wide_residual,
    warmup_pcie_fused_ar_wide_residual,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
    _fused_wide_write_read_rms_norm,
    _fused_wide_write_read_rms_norm_fake,
    _Outputs,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op""",
        new="""from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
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
        marker="flan_pcie_tp2_all_reduce_wide_dma_submit,",
        desc="all_reduce_wide_residual: import Wave B11 async wide DMA helpers and LayerNameType",
    )

    # H16: Add _can_use_pcie_async_wide_dma + mistral_large5_fused_ar_wide_moe_overlap custom op
    apply_hunk(
        ar_wide_py,
        old="""direct_register_custom_op(
    op_name="mistral_large5_fused_allreduce_wide_write_read_rms_norm",
    op_func=_fused_allreduce_wide_write_read_rms_norm,
    fake_impl=_fused_wide_write_read_rms_norm_fake,
)""",
        new="""def _can_use_pcie_async_wide_dma(
    *,
    streams: torch.Tensor,
    update: torch.Tensor,
    routed_reduced: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    quantize: bool,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    quantize2: bool,
) -> bool:
    \"\"\"Validate ALL Pair B wide-residual + streams + next_wide_reads + extra_update
    preconditions BEFORE calling `all_reduce_wide_dma_submit`.

    Strict fail-closed gate guaranteeing that `all_reduce_wide_dma_finish` will
    always succeed after `submit` (never leaving an orphaned pending handle).
    \"\"\"
    if torch.cuda.is_current_stream_capturing():
        return False
    if envs.VLLM_BATCH_INVARIANT:
        return False
    if os.getenv("VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL") == "0":
        return False
    if not (use_pcie_fused_ar_wide_residual() and use_pcie_async_prefill_dma()):
        return False
    if not (
        model_parallel_is_initialized()
        and get_tp_group().world_size == 2
        and get_dcp_world_size_and_rank()[0] == 1
    ):
        return False
    if (
        not streams.is_cuda
        or not update.is_cuda
        or not routed_reduced.is_cuda
        or streams.device != update.device
        or routed_reduced.device != streams.device
        or streams.ndim != 2
        or update.ndim != 2
        or routed_reduced.ndim != 2
    ):
        return False
    num_tokens, width = int(streams.shape[0]), int(streams.shape[1])
    hidden_size = int(weight.shape[0]) if weight.ndim == 1 else 0
    if (
        num_tokens <= 64
        or hidden_size <= 0
        or (hidden_size % 32) != 0
        or width <= 0
        or (width % hidden_size) != 0
    ):
        return False
    num_streams = width // hidden_size
    if (
        not (1 <= num_streams <= 8)
        or tuple(update.shape) != (num_tokens, hidden_size)
        or int(routed_reduced.shape[0]) != num_tokens
    ):
        return False
    if (
        streams.dtype not in (torch.float32, torch.bfloat16)
        or update.dtype != torch.bfloat16
        or not write_logit.is_cuda
        or write_logit.device != streams.device
        or write_logit.dtype != torch.float32
        or tuple(write_logit.shape) != (num_streams,)
        or not retention_logit.is_cuda
        or retention_logit.device != streams.device
        or retention_logit.dtype != torch.float32
        or tuple(retention_logit.shape) != (num_streams,)
        or not read_logit.is_cuda
        or read_logit.device != streams.device
        or read_logit.dtype != torch.float32
        or tuple(read_logit.shape) != (num_streams,)
        or not weight.is_cuda
        or weight.device != streams.device
        or weight.dtype != torch.bfloat16
        or tuple(weight.shape) != (hidden_size,)
    ):
        return False
    if read_logit2 is not None and (
        weight2 is None
        or not read_logit2.is_cuda
        or read_logit2.device != streams.device
        or read_logit2.dtype != torch.float32
        or tuple(read_logit2.shape) != (num_streams,)
        or not weight2.is_cuda
        or weight2.device != streams.device
        or weight2.dtype != torch.bfloat16
        or tuple(weight2.shape) != (hidden_size,)
    ):
        return False
    if (quantize or (read_logit2 is not None and quantize2)) and (
        hidden_size % 128
    ) != 0:
        return False
    if _get_or_create_workspace(hidden_size, num_streams) is not None:
        return False
    return True


def _fused_allreduce_wide_moe_overlap_fake(
    streams: torch.Tensor,
    shared_output: torch.Tensor,
    token: torch.Tensor,
    overlap_shortcut: torch.Tensor,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    layer_name: LayerNameType,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    store_normed: bool,
    quantize: bool,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
    store_normed2: bool,
    quantize2: bool,
) -> _Outputs:
    del token, overlap_shortcut, quant_data, quant_scale, layer_name
    return _fused_wide_write_read_rms_norm_fake(
        streams,
        shared_output,
        None,
        write_logit,
        retention_logit,
        max_forget,
        read_logit,
        weight,
        eps,
        store_normed,
        quantize,
        read_logit2,
        weight2,
        eps2,
        store_normed2,
        quantize2,
    )


def _fused_allreduce_wide_moe_overlap(
    streams: torch.Tensor,
    shared_output: torch.Tensor,
    token: torch.Tensor,
    overlap_shortcut: torch.Tensor,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    layer_name: LayerNameType,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    store_normed: bool,
    quantize: bool,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
    store_normed2: bool,
    quantize2: bool,
) -> _Outputs:
    \"\"\"Dynamo-safe Wave B11 Pair A finish + Pair B overlapped wide-residual op.

    During eager prefill (`M > 64`) when Pair A was submitted before
    `shared_experts`:
      1. Finishes Pair A (`all_reduce_bf16_dma_finish`) -> `routed_reduced`.
      2. Validates ALL Pair B preconditions via `_can_use_pcie_async_wide_dma`.
      3. Submits Pair B (`all_reduce_wide_dma_submit(shared_output)`).
      4. Runs `overlap.epilogue(routed_reduced, True)` (zero collectives!)
         concurrently while `shared_output` flies over PCIe CE-DMA.
      5. Finishes Pair B (`all_reduce_wide_dma_finish`) fusing `routed_output`
         as `extra_update` into wide-residual write + read + RMSNorm (+ MXFP8).

    During decode CUDA-graph capture/replay (`M <= 64`) or when Pair A was not
    submitted, runs the exact synchronous join + epilogue + fused AR+wide path.
    \"\"\"
    del token, overlap_shortcut, quant_data, quant_scale
    from vllm.models.mistral.mistral_large5.nvidia.routed_moe_overlap import (
        _get_overlap,
    )

    overlap = _get_overlap(layer_name)
    async_routed = overlap.take_async_routed_ar()
    if async_routed is not None:
        handle_a, raw_pending = async_routed
        routed_reduced = overlap.finish_async_routed_ar(handle_a, raw_pending)
        if _can_use_pcie_async_wide_dma(
            streams=streams,
            update=shared_output,
            routed_reduced=routed_reduced,
            write_logit=write_logit,
            retention_logit=retention_logit,
            read_logit=read_logit,
            weight=weight,
            quantize=quantize,
            read_logit2=read_logit2,
            weight2=weight2,
            quantize2=quantize2,
        ):
            use_bf12 = os.getenv("FLAN_ML5_PCIE_BULK_AR_DMA_BF12", "1") == "1"
            handle_b = flan_pcie_tp2_all_reduce_wide_dma_submit(
                shared_output, use_bf12=use_bf12
            )
            if handle_b is not None:
                routed_output = overlap.epilogue(routed_reduced, True)
                if routed_output.dtype != torch.bfloat16:
                    routed_output = routed_output.to(torch.bfloat16)
                outputs = _fused_wide_write_read_rms_norm_fake(
                    streams,
                    shared_output,
                    routed_output,
                    write_logit,
                    retention_logit,
                    max_forget,
                    read_logit,
                    weight,
                    eps,
                    store_normed,
                    quantize,
                    read_logit2,
                    weight2,
                    eps2,
                    store_normed2,
                    quantize2,
                )
                new_streams, out1, q1, scales1, out2, q2, scales2 = outputs
                read2 = read_logit2 is not None
                ok = flan_pcie_tp2_all_reduce_wide_dma_finish(
                    handle=handle_b,
                    streams=streams,
                    extra_update=routed_output,
                    write_logit=write_logit,
                    retention_logit=retention_logit,
                    max_forget=max_forget,
                    read_logit1=read_logit,
                    weight1=weight,
                    eps1=eps,
                    store_normed1=store_normed,
                    quantize1=quantize,
                    read_logit2=read_logit2,
                    weight2=weight2,
                    eps2=eps2,
                    store_normed2=read2 and store_normed2,
                    quantize2=read2 and quantize2,
                    new_streams=new_streams,
                    out1=out1 if store_normed else None,
                    q1=q1 if quantize else None,
                    scales1=scales1 if quantize else None,
                    out2=out2 if (read2 and store_normed2) else None,
                    q2=q2 if (read2 and quantize2) else None,
                    scales2=scales2 if (read2 and quantize2) else None,
                )
                if not ok:
                    raise RuntimeError(
                        "flan_pcie_tp2_all_reduce_wide_dma_finish failed after submit"
                    )
                return outputs
        routed_output = overlap.epilogue(routed_reduced, True)
        return _fused_allreduce_wide_write_read_rms_norm(
            streams,
            shared_output,
            routed_output,
            write_logit,
            retention_logit,
            max_forget,
            read_logit,
            weight,
            eps,
            store_normed,
            quantize,
            read_logit2,
            weight2,
            eps2,
            store_normed2,
            quantize2,
        )

    if overlap.pending_final:
        routed_output = overlap.join()
    else:
        routed_raw = overlap.join()
        routed_output = overlap.epilogue(routed_raw, False)
    return _fused_allreduce_wide_write_read_rms_norm(
        streams,
        shared_output,
        routed_output,
        write_logit,
        retention_logit,
        max_forget,
        read_logit,
        weight,
        eps,
        store_normed,
        quantize,
        read_logit2,
        weight2,
        eps2,
        store_normed2,
        quantize2,
    )


direct_register_custom_op(
    op_name="mistral_large5_fused_allreduce_wide_write_read_rms_norm",
    op_func=_fused_allreduce_wide_write_read_rms_norm,
    fake_impl=_fused_wide_write_read_rms_norm_fake,
)
direct_register_custom_op(
    op_name="mistral_large5_fused_ar_wide_moe_overlap",
    op_func=_fused_allreduce_wide_moe_overlap,
    fake_impl=_fused_allreduce_wide_moe_overlap_fake,
)""",
        marker='op_name="mistral_large5_fused_ar_wide_moe_overlap"',
        desc="all_reduce_wide_residual: add _can_use_pcie_async_wide_dma and Pair B fused custom op",
    )

    # =========================================================================
    # Target 5b: models/mistral/mistral_large5/nvidia/wide_residual.py (2 hunks)
    # =========================================================================
    wide_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/wide_residual.py"
    )
    touched.append(wide_py)

    # H17: Add write_and_read_moe_overlap on WideResidualConnection
    apply_hunk(
        wide_py,
        old="""    def write_and_read(
        self,
        hidden_states: torch.Tensor,
        update: torch.Tensor,
        extra_update: torch.Tensor | None,
        reads: tuple[WideRead, ...],
        *,
        reduce_update: bool = False,
    ) -> tuple[torch.Tensor, tuple[WideReadResult, ...]]:
        return wide_reads(
            hidden_states,
            reads,
            (self, update, extra_update),
            reduce_update=reduce_update,
        )""",
        new="""    def write_and_read(
        self,
        hidden_states: torch.Tensor,
        update: torch.Tensor,
        extra_update: torch.Tensor | None,
        reads: tuple[WideRead, ...],
        *,
        reduce_update: bool = False,
    ) -> tuple[torch.Tensor, tuple[WideReadResult, ...]]:
        return wide_reads(
            hidden_states,
            reads,
            (self, update, extra_update),
            reduce_update=reduce_update,
        )

    def write_and_read_moe_overlap(
        self,
        hidden_states: torch.Tensor,
        shared_output: torch.Tensor,
        reads: tuple[WideRead, ...],
        *,
        token: torch.Tensor,
        overlap_shortcut: torch.Tensor,
        quant_data: torch.Tensor | None,
        quant_scale: torch.Tensor | None,
        layer_name: object,
    ) -> tuple[torch.Tensor, tuple[WideReadResult, ...]]:
        return wide_reads_moe_overlap(
            hidden_states,
            reads,
            self,
            shared_output,
            token=token,
            overlap_shortcut=overlap_shortcut,
            quant_data=quant_data,
            quant_scale=quant_scale,
            layer_name=layer_name,
        )""",
        marker="def write_and_read_moe_overlap(",
        desc="wide_residual: add WideResidualConnection.write_and_read_moe_overlap",
    )

    # H18: Add wide_reads_moe_overlap helper invoking mistral_large5_fused_ar_wide_moe_overlap
    apply_hunk(
        wide_py,
        old="""        for s, q, (normed, data, scale) in zip(
            store_normed, quantize, (outputs[:3], outputs[3:]), strict=False
        )
    )
    return (new_streams if connection is not None else streams), results""",
        new="""        for s, q, (normed, data, scale) in zip(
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
        marker="def wide_reads_moe_overlap(",
        desc="wide_residual: add wide_reads_moe_overlap invoking mistral_large5_fused_ar_wide_moe_overlap",
    )

    # =========================================================================
    # Target 5c: models/mistral/mistral_large5/nvidia/model.py (1 hunk)
    # =========================================================================
    model_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/model.py"
    )
    touched.append(model_py)

    # H19: Wire Pair A submit before shared_experts and Pair B overlapped write_and_read after
    apply_hunk(
        model_py,
        old="""            if isinstance(self.mlp, MistralLatentMoE):
                if overlap is not None:
                    shared_output = self.mlp.shared_experts(ffn_input)
                    if scatter is not None:
                        shared_output = maybe_scatter_sublayer(
                            self.mlp.shared_experts, shared_output, scatter
                        )
                        routed_output = torch.ops.vllm.mistral_large5_routed_moe_join(
                            token,
                            overlap_shortcut,
                            None,
                            None,
                            shared_output,
                            layer_name,
                            overlap.latent_size,
                        )
                        routed_output = self.mlp.routed_expert_norm(
                            scatter(routed_output)
                        )
                        routed_output, _ = self.mlp.routed_expert_up_proj(routed_output)
                    elif overlap.runs_side_all_reduce:""",
        new="""            if isinstance(self.mlp, MistralLatentMoE):
                if overlap is not None:
                    if (
                        scatter is None
                        and reduce_update
                        and self.next_wide_reads is not None
                    ):
                        _ffn_dep = (
                            ffn_input.data
                            if isinstance(ffn_input, QuantizedActivation)
                            else ffn_input
                        )
                        torch.ops.vllm.mistral_large5_routed_moe_async_ar_submit(
                            token, residual_streams, _ffn_dep, layer_name
                        )
                    shared_output = self.mlp.shared_experts(ffn_input)
                    if scatter is not None:
                        shared_output = maybe_scatter_sublayer(
                            self.mlp.shared_experts, shared_output, scatter
                        )
                        routed_output = torch.ops.vllm.mistral_large5_routed_moe_join(
                            token,
                            overlap_shortcut,
                            None,
                            None,
                            shared_output,
                            layer_name,
                            overlap.latent_size,
                        )
                        routed_output = self.mlp.routed_expert_norm(
                            scatter(routed_output)
                        )
                        routed_output, _ = self.mlp.routed_expert_up_proj(routed_output)
                    elif reduce_update and self.next_wide_reads is not None:
                        return connection.write_and_read_moe_overlap(
                            residual_streams,
                            shared_output,
                            reads_for(self.next_wide_reads()),
                            token=token,
                            overlap_shortcut=overlap_shortcut,
                            quant_data=quant_data,
                            quant_scale=quant_scale,
                            layer_name=layer_name,
                        )
                    elif overlap.runs_side_all_reduce:""",
        marker="torch.ops.vllm.mistral_large5_routed_moe_async_ar_submit(",
        desc="model: wire Dynamo-safe Wave B11 Pair A & Pair B async prefill CE-DMA in DecoderLayer",
    )

    # =========================================================================
    # Target 8: utils/flashinfer.py (1 hunk — catch ALL mm_mxfp8 calls incl. QuantizedActivation!)
    # =========================================================================
    fi_py = _resolve_vllm_file(vllm_root, "utils/flashinfer.py")
    touched.append(fi_py)
    apply_hunk(
        fi_py,
        old="""    def _mm_mxfp8(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scale: torch.Tensor,
        B_scale: torch.Tensor,
        out_dtype: torch.dtype,
        backend: str = "cutlass",
        use_8x4_sf_layout: bool = False,
    ) -> torch.Tensor:
        from flashinfer import mm_mxfp8 as mm_mxfp8_

        return mm_mxfp8_(
            A,
            B,
            A_scale,
            B_scale,
            out=None,
            out_dtype=out_dtype,
            backend=backend,
            use_8x4_sf_layout=use_8x4_sf_layout,
        )""",
        new="""    _FLAN_MM_MXFP8_AUTOTUNE_LOADED_DEVS: set[int] = set()
    _FLAN_MM_MXFP8_AUTOTUNED_SHAPES: set[tuple[int, int, int, int]] = set()
    _FLAN_MM_MXFP8_BUCKETS: tuple[int, ...] = (128, 256, 512, 1024, 1536, 2048, 3072)

    def _flan_mm_mxfp8_bucket(m: int) -> int:
        for b in _FLAN_MM_MXFP8_BUCKETS:
            if m <= b:
                return b
        return m

    def _mm_mxfp8(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scale: torch.Tensor,
        B_scale: torch.Tensor,
        out_dtype: torch.dtype,
        backend: str = "cutlass",
        use_8x4_sf_layout: bool = False,
    ) -> torch.Tensor:
        from flashinfer import mm_mxfp8 as mm_mxfp8_

        if (
            backend == "cutlass"
            and os.environ.get("FLAN_ML5_MXFP8_AUTOTUNE", "1") == "1"
            and A.is_cuda
            and int(A.shape[0]) > 64
            and not torch.cuda.is_current_stream_capturing()
        ):
            dev = (
                int(A.device.index)
                if A.device.index is not None
                else int(torch.cuda.current_device())
            )
            base = (
                os.environ.get("FLASHINFER_WORKSPACE_BASE", "").strip()
                or "/root/.cache/flashinfer"
            )
            cache_path = os.path.join(base, f"mxfp8_autotune_sm120_r{dev}.json")
            if dev not in _FLAN_MM_MXFP8_AUTOTUNE_LOADED_DEVS:
                _FLAN_MM_MXFP8_AUTOTUNE_LOADED_DEVS.add(dev)
                if os.path.isfile(cache_path):
                    try:
                        import flashinfer.autotuner as _fi_autotuner

                        _fi_autotuner.AutoTuner.get().load_configs(cache_path)
                    except Exception:
                        pass
            key = (
                dev,
                _flan_mm_mxfp8_bucket(int(A.shape[0])),
                int(B.shape[1]),
                int(B.shape[0]),
            )
            if key not in _FLAN_MM_MXFP8_AUTOTUNED_SHAPES:
                _FLAN_MM_MXFP8_AUTOTUNED_SHAPES.add(key)
                try:
                    import flashinfer.autotuner as _fi_autotuner

                    os.makedirs(base, exist_ok=True)
                    with _fi_autotuner.autotune(tune_mode=True, cache=cache_path):
                        return mm_mxfp8_(
                            A,
                            B,
                            A_scale,
                            B_scale,
                            out=None,
                            out_dtype=out_dtype,
                            backend=backend,
                            use_8x4_sf_layout=use_8x4_sf_layout,
                        )
                except Exception as _exc:
                    logger.warning(
                        "FLAN _mm_mxfp8 autotune failed for %s (%s); falling back to untuned CUTLASS.",
                        key,
                        _exc,
                    )

        return mm_mxfp8_(
            A,
            B,
            A_scale,
            B_scale,
            out=None,
            out_dtype=out_dtype,
            backend=backend,
            use_8x4_sf_layout=use_8x4_sf_layout,
        )""",
        marker="_FLAN_MM_MXFP8_AUTOTUNED_SHAPES",
        desc="utils/flashinfer: autotune ALL CUTLASS mm_mxfp8 calls (incl. QuantizedActivation)",
    )

    if len(touched) != EXPECTED_TARGET_COUNT:
        raise RuntimeError(
            f"Internal error: touched {len(touched)} files, expected {EXPECTED_TARGET_COUNT}"
        )
    return touched


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vllm-root",
        type=Path,
        default=Path(sysconfig.get_paths()["purelib"]) / "vllm",
        help="Path to installed vllm package root",
    )
    args = parser.parse_args()
    touched = patch_all(args.vllm_root)
    for path in touched:
        py_compile.compile(str(path), doraise=True)
    print(f"[DONE] Verified {len(touched)} patched files compile cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
