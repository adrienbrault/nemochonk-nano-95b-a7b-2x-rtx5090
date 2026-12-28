#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Wave B10 (`r16-waveb10`) lossless SM120 serving optimizations on top of nemochonk-vllm:r15-waveb9.

Idempotent, Level-2 sleep/wake safe, CUDA-graph safe, env-gated patch script
for Mistral 5 NemoChonk-Nano-95B-A7B on flan (2x RTX 5090, SM120, TP=2, MTP=3,
FITQ 2.0 3.15bpw, NVFP4 KV cache):

1. Target 1 — `models/mistral/mistral_large5/nvidia/flan_ml5_1m.py` (5 hunks):
   - Lower default `FLAN_ML5_FITQ2_V3_MIN_M` ("8" -> "4") and
     `FLAN_ML5_FITQ2_V3_TC_MIN_M` ("8" -> "4") in `FlanFitq2MoEMethod.apply`
     (matching Wave B10 silicon-verified winner: v2 at M=1, v3-TC at M>=4).
   - Replace hardcoded `chunk = 2048` in `FlanFitq2MoEMethod.apply` with
     `chunk = max(64, int(os.environ.get("FLAN_ML5_FITQ2_PREFILL_CHUNK", "3072")))`.
   - Add `use_indexer_4h_fused_topk_prefill()` (`FLAN_ML5_INDEXER_4H_FUSED_TOPK`,
     default `"1"`) and `indexer_4h_fused_topk_min_kv_len()`
     (`FLAN_ML5_INDEXER_4H_FUSED_TOPK_MIN_KV`, default `"49152"`).
   - Include `FLAN_ML5_PCIE_FUSED_AR_WIDE` in `_pcie_bulk_any_feature_enabled()`.
   - Add `use_pcie_fused_ar_wide_residual()`, `warmup_pcie_fused_ar_wide_residual()`
     (reuses raw-`cudaMalloc` `PcieTp2Workspace`, never touches CuMemAllocator),
     and `flan_pcie_tp2_all_reduce_wide_write_read_rms_norm(...)` wrapper with
     rank-invariant alignment normalization and `enable_pdl`.

2. Target 2 — `models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py` (5 hunks):
   - Wire SM120 TP=2 PCIe-IPC fused AllReduce + wide-residual write/read +
     RMSNorm (+ MXFP8 quant) cleanly into `is_fused_allreduce_wide_residual_enabled()`,
     `_get_or_create_workspace()`, `warmup_fused_allreduce_wide_residual()`, and
     `_fused_allreduce_wide_write_read_rms_norm()` with NO `max_tokens=1024` cap
     (handles both `M <= 64` 1-shot CUDA-graphed IPC and `M > 64` CE-DMA BF12
     prefill fused unpack+wide_norm, falling back cleanly to unfused AR+Triton).

3. Target 3 — `models/mistral/mistral_large5/nvidia/sparse_mqa.py` (1 hunk):
   - In `_prefill_workspace_rows(vllm_config)`: when `use_nvfp4_kv()` is True
     and `FLAN_ML5_NVFP4_PREFILL_WS_ROWS` is unset or `"auto"`, default to `1`
     when `use_sparse_mqa_nvfp4_cuda()` is True (else `32768`), freeing 32 MiB/GPU
     VRAM and routing 100% of prefill + mixed tokens through native SM120 NVFP4 CUDA.

4. Target 4 — `v1/attention/backends/mla/indexer.py` (5 hunks):
   - Compute `self.flan_4h_fused_topk_eligible` in
     `DeepseekV32IndexerMetadataBuilder.__init__` and thread it into
     `_split_indexer_prefill_chunks(...)`, packing requests up to
     `workspace_size` without logits-budget query sub-chunking (`max_q = max(1, chunk_m)`).

5. Target 5 — `model_executor/layers/sparse_attn_indexer.py` (2 hunks):
   - Add SM120 4-head streaming fused indexer + exact per-row top-k prefill
     branch (`fp8_mqa_logits_4h_fused_topk_prefill_sm120`) for
     `chunk.max_seqlen_k >= indexer_4h_fused_topk_min_kv_len()`, supporting
     both TP=2 query sharding (`_flan_tp2_all_gather_i32`) and unsharded /
     non-contiguous `topk_indices`, with zero `out_logits` allocation.

6. Target 6 — `third_party/flash_linear_attention/ops/chunk_o.py` (2 hunks):
   - Add silicon-verified `chunk_fwd_kernel_o_last_step` and thread
     `last_step_nh: int = 1, compact_q: bool = False` into `chunk_fwd_o(...)`
     (reading `B, T, Hg, K = k.shape`, keeping `odd_rows_only=True` 100%
     backward compatible).

7. Target 7 — `third_party/flash_linear_attention/ops/chunk.py` (4 hunks):
   - Thread `last_step_nh: int = 1, compact_q: bool = False` through
     `chunk_gated_delta_rule` -> `ChunkGatedDeltaRuleFunction.apply/forward` ->
     `chunk_gated_delta_rule_fwd` -> `chunk_fwd_o`.

8. Target 8 — `models/mistral/mistral_large5/nvidia/gdp.py` (4 hunks):
   - Add `_chunk_gdr_supports_last_step()`, update `_call_gdp_prefill_fused_expand`
     for 12-arg `compact_q=True` (with graceful 11/10-arg `TypeError` fallback),
     and wire `last_step_nh=num_householder, compact_q=...` + in-place
     `core_attn_out=out` in `gated_delta_net_prefill_fused` and
     `gated_delta_net_prefill` (covering NemoChonk `NH=3` and `NH=2`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import py_compile
import sysconfig

EXPECTED_TARGET_COUNT = 8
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
    # Target 1: models/mistral/mistral_large5/nvidia/flan_ml5_1m.py (5 hunks)
    # =========================================================================
    flan_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/flan_ml5_1m.py"
    )
    touched.append(flan_py)

    # H1: Lower FITQ2 v3 / v3-TC min M defaults from 8 -> 4
    apply_hunk(
        flan_py,
        old="""            if (
                os.environ.get("FLAN_ML5_FITQ2_V3", "1") == "1"
                and m_total >= int(os.environ.get("FLAN_ML5_FITQ2_V3_MIN_M", "8"))
            ):
                v3_ext = _get_fitq2_v3_ext()
                if v3_ext is not None:
                    tc_min_m = int(
                        os.environ.get("FLAN_ML5_FITQ2_V3_TC_MIN_M", "8")
                    )""",
        new="""            if (
                os.environ.get("FLAN_ML5_FITQ2_V3", "1") == "1"
                and m_total >= int(os.environ.get("FLAN_ML5_FITQ2_V3_MIN_M", "4"))
            ):
                v3_ext = _get_fitq2_v3_ext()
                if v3_ext is not None:
                    tc_min_m = int(
                        os.environ.get("FLAN_ML5_FITQ2_V3_TC_MIN_M", "4")
                    )""",
        marker='os.environ.get("FLAN_ML5_FITQ2_V3_MIN_M", "4")',
        desc="flan_ml5_1m: lower FLAN_ML5_FITQ2_V3_MIN_M and V3_TC_MIN_M defaults to 4",
    )

    # H2: Env-configurable FITQ2 prefill chunk size (default 3072)
    apply_hunk(
        flan_py,
        old="""        chunk = 2048
        if _USE_FITQ2_PREFILL_TC:""",
        new="""        chunk = max(
            64, int(os.environ.get("FLAN_ML5_FITQ2_PREFILL_CHUNK", "3072"))
        )
        if _USE_FITQ2_PREFILL_TC:""",
        marker='os.environ.get("FLAN_ML5_FITQ2_PREFILL_CHUNK", "3072")',
        desc="flan_ml5_1m: make FlanFitq2MoEMethod prefill chunk configurable (default 3072)",
    )

    # H3: Add use_indexer_4h_fused_topk_prefill() and indexer_4h_fused_topk_min_kv_len()
    apply_hunk(
        flan_py,
        old="""def _get_fp8_mqa_4h_ext():
    global _FP8_MQA_4H_EXT
    if _FP8_MQA_4H_EXT is None:
        try:
            from vllm.models.mistral.mistral_large5.nvidia import (
                _flan_fp8_mqa_4h_C,
            )
            _FP8_MQA_4H_EXT = _flan_fp8_mqa_4h_C
        except ImportError:
            _FP8_MQA_4H_EXT = False
    return None if _FP8_MQA_4H_EXT is False else _FP8_MQA_4H_EXT""",
        new="""def _get_fp8_mqa_4h_ext():
    global _FP8_MQA_4H_EXT
    if _FP8_MQA_4H_EXT is None:
        try:
            from vllm.models.mistral.mistral_large5.nvidia import (
                _flan_fp8_mqa_4h_C,
            )
            _FP8_MQA_4H_EXT = _flan_fp8_mqa_4h_C
        except ImportError:
            _FP8_MQA_4H_EXT = False
    return None if _FP8_MQA_4H_EXT is False else _FP8_MQA_4H_EXT


def use_indexer_4h_fused_topk_prefill() -> bool:
    return os.environ.get("FLAN_ML5_INDEXER_4H_FUSED_TOPK", "1") == "1"


def indexer_4h_fused_topk_min_kv_len() -> int:
    return max(
        1,
        int(os.environ.get("FLAN_ML5_INDEXER_4H_FUSED_TOPK_MIN_KV", "49152")),
    )""",
        marker="def use_indexer_4h_fused_topk_prefill() -> bool:",
        desc="flan_ml5_1m: add use_indexer_4h_fused_topk_prefill and min_kv_len helpers",
    )

    # H4: Register FLAN_ML5_PCIE_FUSED_AR_WIDE in _pcie_bulk_any_feature_enabled()
    apply_hunk(
        flan_py,
        old="""        or os.environ.get("FLAN_ML5_MTP_LOCAL_ARGMAX", "1") == "1"
        or os.environ.get("FLAN_ML5_INDEXER_TP2_SHARD", "1") == "1"
    )""",
        new="""        or os.environ.get("FLAN_ML5_MTP_LOCAL_ARGMAX", "1") == "1"
        or os.environ.get("FLAN_ML5_INDEXER_TP2_SHARD", "1") == "1"
        or (
            os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") == "1"
            and os.environ.get("FLAN_ML5_PCIE_FUSED_AR_WIDE", "1") == "1"
        )
    )""",
        marker='os.environ.get("FLAN_ML5_PCIE_FUSED_AR_WIDE", "1") == "1"',
        desc="flan_ml5_1m: include FLAN_ML5_PCIE_FUSED_AR_WIDE in _pcie_bulk_any_feature_enabled",
    )

    # H5: Add SM120 PCIe-IPC fused AR + wide-residual helpers & wrapper
    apply_hunk(
        flan_py,
        old="""    return ws.all_reduce_bf16(inp_use, out, blocks=0, enable_pdl=enable_pdl)


def flan_pcie_tp2_bulk_all_gather(""",
        new="""    return ws.all_reduce_bf16(inp_use, out, blocks=0, enable_pdl=enable_pdl)


def use_pcie_fused_ar_wide_residual() -> bool:
    \"\"\"Return True when SM120 TP=2 PCIe-IPC fused AR + wide-residual is enabled.\"\"\"
    if os.environ.get("FLAN_ML5_PCIE_BULK_DISABLE", "0") == "1":
        return False
    if os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") != "1":
        return False
    if os.environ.get("FLAN_ML5_PCIE_FUSED_AR_WIDE", "1") != "1":
        return False
    ext = _get_pcie_bulk_ext()
    return ext is not None and hasattr(
        ext, "tp2_all_reduce_wide_write_read_rms_norm"
    )


def warmup_pcie_fused_ar_wide_residual() -> bool:
    \"\"\"Ensure the raw-cudaMalloc TP=2 PCIe IPC workspace is connected for fused AR+wide.

    Strictly reuses the existing raw-cudaMalloc `PcieTp2Workspace` slab (NEVER
    touches CuMemAllocator; 100% Level-2 sleep/wake & CUDA-graph safe).
    \"\"\"
    if not use_pcie_fused_ar_wide_residual():
        return False
    if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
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
    if tp_group.world_size != 2:
        return False
    if get_dcp_world_size_and_rank()[0] != 1:
        return False
    ws = _PCIE_BULK_STATE["ws"]
    if not (_PCIE_BULK_STATE["ready"] and ws is not None and ws.is_connected):
        if _PCIE_BULK_STATE["attempted"]:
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
    return bool(
        _PCIE_BULK_STATE["ready"]
        and ws is not None
        and ws.is_connected
        and hasattr(ws, "all_reduce_wide_write_read_rms_norm")
    )


def flan_pcie_tp2_all_reduce_wide_write_read_rms_norm(
    streams: torch.Tensor,
    update: torch.Tensor,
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
    \"\"\"Invoke SM120 TP=2 PCIe-IPC `ws.all_reduce_wide_write_read_rms_norm(...)`.

    Handles both `M <= 64` (1-shot CUDA-graphed IPC) and `M > 64` (CE-DMA BF12
    fused unpack+wide_norm prefill) with rank-invariant alignment normalization.
    Returns True on execution, False to trigger clean unfused fallback.
    \"\"\"
    if not use_pcie_fused_ar_wide_residual():
        return False
    if not _PCIE_BULK_STATE["ready"]:
        if (
            _PCIE_BULK_STATE["attempted"]
            or torch.cuda.is_current_stream_capturing()
            or not warmup_pcie_fused_ar_wide_residual()
        ):
            return False
    ws = _PCIE_BULK_STATE["ws"]
    if (
        not _PCIE_BULK_STATE["ready"]
        or ws is None
        or not ws.is_connected
        or not hasattr(ws, "all_reduce_wide_write_read_rms_norm")
    ):
        return False
    if int(_PCIE_BULK_STATE["device_idx"]) >= 0 and streams.device.index != int(
        _PCIE_BULK_STATE["device_idx"]
    ):
        return False
    read2 = read_logit2 is not None
    if (
        not streams.is_cuda
        or not update.is_cuda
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
        or update.dtype != torch.bfloat16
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

    # Rank-invariant alignment normalization: never fall back rank-locally on data_ptr.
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

    enable_pdl = os.environ.get("FLAN_ML5_PCIE_BULK_PDL", "1") == "1"
    ws.all_reduce_wide_write_read_rms_norm(
        _align16_in(streams),
        _align16_in(update),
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
        enable_pdl=enable_pdl,
    )
    for dst, src in staged_outs:
        dst.copy_(src)
    return True


def flan_pcie_tp2_bulk_all_gather(""",
        marker="def flan_pcie_tp2_all_reduce_wide_write_read_rms_norm(",
        desc="flan_ml5_1m: add PCIe fused AR+wide-residual helpers and wrapper",
    )

    # =========================================================================
    # Target 2: models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py (5 hunks)
    # =========================================================================
    ar_wide_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py"
    )
    touched.append(ar_wide_py)

    # H6: Import PCIe fused AR+wide helpers
    apply_hunk(
        ar_wide_py,
        old="""from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
    _fused_wide_write_read_rms_norm,
    _fused_wide_write_read_rms_norm_fake,
    _Outputs,
)""",
        new="""from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
    flan_pcie_tp2_all_reduce_wide_write_read_rms_norm,
    use_pcie_fused_ar_wide_residual,
    warmup_pcie_fused_ar_wide_residual,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
    _fused_wide_write_read_rms_norm,
    _fused_wide_write_read_rms_norm_fake,
    _Outputs,
)""",
        marker="flan_pcie_tp2_all_reduce_wide_write_read_rms_norm",
        desc="all_reduce_wide_residual: import SM120 PCIe fused AR+wide helpers",
    )

    # H7: Enable SM120 TP=2 PCIe fused path in is_fused_allreduce_wide_residual_enabled()
    apply_hunk(
        ar_wide_py,
        old="""    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability()[0] < 10:
        return False
    return _cutedsl_deps_available()""",
        new="""    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability()[0] < 10:
        return False
    if (
        tp_size == 2
        and dcp_size == 1
        and hidden_size % 32 == 0
        and use_pcie_fused_ar_wide_residual()
    ):
        return True
    return _cutedsl_deps_available()""",
        marker="and use_pcie_fused_ar_wide_residual()",
        desc="all_reduce_wide_residual: allow SM120 TP=2 PCIe fused path without CuTeDSL/MNNVL",
    )

    # H8: Guard _get_or_create_workspace when CuTe DSL deps are absent
    apply_hunk(
        ar_wide_py,
        old="""    if torch.cuda.is_current_stream_capturing():
        return None

    from vllm.models.mistral.mistral_large5.nvidia import (
        _all_reduce_wide_residual_cutedsl as _cutedsl,
    )""",
        new="""    if torch.cuda.is_current_stream_capturing():
        return None
    if not _cutedsl_deps_available():
        _WORKSPACE_CACHE[key] = None
        return None

    from vllm.models.mistral.mistral_large5.nvidia import (
        _all_reduce_wide_residual_cutedsl as _cutedsl,
    )""",
        marker="if not _cutedsl_deps_available():",
        desc="all_reduce_wide_residual: cache None cleanly in _get_or_create_workspace without CuTeDSL",
    )

    # H9: Warmup SM120 PCIe IPC workspace when MNNVL is unavailable
    apply_hunk(
        ar_wide_py,
        old="""    op = _get_or_create_workspace(hidden_size, num_streams)
    if op is None:
        return False""",
        new="""    op = _get_or_create_workspace(hidden_size, num_streams)
    if op is None:
        if (
            model_parallel_is_initialized()
            and get_tp_group().world_size == 2
            and get_dcp_world_size_and_rank()[0] == 1
            and hidden_size % 32 == 0
            and 1 <= num_streams <= 8
            and use_pcie_fused_ar_wide_residual()
            and warmup_pcie_fused_ar_wide_residual()
        ):
            logger.info(
                "Initialized SM120 PCIe-IPC fused all-reduce + wide-residual "
                "(tp=2, hidden=%d, streams=%d).",
                hidden_size,
                num_streams,
            )
            return True
        return False""",
        marker="and warmup_pcie_fused_ar_wide_residual()",
        desc="all_reduce_wide_residual: warmup SM120 PCIe-IPC workspace when MNNVL unavailable",
    )

    # H10: Dispatch SM120 PCIe-IPC fused AR + wide-residual in _fused_allreduce_wide_write_read_rms_norm
    apply_hunk(
        ar_wide_py,
        old="""        if flags_key not in _CAPTURED_FALLBACK_WARNED:
            _CAPTURED_FALLBACK_WARNED.add(flags_key)
            logger.warning(
                "Unwarmed CuTe DSL wide-residual variant %s seen during CUDA "
                "graph capture; falling back to unfused all-reduce + Triton.",
                variant,
            )

    reduced = (""",
        new="""        if flags_key not in _CAPTURED_FALLBACK_WARNED:
            _CAPTURED_FALLBACK_WARNED.add(flags_key)
            logger.warning(
                "Unwarmed CuTe DSL wide-residual variant %s seen during CUDA "
                "graph capture; falling back to unfused all-reduce + Triton.",
                variant,
            )

    if (
        op is None
        and not envs.VLLM_BATCH_INVARIANT
        and os.getenv("VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL") != "0"
        and model_parallel_is_initialized()
        and get_tp_group().world_size == 2
        and get_dcp_world_size_and_rank()[0] == 1
        and use_pcie_fused_ar_wide_residual()
        and streams.is_cuda
        and update.is_cuda
        and streams.dtype in (torch.float32, torch.bfloat16)
        and update.dtype == torch.bfloat16
        and write_logit.dtype == torch.float32
        and retention_logit.dtype == torch.float32
        and read_logit.dtype == torch.float32
        and weight.dtype == torch.bfloat16
        and (
            read_logit2 is None
            or (
                weight2 is not None
                and read_logit2.dtype == torch.float32
                and weight2.dtype == torch.bfloat16
            )
        )
        and (extra_update is None or extra_update.dtype == torch.bfloat16)
        and streams.is_contiguous()
        and update.is_contiguous()
        and (extra_update is None or extra_update.is_contiguous())
        and width == num_streams * hidden_size
        and 1 <= num_streams <= 8
        and hidden_size % 32 == 0
        and (
            not (quantize or (read_logit2 is not None and quantize2))
            or (hidden_size % 128 == 0)
        )
    ):
        outputs = _fused_wide_write_read_rms_norm_fake(
            streams,
            update,
            extra_update,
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
        if flan_pcie_tp2_all_reduce_wide_write_read_rms_norm(
            streams=streams,
            update=update,
            extra_update=extra_update,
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
        ):
            return outputs

    reduced = (""",
        marker="if flan_pcie_tp2_all_reduce_wide_write_read_rms_norm(",
        desc="all_reduce_wide_residual: dispatch SM120 PCIe-IPC fused AR+wide (all M, no 1024 cap)",
    )

    # =========================================================================
    # Target 3: models/mistral/mistral_large5/nvidia/sparse_mqa.py (1 hunk)
    # =========================================================================
    sparse_mqa_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/sparse_mqa.py"
    )
    touched.append(sparse_mqa_py)

    # H11: Default NVFP4 prefill workspace rows to 1 when native SM120 NVFP4 CUDA is active
    apply_hunk(
        sparse_mqa_py,
        old="""def _prefill_workspace_rows(vllm_config: VllmConfig) -> int:
    \"\"\"Rows of the bf16 prefill workspace, sized as sparse MLA's.\"\"\"
    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import use_nvfp4_kv
    if use_nvfp4_kv():
        ws_rows = int(os.getenv("FLAN_ML5_NVFP4_PREFILL_WS_ROWS", "32768"))
        return max(1, min(ws_rows, vllm_config.model_config.max_model_len))""",
        new="""def _prefill_workspace_rows(vllm_config: VllmConfig) -> int:
    \"\"\"Rows of the bf16 prefill workspace, sized as sparse MLA's.\"\"\"
    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
        use_nvfp4_kv,
        use_sparse_mqa_nvfp4_cuda,
    )
    if use_nvfp4_kv():
        raw_ws = os.getenv("FLAN_ML5_NVFP4_PREFILL_WS_ROWS", "").strip().lower()
        if raw_ws in ("", "auto"):
            ws_rows = 1 if use_sparse_mqa_nvfp4_cuda() else 32768
        else:
            ws_rows = int(raw_ws)
        return max(1, min(ws_rows, vllm_config.model_config.max_model_len))""",
        marker="ws_rows = 1 if use_sparse_mqa_nvfp4_cuda() else 32768",
        desc="sparse_mqa: default NVFP4 prefill workspace_rows=1 when native CUDA NVFP4 active",
    )

    # =========================================================================
    # Target 4: v1/attention/backends/mla/indexer.py (5 hunks)
    # =========================================================================
    mla_idx_py = _resolve_vllm_file(
        vllm_root, "v1/attention/backends/mla/indexer.py"
    )
    touched.append(mla_idx_py)

    # H12: Add lazy helpers for SM120 4-head streaming fused indexer+topk
    apply_hunk(
        mla_idx_py,
        old="""class DeepseekV32IndexerMetadataBuilder(AttentionMetadataBuilder):""",
        new="""def _get_flan_fp8_mqa_4h_ext():
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            _get_fp8_mqa_4h_ext,
        )

        return _get_fp8_mqa_4h_ext()
    except Exception:
        return None


def _use_flan_indexer_4h_fused_topk_prefill() -> bool:
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            use_indexer_4h_fused_topk_prefill,
        )

        return use_indexer_4h_fused_topk_prefill()
    except Exception:
        return False


class DeepseekV32IndexerMetadataBuilder(AttentionMetadataBuilder):""",
        marker="def _use_flan_indexer_4h_fused_topk_prefill() -> bool:",
        desc="mla/indexer: add _get_flan_fp8_mqa_4h_ext and _use_flan_indexer_4h_fused_topk_prefill",
    )

    # H13: Compute self.flan_4h_fused_topk_eligible in DeepseekV32IndexerMetadataBuilder.__init__
    apply_hunk(
        mla_idx_py,
        old="""        self.fused_mqa_topk_eligible = cfg is not None and use_fused_mqa_topk(
            query_shape=(
                getattr(cfg, "index_n_heads", 0),
                getattr(cfg, "index_head_dim", 0),
            ),
            topk=getattr(cfg, "index_topk", 0)
            // (getattr(cfg, "index_kpool", None) or 1),
            fp4_cache=self.indexer_uses_fp4,
            full_context=self.use_pcp or self.dcp_world_size == 1,
        )""",
        new="""        _flan_topk = (
            getattr(cfg, "index_topk", 0)
            // (getattr(cfg, "index_kpool", None) or 1)
            if cfg is not None
            else 0
        )
        self.fused_mqa_topk_eligible = cfg is not None and use_fused_mqa_topk(
            query_shape=(
                getattr(cfg, "index_n_heads", 0),
                getattr(cfg, "index_head_dim", 0),
            ),
            topk=_flan_topk,
            fp4_cache=self.indexer_uses_fp4,
            full_context=self.use_pcp or self.dcp_world_size == 1,
        )
        _flan_4h_ext = (
            _get_flan_fp8_mqa_4h_ext()
            if _use_flan_indexer_4h_fused_topk_prefill()
            else None
        )
        self.flan_4h_fused_topk_eligible = (
            cfg is not None
            and getattr(cfg, "index_n_heads", 0) == 4
            and getattr(cfg, "index_head_dim", 0) == 128
            and 1 <= _flan_topk <= 2048
            and not self.indexer_uses_fp4
            and self.dcp_world_size == 1
            and not self.use_pcp
            and current_platform.is_cuda()
            and _flan_4h_ext is not None
            and hasattr(_flan_4h_ext, "fp8_mqa_logits_4h_fused_topk_prefill_sm120")
        )""",
        marker="self.flan_4h_fused_topk_eligible =",
        desc="mla/indexer: compute self.flan_4h_fused_topk_eligible in builder __init__",
    )

    # H14: Pass flan_4h_fused_topk_eligible in _split_pcp_dcp_prefill_chunks
    apply_hunk(
        mla_idx_py,
        old="""        chunk_specs = self._split_indexer_prefill_chunks(
            torch.from_numpy(seq_lens.astype(np.int32)),
            torch.from_numpy(query_lens.astype(np.int32)),
            self.max_prefill_buffer_size,
            max_logits_bytes,
            fused_mqa_topk_eligible=self.fused_mqa_topk_eligible,
        )""",
        new="""        chunk_specs = self._split_indexer_prefill_chunks(
            torch.from_numpy(seq_lens.astype(np.int32)),
            torch.from_numpy(query_lens.astype(np.int32)),
            self.max_prefill_buffer_size,
            max_logits_bytes,
            fused_mqa_topk_eligible=self.fused_mqa_topk_eligible,
            flan_4h_fused_topk_eligible=self.flan_4h_fused_topk_eligible,
        )""",
        marker="""            fused_mqa_topk_eligible=self.fused_mqa_topk_eligible,
            flan_4h_fused_topk_eligible=self.flan_4h_fused_topk_eligible,
        )
        return [""",
        desc="mla/indexer: thread flan_4h_fused_topk_eligible in _split_pcp_dcp_prefill_chunks",
    )

    # H15: Pack up to workspace_size without logits-budget split when flan_4h_fused_topk_eligible
    apply_hunk(
        mla_idx_py,
        old="""    @staticmethod
    def _split_indexer_prefill_chunks(
        compressed_seq_lens_cpu: torch.Tensor,
        prefill_query_lens_cpu: torch.Tensor,
        workspace_size: int,
        max_logits_bytes: int,
        request_offset: int = 0,
        fused_mqa_topk_eligible: bool = False,
    ) -> list[tuple[slice, slice]]:
        \"\"\"Split this step's prefill requests into chunks, respecting:
        - N constraint: total_seq_lens <= workspace_size (existing O(N)
          workspace)
        - Logits constraint: M * N * 4 <= max_logits_bytes

        When a single request-level chunk still exceeds the logits budget,
        sub-chunks on the query dimension (M) to bound peak memory.

        With `fused_mqa_topk_eligible` (chunks for the fused MQA+top-k kernel,
        which needs no logits buffer) chunks whose gathered keys fit
        FUSED_MQA_TOPK_MAX_KEYS are bounded by FUSED_MQA_TOPK_MAX_ROWS rows
        instead of the logits budget. Requests are never packed past that key
        limit, so only a single request longer than it takes the logits-budget
        path. Chunks the dispatch keeps dense are row-split by the indexer.

        Returns list of (req_slice, query_slice) tuples.
        \"\"\"
        chunks: list[tuple[slice, slice]] = []
        n = len(compressed_seq_lens_cpu)
        max_logits_elems = max_logits_bytes // 4
        end = 0

        while end < n:
            start, chunk_m, chunk_n = end, 0, 0

            while end < n:
                q, s = (
                    prefill_query_lens_cpu[end].item(),
                    compressed_seq_lens_cpu[end].item(),
                )
                new_m, new_n = chunk_m + q, chunk_n + s
                if fused_mqa_topk_eligible and new_n <= FUSED_MQA_TOPK_MAX_KEYS:
                    fits = new_m <= FUSED_MQA_TOPK_MAX_ROWS
                else:
                    # fused_mqa_topk planning never packs past the key limit.
                    fits = (
                        not fused_mqa_topk_eligible
                        and new_m * new_n <= max_logits_elems
                    )
                if new_n <= workspace_size and fits:
                    chunk_m, chunk_n = new_m, new_n
                    end += 1
                else:
                    break

            # A single request can exceed the budget, requiring sub-chunking
            # on the query dimension.
            if end == start:
                chunk_m, chunk_n = (
                    prefill_query_lens_cpu[end].item(),
                    compressed_seq_lens_cpu[end].item(),
                )
                end += 1

            req_slice = slice(start + request_offset, end + request_offset)
            max_q = (
                dense_logits_rows(chunk_n, max_logits_bytes)
                if chunk_n > 0
                else max(1, chunk_m)
            )
            if fused_mqa_topk_eligible and chunk_n <= FUSED_MQA_TOPK_MAX_KEYS:
                max_q = FUSED_MQA_TOPK_MAX_ROWS
            for q_off in range(0, chunk_m, max_q):
                sub_m = min(max_q, chunk_m - q_off)
                chunks.append((req_slice, slice(q_off, q_off + sub_m)))

        return chunks""",
        new="""    @staticmethod
    def _split_indexer_prefill_chunks(
        compressed_seq_lens_cpu: torch.Tensor,
        prefill_query_lens_cpu: torch.Tensor,
        workspace_size: int,
        max_logits_bytes: int,
        request_offset: int = 0,
        fused_mqa_topk_eligible: bool = False,
        flan_4h_fused_topk_eligible: bool = False,
    ) -> list[tuple[slice, slice]]:
        \"\"\"Split this step's prefill requests into chunks, respecting:
        - N constraint: total_seq_lens <= workspace_size (existing O(N)
          workspace)
        - Logits constraint: M * N * 4 <= max_logits_bytes

        When a single request-level chunk still exceeds the logits budget,
        sub-chunks on the query dimension (M) to bound peak memory.

        With `flan_4h_fused_topk_eligible` (SM120 4-head streaming fused
        MQA+top-k kernel, which needs no logits buffer up to workspace_size),
        requests pack up to `workspace_size` without logits-budget splitting
        (`max_q = max(1, chunk_m)`). Shorter chunks that dispatch dense are
        already row-split by `sparse_attn_indexer.py` under `dense_rows`.

        With `fused_mqa_topk_eligible` (chunks for the fused MQA+top-k kernel,
        which needs no logits buffer) chunks whose gathered keys fit
        FUSED_MQA_TOPK_MAX_KEYS are bounded by FUSED_MQA_TOPK_MAX_ROWS rows
        instead of the logits budget. Requests are never packed past that key
        limit, so only a single request longer than it takes the logits-budget
        path. Chunks the dispatch keeps dense are row-split by the indexer.

        Returns list of (req_slice, query_slice) tuples.
        \"\"\"
        chunks: list[tuple[slice, slice]] = []
        n = len(compressed_seq_lens_cpu)
        max_logits_elems = max_logits_bytes // 4
        end = 0

        while end < n:
            start, chunk_m, chunk_n = end, 0, 0

            while end < n:
                q, s = (
                    prefill_query_lens_cpu[end].item(),
                    compressed_seq_lens_cpu[end].item(),
                )
                new_m, new_n = chunk_m + q, chunk_n + s
                if flan_4h_fused_topk_eligible:
                    fits = True
                elif fused_mqa_topk_eligible and new_n <= FUSED_MQA_TOPK_MAX_KEYS:
                    fits = new_m <= FUSED_MQA_TOPK_MAX_ROWS
                else:
                    # fused_mqa_topk planning never packs past the key limit.
                    fits = (
                        not fused_mqa_topk_eligible
                        and new_m * new_n <= max_logits_elems
                    )
                if new_n <= workspace_size and fits:
                    chunk_m, chunk_n = new_m, new_n
                    end += 1
                else:
                    break

            # A single request can exceed the budget, requiring sub-chunking
            # on the query dimension.
            if end == start:
                chunk_m, chunk_n = (
                    prefill_query_lens_cpu[end].item(),
                    compressed_seq_lens_cpu[end].item(),
                )
                end += 1

            req_slice = slice(start + request_offset, end + request_offset)
            if flan_4h_fused_topk_eligible:
                max_q = max(1, chunk_m)
            else:
                max_q = (
                    dense_logits_rows(chunk_n, max_logits_bytes)
                    if chunk_n > 0
                    else max(1, chunk_m)
                )
                if fused_mqa_topk_eligible and chunk_n <= FUSED_MQA_TOPK_MAX_KEYS:
                    max_q = FUSED_MQA_TOPK_MAX_ROWS
            for q_off in range(0, chunk_m, max_q):
                sub_m = min(max_q, chunk_m - q_off)
                chunks.append((req_slice, slice(q_off, q_off + sub_m)))

        return chunks""",
        marker="flan_4h_fused_topk_eligible: bool = False,",
        desc="mla/indexer: support flan_4h_fused_topk_eligible in _split_indexer_prefill_chunks",
    )

    # H16: Pass flan_4h_fused_topk_eligible in build()
    apply_hunk(
        mla_idx_py,
        old="""                chunk_specs = self._split_indexer_prefill_chunks(
                    self._prefill_split_seq_lens(compressed_seq_lens_cpu[num_decodes:]),
                    prefill_query_lens_cpu,
                    self.max_prefill_buffer_size,
                    max_logits_bytes,
                    request_offset=num_decodes,
                    fused_mqa_topk_eligible=self.fused_mqa_topk_eligible,
                )""",
        new="""                chunk_specs = self._split_indexer_prefill_chunks(
                    self._prefill_split_seq_lens(compressed_seq_lens_cpu[num_decodes:]),
                    prefill_query_lens_cpu,
                    self.max_prefill_buffer_size,
                    max_logits_bytes,
                    request_offset=num_decodes,
                    fused_mqa_topk_eligible=self.fused_mqa_topk_eligible,
                    flan_4h_fused_topk_eligible=self.flan_4h_fused_topk_eligible,
                )""",
        marker="""                    request_offset=num_decodes,
                    fused_mqa_topk_eligible=self.fused_mqa_topk_eligible,
                    flan_4h_fused_topk_eligible=self.flan_4h_fused_topk_eligible,
                )""",
        desc="mla/indexer: thread flan_4h_fused_topk_eligible in build()",
    )

    # =========================================================================
    # Target 5: model_executor/layers/sparse_attn_indexer.py (2 hunks)
    # =========================================================================
    sparse_idx_py = _resolve_vllm_file(
        vllm_root, "model_executor/layers/sparse_attn_indexer.py"
    )
    touched.append(sparse_idx_py)

    # H17: Add lazy helpers for SM120 4H fused topk prefill gate & min_kv_len
    apply_hunk(
        sparse_idx_py,
        old="""def _get_flan_fp8_mqa_4h_ext():
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            _get_fp8_mqa_4h_ext,
        )
        return _get_fp8_mqa_4h_ext()
    except Exception:
        return None""",
        new="""def _get_flan_fp8_mqa_4h_ext():
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            _get_fp8_mqa_4h_ext,
        )
        return _get_fp8_mqa_4h_ext()
    except Exception:
        return None


def _use_flan_indexer_4h_fused_topk_prefill() -> bool:
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            use_indexer_4h_fused_topk_prefill,
        )
        return use_indexer_4h_fused_topk_prefill()
    except Exception:
        return False


def _flan_indexer_4h_fused_topk_min_kv_len() -> int:
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            indexer_4h_fused_topk_min_kv_len,
        )
        return indexer_4h_fused_topk_min_kv_len()
    except Exception:
        return 49152""",
        marker="def _flan_indexer_4h_fused_topk_min_kv_len() -> int:",
        desc="sparse_attn_indexer: add 4H fused topk prefill toggle and min_kv_len helpers",
    )

    # H18: Wire SM120 4H streaming fused indexer+topk prefill path (with TP=2 sharding)
    apply_hunk(
        sparse_idx_py,
        old="""                fused_mqa_topk_prefill(
                    _q_fused,
                    k_quant,
                    fused_mqa_topk_key_scales(k_scale),
                    _w_fused,
                    cu_seqlen_ks,
                    cu_seqlen_ke,
                    topk_indices,
                )
                logits = q_slice.new_empty((q_slice.shape[0], 0), dtype=torch.float32)
            else:""",
        new="""                fused_mqa_topk_prefill(
                    _q_fused,
                    k_quant,
                    fused_mqa_topk_key_scales(k_scale),
                    _w_fused,
                    cu_seqlen_ks,
                    cu_seqlen_ke,
                    topk_indices,
                )
                logits = q_slice.new_empty((q_slice.shape[0], 0), dtype=torch.float32)
            elif (
                _use_flan_indexer_4h_fused_topk_prefill()
                and current_platform.is_cuda()
                and not use_fp4_cache
                and not mqa_logits_use_mx_scales()
                and logits_dtype == torch.float32
                and q_slice.dtype == torch.float8_e4m3fn
                and k_quant.dtype == torch.float8_e4m3fn
                and q_slice.ndim == 3
                and q_slice.shape[1] == 4
                and q_slice.shape[2] == 128
                and 1 <= topk_tokens <= 2048
                and indices is None
                and deinterleave_idx is None
                and prefill_dcp_world_size == 1
                and not use_pcp
                and candidate_blocks is None
                and not torch.cuda.is_current_stream_capturing()
                and chunk.max_seqlen_k >= _flan_indexer_4h_fused_topk_min_kv_len()
                and (_flan_4h_ext := _get_flan_fp8_mqa_4h_ext()) is not None
                and hasattr(
                    _flan_4h_ext, "fp8_mqa_logits_4h_fused_topk_prefill_sm120"
                )
            ):
                k_scale_c = k_scale.contiguous()
                if k_scale_c.numel() > 0 and (k_scale_c.data_ptr() & 3) != 0:
                    k_scale_c = k_scale_c.clone()
                k_scale_f32 = k_scale_c.view(torch.float32).squeeze(-1)
                k_quant_c = k_quant.contiguous()
                if k_quant_c.numel() > 0 and (k_quant_c.data_ptr() & 15) != 0:
                    k_quant_c = k_quant_c.clone()
                w_slice = prefill_weights[row_start:row_end]
                _tp2_fused_shard = None
                if (
                    _use_flan_indexer_tp2_shard()
                    and not has_decode
                    and (topk_tokens % 4) == 0
                    and topk_indices.is_contiguous()
                ):
                    _tp2_rank_fused = _get_flan_indexer_tp2_shard_rank(
                        q_slice.device
                    )
                    _tp2_fused_shard = _compute_tp2_prefill_shard(
                        q_slice.shape[0],
                        _tp2_rank_fused,
                        _flan_indexer_tp2_shard_prefill_min_tokens(),
                    )
                if _tp2_fused_shard is not None:
                    _r0, _r1, _n0, _n1 = _tp2_fused_shard
                    _local_topk = torch.empty(
                        (_r1 - _r0, topk_tokens),
                        dtype=torch.int32,
                        device=q_slice.device,
                    )
                    _q_local_c = q_slice[_r0:_r1].contiguous()
                    if _q_local_c.numel() > 0 and (_q_local_c.data_ptr() & 3) != 0:
                        _q_local_c = _q_local_c.clone()
                    _flan_4h_ext.fp8_mqa_logits_4h_fused_topk_prefill_sm120(
                        _q_local_c,
                        k_quant_c,
                        k_scale_f32,
                        w_slice[_r0:_r1].to(torch.float32).contiguous(),
                        cu_seqlen_ks[_r0:_r1].contiguous(),
                        cu_seqlen_ke[_r0:_r1].contiguous(),
                        _local_topk,
                        topk_tokens,
                    )
                    _ag_fused = _flan_tp2_all_gather_i32(
                        _local_topk,
                        topk_indices,
                        _n0,
                        _n1,
                    )
                    if _ag_fused is None:
                        raise RuntimeError(
                            "FLAN TP=2 prefill fused indexer all_gather_i32 failed"
                        )
                else:
                    _q_full_c = q_slice.contiguous()
                    if _q_full_c.numel() > 0 and (_q_full_c.data_ptr() & 3) != 0:
                        _q_full_c = _q_full_c.clone()
                    if topk_indices.is_contiguous():
                        _flan_4h_ext.fp8_mqa_logits_4h_fused_topk_prefill_sm120(
                            _q_full_c,
                            k_quant_c,
                            k_scale_f32,
                            w_slice.to(torch.float32).contiguous(),
                            cu_seqlen_ks.contiguous(),
                            cu_seqlen_ke.contiguous(),
                            topk_indices,
                            topk_tokens,
                        )
                    else:
                        _tmp_topk = torch.empty(
                            (q_slice.shape[0], topk_tokens),
                            dtype=torch.int32,
                            device=q_slice.device,
                        )
                        _flan_4h_ext.fp8_mqa_logits_4h_fused_topk_prefill_sm120(
                            _q_full_c,
                            k_quant_c,
                            k_scale_f32,
                            w_slice.to(torch.float32).contiguous(),
                            cu_seqlen_ks.contiguous(),
                            cu_seqlen_ke.contiguous(),
                            _tmp_topk,
                            topk_tokens,
                        )
                        topk_indices.copy_(_tmp_topk)
                logits = q_slice.new_empty((q_slice.shape[0], 0), dtype=torch.float32)
            else:""",
        marker="fp8_mqa_logits_4h_fused_topk_prefill_sm120",
        desc="sparse_attn_indexer: dispatch SM120 4H streaming fused indexer+topk prefill",
    )

    # =========================================================================
    # Target 6: third_party/flash_linear_attention/ops/chunk_o.py (2 hunks)
    # =========================================================================
    chunk_o_py = _resolve_vllm_file(
        vllm_root, "third_party/flash_linear_attention/ops/chunk_o.py"
    )
    touched.append(chunk_o_py)

    # H19: Add silicon-verified chunk_fwd_kernel_o_last_step
    apply_hunk(
        chunk_o_py,
        old="""    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_q[:, None] & (o_v < V)[None, :])


def chunk_fwd_o(""",
        new="""    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_q[:, None] & (o_v < V)[None, :])


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=[
        triton.Config({"BK": BK, "BV": BV}, num_warps=num_warps, num_stages=num_stages)
        for BK in BKV_LIST
        for BV in BKV_LIST
        for num_warps in NUM_WARPS
        for num_stages in [2, 3, 4]
    ],
    key=["H", "Hg", "K", "V", "BT", "BT_OUT", "NH", "COMPACT_Q"],
)
@triton.jit(do_not_specialize=["T"])
def chunk_fwd_kernel_o_last_step(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BT_OUT: tl.constexpr,
    NH: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    COMPACT_Q: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    \"\"\"Generalized GDP (any NH >= 1) last-Householder-step-only output kernel.

    Only steps `t_q = tok * NH + (NH - 1)` have non-zero queries and produce outputs.
    Within any `BT`-step chunk `[c_start, min(c_start + BT, T))`, the active tokens are
    `o_tok = (c_start // NH) + arange(0, BT_OUT)` masked by
    `m_q = (o_t_q < c_start + BT) & (o_t_q < T)`, handling `BT % NH != 0` (e.g. BT=64,
    NH=3 -> 21 or 22 active rows per chunk in a single BT_OUT=32 tile) with zero
    divisibility assumptions.

    When `COMPACT_Q=True`, `q` has compact shape `[B, T // NH, Hg, K]` and is loaded
    contiguously at `bos_tok + o_tok`. Output `o` is always written compactly to
    `[B, T // NH, H, V]` at `bos_tok + o_tok`.
    \"\"\"
    i_v, i_t, i_bh = (
        tl.program_id(0),
        tl.program_id(1).to(tl.int64),
        tl.program_id(2).to(tl.int64),
    )
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64),
        )
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        bos_tok = bos // NH
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T
        bos_tok = bos // NH

    i_hg = i_h // (H // Hg)
    if COMPACT_Q:
        q += (bos_tok * Hg + i_hg) * K
    else:
        q += (bos * Hg + i_hg) * K
    k += (bos * Hg + i_hg) * K
    v += (bos * H + i_h) * V
    o += (bos_tok * H + i_h) * V
    h += (i_tg * H + i_h).to(tl.int64) * V * K

    b_o = tl.zeros([BT_OUT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT_OUT, BT], dtype=tl.float32)

    c_start = i_t * BT
    o_t_k = c_start + tl.arange(0, BT)
    first_tok = c_start // NH
    o_tok = first_tok + tl.arange(0, BT_OUT)
    o_t_q = o_tok * NH + (NH - 1)
    m_k = o_t_k < T
    m_q = (o_t_q < c_start + BT) & (o_t_q < T)
    o_v = i_v * BV + tl.arange(0, BV)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k_dim = o_k < K
        if COMPACT_Q:
            p_q = q + o_tok[:, None] * (Hg * K) + o_k[None, :]
        else:
            p_q = q + o_t_q[:, None] * (Hg * K) + o_k[None, :]
        p_k = k + o_k[:, None] + o_t_k[None, :] * (Hg * K)
        p_h = h + o_v[:, None] * K + o_k[None, :]
        # [BT_OUT, BK]
        b_q = tl.load(p_q, mask=m_q[:, None] & m_k_dim[None, :], other=0.0)
        # [BK, BT]
        b_k = tl.load(p_k, mask=m_k_dim[:, None] & m_k[None, :], other=0.0)
        # [BV, BK]
        b_h = tl.load(p_h, mask=(o_v[:, None] < V) & m_k_dim[None, :], other=0.0)

        # [BT_OUT, BK] @ [BK, BV] -> [BT_OUT, BV]
        b_o += tl.dot(b_q, tl.trans(b_h))
        # [BT_OUT, BK] @ [BK, BT] -> [BT_OUT, BT]
        b_A += tl.dot(b_q, b_k)

    m_A = (o_t_q[:, None] >= o_t_k[None, :]) & (m_q[:, None] & m_k[None, :])
    if USE_G:
        g += bos * H + i_h
        b_g_q = tl.load(g + o_t_q * H, mask=m_q, other=0.0)
        b_g_k = tl.load(g + o_t_k * H, mask=m_k, other=0.0)
        b_o = b_o * exp(b_g_q)[:, None]
        b_A = b_A * exp(tl.where(m_A, b_g_q[:, None] - b_g_k[None, :], 0.0))

    b_A = tl.where(m_A, b_A, 0.0)

    p_v = v + o_t_k[:, None] * (H * V) + o_v[None, :]
    p_o = o + o_tok[:, None] * (H * V) + o_v[None, :]
    b_v = tl.load(p_v, mask=m_k[:, None] & (o_v < V)[None, :], other=0.0)

    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_q[:, None] & (o_v < V)[None, :])


def chunk_fwd_o(""",
        marker="def chunk_fwd_kernel_o_last_step(",
        desc="chunk_o: add generalized chunk_fwd_kernel_o_last_step Triton kernel",
    )

    # H20: Update chunk_fwd_o to read B,T,Hg,K from k.shape and support last_step_nh + compact_q
    apply_hunk(
        chunk_o_py,
        old="""def chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,  # cumsum of log decay
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_size: int = FLA_CHUNK_SIZE,
    core_attn_out: torch.Tensor | None = None,
    odd_rows_only: bool = False,
) -> torch.Tensor:
    B, T, Hg, K, V = *q.shape, v.shape[-1]
    H = v.shape[-2]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), NT, B * H)

    if odd_rows_only:
        assert (BT % 2) == 0 and BT >= 32, (
            f"odd_rows_only requires even chunk_size >= 32, got {BT}"
        )
        assert (T % 2) == 0, f"odd_rows_only requires even T, got {T}"
        out_shape = (B, T // 2, H, V)
        out_numel = B * (T // 2) * H * V
        if core_attn_out is not None:
            assert core_attn_out.numel() >= out_numel, (
                f"core_attn_out too small: {core_attn_out.numel()} < {out_numel}"
            )
            assert core_attn_out.is_contiguous(), (
                "core_attn_out must be contiguous for odd_rows_only"
            )
            o = core_attn_out.reshape(-1)[:out_numel].view(*out_shape)
        else:
            o = torch.empty(out_shape, dtype=v.dtype, device=v.device)
        chunk_fwd_kernel_o_odd[grid](
            q,
            k,
            v,
            h,
            g,
            o,
            cu_seqlens,
            chunk_indices,
            scale,
            T=T,
            H=H,
            Hg=Hg,
            K=K,
            V=V,
            BT=BT,
            BT_ODD=BT // 2,
        )
        return o""",
        new="""def chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,  # cumsum of log decay
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_size: int = FLA_CHUNK_SIZE,
    core_attn_out: torch.Tensor | None = None,
    odd_rows_only: bool = False,
    last_step_nh: int = 1,
    compact_q: bool = False,
) -> torch.Tensor:
    B, T, Hg, K = k.shape
    H, V = v.shape[-2], v.shape[-1]
    BT = chunk_size
    nh = int(last_step_nh)
    assert nh >= 1, f"last_step_nh must be >= 1, got {nh}"
    if odd_rows_only and nh == 1:
        nh = 2
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), NT, B * H)

    if nh > 1:
        assert BT >= nh, f"last_step_nh requires chunk_size >= nh, got BT={BT}, nh={nh}"
        assert (T % nh) == 0, f"Expanded T={T} must be a multiple of last_step_nh={nh}"
        T_tok = T // nh
        expected_q_t = T_tok if compact_q else T
        assert q.shape == (B, expected_q_t, Hg, K), (
            f"Expected q shape {(B, expected_q_t, Hg, K)} for "
            f"last_step_nh={nh}, compact_q={compact_q}, got {tuple(q.shape)}"
        )
        BT_OUT = max(16, triton.next_power_of_2(triton.cdiv(BT, nh)))
        out_shape = (B, T_tok, H, V)
        out_numel = B * T_tok * H * V
        if core_attn_out is not None:
            assert core_attn_out.numel() >= out_numel, (
                f"core_attn_out too small: {core_attn_out.numel()} < {out_numel}"
            )
            assert core_attn_out.is_contiguous(), (
                "core_attn_out must be contiguous for chunk_fwd_o last_step_nh"
            )
            o = core_attn_out.reshape(-1)[:out_numel].view(*out_shape)
        else:
            o = torch.empty(out_shape, dtype=v.dtype, device=v.device)
        chunk_fwd_kernel_o_last_step[grid](
            q,
            k,
            v,
            h,
            g,
            o,
            cu_seqlens,
            chunk_indices,
            scale,
            T=T,
            H=H,
            Hg=Hg,
            K=K,
            V=V,
            BT=BT,
            BT_OUT=BT_OUT,
            NH=nh,
            COMPACT_Q=compact_q,
        )
        return o

    assert q.shape == (B, T, Hg, K), (
        f"Expected q shape {(B, T, Hg, K)} for last_step_nh=1, got {tuple(q.shape)}"
    )""",
        marker="last_step_nh: int = 1,",
        desc="chunk_o: thread last_step_nh and compact_q (read shape from k.shape)",
    )

    # =========================================================================
    # Target 7: third_party/flash_linear_attention/ops/chunk.py (4 hunks)
    # =========================================================================
    chunk_py = _resolve_vllm_file(
        vllm_root, "third_party/flash_linear_attention/ops/chunk.py"
    )
    touched.append(chunk_py)

    # H21: chunk_gated_delta_rule_fwd -> chunk_fwd_o
    apply_hunk(
        chunk_py,
        old="""    checkpoint_offsets: torch.Tensor | None = None,
    odd_rows_only: bool = False,
):
    g = chunk_local_cumsum(""",
        new="""    checkpoint_offsets: torch.Tensor | None = None,
    odd_rows_only: bool = False,
    last_step_nh: int = 1,
    compact_q: bool = False,
):
    g = chunk_local_cumsum(""",
        marker="""    odd_rows_only: bool = False,
    last_step_nh: int = 1,
    compact_q: bool = False,
):
    g = chunk_local_cumsum(""",
        desc="chunk: add last_step_nh and compact_q to chunk_gated_delta_rule_fwd",
    )

    # H22: forward last_step_nh + compact_q to chunk_fwd_o and ChunkGatedDeltaRuleFunction.forward
    apply_hunk(
        chunk_py,
        old="""        core_attn_out=core_attn_out,
        odd_rows_only=odd_rows_only,
    )
    if SUPPRESS_LEVEL < 3:
        return g, o, A, final_state, None, None, None
    elif SUPPRESS_LEVEL >= 3:
        return g, o, A, final_state, w, h, v_new


class ChunkGatedDeltaRuleFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.Tensor | None = None,
        chunk_indices: torch.Tensor | None = None,
        chunk_offsets: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = False,
        core_attn_out: torch.Tensor | None = None,
        checkpoint_state: torch.Tensor | None = None,
        checkpoint_offsets: torch.Tensor | None = None,
        odd_rows_only: bool = False,
    ):
        if use_qk_l2norm_in_kernel:
            q = l2norm_fwd(q)
            k = l2norm_fwd(k)

        g, o, A, final_state, w, h, v_new = chunk_gated_delta_rule_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            core_attn_out=core_attn_out,
            checkpoint_state=checkpoint_state,
            checkpoint_offsets=checkpoint_offsets,
            odd_rows_only=odd_rows_only,
        )""",
        new="""        core_attn_out=core_attn_out,
        odd_rows_only=odd_rows_only,
        last_step_nh=last_step_nh,
        compact_q=compact_q,
    )
    if SUPPRESS_LEVEL < 3:
        return g, o, A, final_state, None, None, None
    elif SUPPRESS_LEVEL >= 3:
        return g, o, A, final_state, w, h, v_new


class ChunkGatedDeltaRuleFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.Tensor | None = None,
        chunk_indices: torch.Tensor | None = None,
        chunk_offsets: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = False,
        core_attn_out: torch.Tensor | None = None,
        checkpoint_state: torch.Tensor | None = None,
        checkpoint_offsets: torch.Tensor | None = None,
        odd_rows_only: bool = False,
        last_step_nh: int = 1,
        compact_q: bool = False,
    ):
        if use_qk_l2norm_in_kernel:
            q = l2norm_fwd(q)
            k = l2norm_fwd(k)

        g, o, A, final_state, w, h, v_new = chunk_gated_delta_rule_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            core_attn_out=core_attn_out,
            checkpoint_state=checkpoint_state,
            checkpoint_offsets=checkpoint_offsets,
            odd_rows_only=odd_rows_only,
            last_step_nh=last_step_nh,
            compact_q=compact_q,
        )""",
        marker="""        core_attn_out=core_attn_out,
        odd_rows_only=odd_rows_only,
        last_step_nh=last_step_nh,
        compact_q=compact_q,
    )""",
        desc="chunk: forward last_step_nh and compact_q through ChunkGatedDeltaRuleFunction.forward",
    )

    # H23: thread last_step_nh + compact_q in chunk_gated_delta_rule -> .apply
    apply_hunk(
        chunk_py,
        old="""    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    odd_rows_only: bool = False,
):
    r\"\"\"
    Args:""",
        new="""    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    odd_rows_only: bool = False,
    last_step_nh: int = 1,
    compact_q: bool = False,
):
    r\"\"\"
    Args:""",
        marker="""    odd_rows_only: bool = False,
    last_step_nh: int = 1,
    compact_q: bool = False,
):
    r\"\"\"""",
        desc="chunk: add last_step_nh and compact_q to chunk_gated_delta_rule signature",
    )

    # H24: pass last_step_nh and compact_q into ChunkGatedDeltaRuleFunction.apply
    apply_hunk(
        chunk_py,
        old="""        checkpoint_state,
        checkpoint_offsets,
        odd_rows_only,
    )
    return o, final_state""",
        new="""        checkpoint_state,
        checkpoint_offsets,
        odd_rows_only,
        last_step_nh,
        compact_q,
    )
    return o, final_state""",
        marker="""        odd_rows_only,
        last_step_nh,
        compact_q,
    )
    return o, final_state""",
        desc="chunk: pass last_step_nh and compact_q into ChunkGatedDeltaRuleFunction.apply",
    )

    # =========================================================================
    # Target 8: models/mistral/mistral_large5/nvidia/gdp.py (4 hunks)
    # =========================================================================
    gdp_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/gdp.py"
    )
    touched.append(gdp_py)

    # H25: Add _CHUNK_GDR_SUPPORTS_LAST_STEP and _chunk_gdr_supports_last_step()
    apply_hunk(
        gdp_py,
        old="""_CHUNK_GDR_SUPPORTS_ODD_ROWS: bool | None = None""",
        new="""_CHUNK_GDR_SUPPORTS_ODD_ROWS: bool | None = None
_CHUNK_GDR_SUPPORTS_LAST_STEP: bool | None = None""",
        marker="_CHUNK_GDR_SUPPORTS_LAST_STEP: bool | None = None",
        desc="gdp: add _CHUNK_GDR_SUPPORTS_LAST_STEP global",
    )

    # H26: Add _chunk_gdr_supports_last_step() and update _call_gdp_prefill_fused_expand()
    apply_hunk(
        gdp_py,
        old="""def _chunk_gdr_supports_odd_rows() -> bool:
    global _CHUNK_GDR_SUPPORTS_ODD_ROWS
    if _CHUNK_GDR_SUPPORTS_ODD_ROWS is None:
        try:
            _CHUNK_GDR_SUPPORTS_ODD_ROWS = (
                "odd_rows_only"
                in inspect.signature(chunk_gated_delta_rule).parameters
            )
        except Exception:
            _CHUNK_GDR_SUPPORTS_ODD_ROWS = False
    return _CHUNK_GDR_SUPPORTS_ODD_ROWS


def _call_gdp_prefill_fused_expand(
    ext,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    *,
    l2norm_eps: float = 1e-6,
    do_l2norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    \"\"\"Invoke `_flan_gdp_prefill_C.gdp_prefill_fused_expand_l2norm_sm120` using
    the coordinated 11-arg `(..., lower_bound, has_lower_bound, l2norm_eps,
    do_l2norm)` signature with automatic 10-arg `Optional[float]` fallback.\"\"\"
    has_lb = lower_bound is not None
    lb_val = float(lower_bound) if has_lb else 0.0
    try:
        res = ext.gdp_prefill_fused_expand_l2norm_sm120(
            q,
            k,
            v,
            decay,
            beta_logits,
            a_log,
            dt_bias,
            lb_val,
            has_lb,
            float(l2norm_eps),
            bool(do_l2norm),
        )
    except TypeError:
        res = ext.gdp_prefill_fused_expand_l2norm_sm120(
            q,
            k,
            v,
            decay,
            beta_logits,
            a_log,
            dt_bias,
            float(lower_bound) if has_lb else None,
            float(l2norm_eps),
            bool(do_l2norm),
        )
    q_exp, k_exp, v_exp, g_exp, beta_exp = res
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
    return q_exp, k_exp, v_exp, g_exp, beta_exp""",
        new="""def _chunk_gdr_supports_odd_rows() -> bool:
    global _CHUNK_GDR_SUPPORTS_ODD_ROWS
    if _CHUNK_GDR_SUPPORTS_ODD_ROWS is None:
        try:
            _CHUNK_GDR_SUPPORTS_ODD_ROWS = (
                "odd_rows_only"
                in inspect.signature(chunk_gated_delta_rule).parameters
            )
        except Exception:
            _CHUNK_GDR_SUPPORTS_ODD_ROWS = False
    return _CHUNK_GDR_SUPPORTS_ODD_ROWS


def _chunk_gdr_supports_last_step() -> bool:
    global _CHUNK_GDR_SUPPORTS_LAST_STEP
    if _CHUNK_GDR_SUPPORTS_LAST_STEP is None:
        try:
            params = inspect.signature(chunk_gated_delta_rule).parameters
            _CHUNK_GDR_SUPPORTS_LAST_STEP = (
                "last_step_nh" in params and "compact_q" in params
            )
        except Exception:
            _CHUNK_GDR_SUPPORTS_LAST_STEP = False
    return _CHUNK_GDR_SUPPORTS_LAST_STEP


def _call_gdp_prefill_fused_expand(
    ext,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    *,
    l2norm_eps: float = 1e-6,
    do_l2norm: bool = True,
    compact_q: bool = False,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool
]:
    \"\"\"Invoke `_flan_gdp_prefill_C.gdp_prefill_fused_expand_l2norm_sm120` using
    the 12-arg `(..., compact_q)` signature when requested, with graceful
    11-arg / 10-arg `TypeError` fallback returning `used_compact_q=False`.\"\"\"
    has_lb = lower_bound is not None
    lb_val = float(lower_bound) if has_lb else 0.0
    used_compact_q = False
    res = None
    if compact_q:
        try:
            res = ext.gdp_prefill_fused_expand_l2norm_sm120(
                q,
                k,
                v,
                decay,
                beta_logits,
                a_log,
                dt_bias,
                lb_val,
                has_lb,
                float(l2norm_eps),
                bool(do_l2norm),
                True,
            )
            used_compact_q = True
        except TypeError:
            res = None
    if res is None:
        try:
            res = ext.gdp_prefill_fused_expand_l2norm_sm120(
                q,
                k,
                v,
                decay,
                beta_logits,
                a_log,
                dt_bias,
                lb_val,
                has_lb,
                float(l2norm_eps),
                bool(do_l2norm),
            )
        except TypeError:
            res = ext.gdp_prefill_fused_expand_l2norm_sm120(
                q,
                k,
                v,
                decay,
                beta_logits,
                a_log,
                dt_bias,
                float(lower_bound) if has_lb else None,
                float(l2norm_eps),
                bool(do_l2norm),
            )
    q_exp, k_exp, v_exp, g_exp, beta_exp = res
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
    if used_compact_q and q_exp.shape[1] != q.shape[0]:
        used_compact_q = False
    return q_exp, k_exp, v_exp, g_exp, beta_exp, used_compact_q""",
        marker="def _chunk_gdr_supports_last_step() -> bool:",
        desc="gdp: add _chunk_gdr_supports_last_step and 12-arg compact_q expand helper",
    )

    # H27: Update gated_delta_net_prefill_fused for generalized NH>=2 last_step + compact_q
    apply_hunk(
        gdp_py,
        old="""def gated_delta_net_prefill_fused(
    ext,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    l2norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    \"\"\"SM120 fused expand+gates+L2norm GDP prefill + optional odd-row chunk_o.\"\"\"
    num_tokens = q.shape[0]
    num_householder = k.shape[2]
    q_exp, k_exp, v_exp, g_exp, beta_exp = _call_gdp_prefill_fused_expand(
        ext,
        q,
        k,
        v,
        decay,
        beta_logits,
        a_log,
        dt_bias,
        lower_bound,
        l2norm_eps=l2norm_eps,
        do_l2norm=True,
    )
    use_odd_o = (
        _use_flan_gdp_prefill_odd_o()
        and num_householder == 2
        and (FLA_CHUNK_SIZE % 2 == 0)
        and _chunk_gdr_supports_odd_rows()
    )
    extra_kwargs: dict[str, object] = {}
    if use_odd_o:
        extra_kwargs["odd_rows_only"] = True
        if (
            out is not None
            and out.is_contiguous()
            and out.dtype == q_exp.dtype
            and out.shape == (num_tokens, v.shape[1], v.shape[3])
        ):
            extra_kwargs["core_attn_out"] = out
    output, final_state = chunk_gated_delta_rule(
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
    )
    assert final_state is not None, "GDN kernel did not return its final state"
    if use_odd_o:
        return output[0], final_state
    return output[0].unflatten(0, (-1, num_householder))[:, -1], final_state""",
        new="""def gated_delta_net_prefill_fused(
    ext,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    l2norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    \"\"\"SM120 fused expand+gates+L2norm GDP prefill + last-step/odd-row chunk_o.\"\"\"
    num_tokens = q.shape[0]
    num_householder = k.shape[2]
    use_last_step = (
        _use_flan_gdp_prefill_odd_o()
        and num_householder >= 2
        and FLA_CHUNK_SIZE >= num_householder
        and _chunk_gdr_supports_last_step()
    )
    use_odd_o = (
        not use_last_step
        and _use_flan_gdp_prefill_odd_o()
        and num_householder == 2
        and (FLA_CHUNK_SIZE % 2 == 0)
        and _chunk_gdr_supports_odd_rows()
    )
    q_exp, k_exp, v_exp, g_exp, beta_exp, used_compact_q = (
        _call_gdp_prefill_fused_expand(
            ext,
            q,
            k,
            v,
            decay,
            beta_logits,
            a_log,
            dt_bias,
            lower_bound,
            l2norm_eps=l2norm_eps,
            do_l2norm=True,
            compact_q=use_last_step,
        )
    )
    extra_kwargs: dict[str, object] = {}
    if use_last_step:
        extra_kwargs["last_step_nh"] = num_householder
        extra_kwargs["compact_q"] = used_compact_q
        if (
            out is not None
            and out.is_contiguous()
            and out.dtype == q_exp.dtype
            and out.shape == (num_tokens, v.shape[1], v.shape[3])
        ):
            extra_kwargs["core_attn_out"] = out
    elif use_odd_o:
        extra_kwargs["odd_rows_only"] = True
        if (
            out is not None
            and out.is_contiguous()
            and out.dtype == q_exp.dtype
            and out.shape == (num_tokens, v.shape[1], v.shape[3])
        ):
            extra_kwargs["core_attn_out"] = out
    output, final_state = chunk_gated_delta_rule(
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
    )
    assert final_state is not None, "GDN kernel did not return its final state"
    if use_last_step or use_odd_o:
        return output[0], final_state
    return output[0].unflatten(0, (-1, num_householder))[:, -1], final_state""",
        marker='extra_kwargs["compact_q"] = used_compact_q',
        desc="gdp: wire last_step_nh + compact_q in gated_delta_net_prefill_fused",
    )

    # H28: Update gated_delta_net_prefill for generalized NH>=2 last_step + compact_q
    apply_hunk(
        gdp_py,
        old="""    num_tokens = q.shape[0]
    num_householder = k.shape[2]
    v_heads, v_dim = v.shape[1], v.shape[3]
    q, k, v, g, beta = _expand_householder_updates(q, k, v, g, beta)
    use_odd_o = (
        _use_flan_gdp_prefill_odd_o()
        and num_householder == 2
        and (FLA_CHUNK_SIZE % 2 == 0)
        and _chunk_gdr_supports_odd_rows()
    )
    extra_kwargs: dict[str, object] = {}
    if use_odd_o:
        extra_kwargs["odd_rows_only"] = True
        if (
            out is not None
            and out.is_contiguous()
            and out.dtype == q.dtype
            and out.shape == (num_tokens, v_heads, v_dim)
        ):
            extra_kwargs["core_attn_out"] = out
    output, final_state = chunk_gated_delta_rule(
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
    )
    assert final_state is not None, "GDN kernel did not return its final state"
    if use_odd_o:
        return output[0], final_state
    return output[0].unflatten(0, (-1, num_householder))[:, -1], final_state""",
        new="""    num_tokens = q.shape[0]
    num_householder = k.shape[2]
    v_heads, v_dim = v.shape[1], v.shape[3]
    use_last_step = (
        _use_flan_gdp_prefill_odd_o()
        and num_householder >= 2
        and FLA_CHUNK_SIZE >= num_householder
        and _chunk_gdr_supports_last_step()
    )
    use_odd_o = (
        not use_last_step
        and _use_flan_gdp_prefill_odd_o()
        and num_householder == 2
        and (FLA_CHUNK_SIZE % 2 == 0)
        and _chunk_gdr_supports_odd_rows()
    )
    extra_kwargs: dict[str, object] = {}
    if use_last_step:
        expanded_g = g.new_zeros(num_tokens, num_householder, g.shape[1])
        expanded_g[:, 0] = g
        q = q.unsqueeze(0)
        k = k.transpose(1, 2).flatten(0, 1).unsqueeze(0)
        v = v.transpose(1, 2).flatten(0, 1).unsqueeze(0)
        g = expanded_g.flatten(0, 1).unsqueeze(0)
        beta = beta.transpose(1, 2).flatten(0, 1).unsqueeze(0)
        extra_kwargs["last_step_nh"] = num_householder
        extra_kwargs["compact_q"] = True
        if (
            out is not None
            and out.is_contiguous()
            and out.dtype == q.dtype
            and out.shape == (num_tokens, v_heads, v_dim)
        ):
            extra_kwargs["core_attn_out"] = out
    else:
        q, k, v, g, beta = _expand_householder_updates(q, k, v, g, beta)
        if use_odd_o:
            extra_kwargs["odd_rows_only"] = True
            if (
                out is not None
                and out.is_contiguous()
                and out.dtype == q.dtype
                and out.shape == (num_tokens, v_heads, v_dim)
            ):
                extra_kwargs["core_attn_out"] = out
    output, final_state = chunk_gated_delta_rule(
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
    )
    assert final_state is not None, "GDN kernel did not return its final state"
    if use_last_step or use_odd_o:
        return output[0], final_state
    return output[0].unflatten(0, (-1, num_householder))[:, -1], final_state""",
        marker='extra_kwargs["compact_q"] = True',
        desc="gdp: wire last_step_nh + compact_q in gated_delta_net_prefill",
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
