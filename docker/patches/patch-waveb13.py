#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Wave B13 (`r19-waveb13`) lossless SM120 serving optimizations on top of nemochonk-vllm:r18-waveb12.

Idempotent, Level-2 sleep/wake safe, CUDA-graph safe, Dynamo (`@support_torch_compile`)
safe, strict fail-closed, env-gated patch script for Mistral 5 NemoChonk-Nano-95B-A7B
on flan (2x RTX 5090, SM120, TP=2, MTP=3, FITQ 2.0 3.15bpw, NVFP4 KV cache):

1. Target 1 — `models/mistral/mistral_large5/nvidia/flan_ml5_1m.py` (13 hunks):
   - Feature 1 (B13-1): Add `_get_fp8_mqa_4h_paged_ext()` loader for
     `_flan_fp8_mqa_4h_paged_C`, plus `use_indexer_4h_paged_prefill()` and
     `use_indexer_short_ctx_bypass()`.
   - Feature 2 (B13-2): Add dedicated high-priority CUDA stream helper
     `_get_smqa_ag_stream`, `_PENDING_SMQA_AG` state, `use_smqa_local_ag_overlap`,
     `use_smqa_indexer_before_qkv`, `flan_smqa_submit_deferred_ag`,
     `flan_smqa_pop_pending_ag`, `flan_smqa_drain_pending_ag`, and structural
     safety auto-drain in `destroy_flan_pcie_tp2_bulk` and every
     `PcieTp2Workspace` collective (`bulk_all_reduce_bf16`,
     `all_reduce_wide_write_read_rms_norm`, `ar_rmsnorm`, `ar_add_rmsnorm`,
     `all_reduce_bf16_dma_submit`, `all_reduce_wide_dma_submit`).
   - Feature 3 (B13-3, Q3): Replicated CPU-pinned full-vocab embedding
     (`FLAN_ML5_CPU_EMBED_REPLICATED`, default `"1"`): bounds-checked
     `_uva_embed_gather_kernel(vocab_size)`, chunked TP `all_gather` (8192-row
     chunks, ~96 MiB peak transient GPU scratch), pointer-preserving Level-2
     wake reload, tail padding zeroing, and clean non-replicated fallback.
   - Feature 4 (B13-4, Q2): Thread-local `flan_fitq2_v3_f32_out_scope` & direct
     16B-aligned FP32 output in `FlanFitq2MoEMethod.apply` (`0 < M <= 64`,
     `no_atomic_w2 == 0`, `FLAN_ML5_FITQ2_V3_FP32_OUT=1`).
   - Feature 5 (B13-5, Track 4): Fused MXFP8 epilogue direct peer store
     (`FLAN_ML5_MXFP8_EPILOGUE_PEER_STORE=1`, `FLAN_ML5_MXFP8_EPILOGUE_PEER_MIN_M=24`),
     `flan_pcie_tp2_get_epilogue_peer_store_handles`, single-shot
     `flan_mxfp8_epilogue_peer_store_scope`, `_apply_mxfp8_linear` dispatch to
     `mxfp8_w8a16_tc_peer_store_sm120`, and fail-closed `pre_staged_peer: bool`
     handling in `flan_pcie_tp2_all_reduce_wide_write_read_rms_norm`.

2. Target 2 — `v1/attention/backends/mla/indexer.py` (4 hunks):
   - Feature 1 (B13-1): Add `query_req_idx: torch.Tensor | None = None` to
     `DeepseekV32IndexerPrefillChunkMetadata`, populate it non-blocking for
     multi-req prefill chunks (`num_reqs > 1`), and keep
     `flan_4h_fused_topk_eligible` True when either `_flan_4h_ext` or
     `_flan_4h_paged_ext` is available.

3. Target 3 — `model_executor/layers/sparse_attn_indexer.py` (5 hunks):
   - Feature 1 (B13-1): Omit `values_spec`/`scales_spec` from dummy profiling
     workspace reservation when paged prefill is eligible (`+132 MiB` VRAM),
     add zero-gather direct paged FP8 4H prefill + `L <= topk` short-context
     prefill and decode bypass (`fp8_mqa_short_ctx_topk_sm120`), with full
     Wave B12 fallback.
   - Feature 2 (B13-2): Defensively drain stale `_PENDING_SMQA_AG` on entry and
     submit deferred TP=2 `all_gather_i32_packed` on single-chunk pure prefill
     in both direct-paged and Wave B12 fallback fused paths.

4. Target 4 — `models/mistral/mistral_large5/nvidia/sparse_mqa.py` (3 hunks):
   - Feature 2 (B13-2): Dynamo-safe `indexer`-before-`qkv_proj` execution order
     in `MistralSparseMQAAttention.forward_pre_oproj`, plus local-shard -> wait
     -> peer-shard overlapped Sparse-MQA execution in `SparseMQAImpl.forward`
     with exception-safe `finally:` event wait.

5. Target 5 — `model_executor/layers/vocab_parallel_embedding.py` (1 hunk):
   - Feature 3 (B13-3, Q3): Skip TP mask + all-reduce in
     `VocabParallelEmbedding.forward` when `_flan_cpu_embed_replicated` is True
     (Dynamo-safe: set before `torch.compile` tracing).

6. Target 6 — `models/mistral/mistral_large5/nvidia/routed_moe_overlap.py` (2 hunks):
   - Feature 4 (B13-4, Q2): Enable `flan_fitq2_v3_f32_out_scope(True)` in
     `RoutedMoEOverlap._launch` for `0 < M <= 64` non-SP non-`fork_routed`
     FITQ2 decode, and guard `_mistral_large5_routed_moe_join` dtype parity.

7. Target 7 — `models/mistral/mistral_large5/nvidia/moe.py` (1 hunk):
   - Feature 4 (B13-4, Q2): Cast FP32 `routed_output` to BF16 in
     `MistralLatentMoE.routed_epilogue` on `flan_pcie_tp2_ar_rmsnorm` fallback
     and on `reduced=True`.

8. Target 8 — `models/mistral/mistral_large5/nvidia/mtp.py` (4 hunks):
   - Feature 4 (B13-4, Q2): Register Dynamo-safe
     `torch.ops.vllm.mistral_large5_mtp_routed_moe_ar_norm` (FITQ2 v3 direct
     FP32 -> `ws.ar_f32_to_bf16_rmsnorm`) and fuse MTP MoE `shared_experts` AR
     into `mistral_large5_mtp_ar_add_rmsnorm` (`FLAN_ML5_MTP_FUSE_MOE_AR=1`).

9. Target 9 — `models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py` (7 hunks):
   - Feature 5 (B13-5, Track 4): Add fail-closed `pre_staged_peer: bool = False`
     to `_fused_allreduce_wide_write_read_rms_norm`, add strict
     `_can_arm_wide_peer_store` pre-check, and arm single-shot MXFP8 epilogue
     peer store on all 40 decode `o_proj -> wide_norm` calls and all 12 dense
     `mlp.w2 -> wide_norm` calls (never `mlp.w1`, never MoE `shared_experts.w2`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import py_compile
import sysconfig

EXPECTED_TARGET_COUNT = 9
EXPECTED_HUNK_COUNT = 40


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
    # Target 1: models/mistral/mistral_large5/nvidia/flan_ml5_1m.py (13 hunks)
    # =========================================================================
    flan_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/flan_ml5_1m.py"
    )
    touched.append(flan_py)

    # H1: Globals for B13 paged 4H ext, FITQ2 v3 FP32 out TL, MXFP8 peer-store TL,
    #     and deferred SMQA AG streams/pending map
    apply_hunk(
        flan_py,
        old="""_FP8_MQA_4H_EXT = None
_TOPK_PER_ROW_EXT = None
_GDP_PREFILL_EXT = None
_SPARSE_MQA_NVFP4_EXT = None
_BF12_CSR_LM_HEAD_EXT = None
_TARGET_PREFILL_EMBED_CACHE: tuple[object, torch.Tensor, torch.Tensor] | None = None
_FLAN_FITQ2_SIDE_STREAM_TL = threading.local()
_FLAN_REGISTERED_SIDE_STREAMS: set[int] = set()""",
        new="""_FP8_MQA_4H_EXT = None
_FP8_MQA_4H_PAGED_EXT = None
_TOPK_PER_ROW_EXT = None
_GDP_PREFILL_EXT = None
_SPARSE_MQA_NVFP4_EXT = None
_BF12_CSR_LM_HEAD_EXT = None
_TARGET_PREFILL_EMBED_CACHE: tuple[object, torch.Tensor, torch.Tensor] | None = None
_FLAN_FITQ2_SIDE_STREAM_TL = threading.local()
_FLAN_FITQ2_V3_F32_OUT_TL = threading.local()
_FLAN_MXFP8_PEER_STORE_TL = threading.local()
_FLAN_REGISTERED_SIDE_STREAMS: set[int] = set()
_SMQA_AG_STREAMS: dict[int, torch.cuda.Stream] = {}
_PENDING_SMQA_AG: dict[int, dict[str, object]] = {}""",
        marker="_FP8_MQA_4H_PAGED_EXT = None",
        desc="flan_ml5_1m: add Wave B13 extension cache, thread-local scopes, and SMQA AG state",
    )

    # H2: _get_fp8_mqa_4h_paged_ext() + paged prefill & short-ctx bypass env gates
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


def _get_fp8_mqa_4h_paged_ext():
    global _FP8_MQA_4H_PAGED_EXT
    if _FP8_MQA_4H_PAGED_EXT is None:
        try:
            from vllm.models.mistral.mistral_large5.nvidia import (
                _flan_fp8_mqa_4h_paged_C,
            )
            _FP8_MQA_4H_PAGED_EXT = _flan_fp8_mqa_4h_paged_C
        except ImportError:
            _FP8_MQA_4H_PAGED_EXT = False
    return None if _FP8_MQA_4H_PAGED_EXT is False else _FP8_MQA_4H_PAGED_EXT


def use_indexer_4h_paged_prefill() -> bool:
    return os.environ.get("FLAN_ML5_INDEXER_4H_PAGED_PREFILL", "1") == "1"


def use_indexer_short_ctx_bypass() -> bool:
    return os.environ.get("FLAN_ML5_INDEXER_SHORT_CTX_BYPASS", "1") == "1\"""",
        marker="def _get_fp8_mqa_4h_paged_ext():",
        desc="flan_ml5_1m: add _get_fp8_mqa_4h_paged_ext loader and B13-1 env gates",
    )

    # H3: FITQ2 v3 FP32 out scope + MXFP8 epilogue peer store scope & env gates
    apply_hunk(
        flan_py,
        old="""    if (
        os.environ.get("FLAN_ML5_FITQ2_V3_SIDE_MAX_CTAS_AUTO_STREAM", "0") == "1"
        and torch.cuda.is_available()
    ):
        return torch.cuda.current_stream() != torch.cuda.default_stream()
    return False


_USE_FAST_MXFP8_GEMV = os.environ.get("FLAN_ML5_FAST_MXFP8_GEMV", "1") == "1\"""",
        new="""    if (
        os.environ.get("FLAN_ML5_FITQ2_V3_SIDE_MAX_CTAS_AUTO_STREAM", "0") == "1"
        and torch.cuda.is_available()
    ):
        return torch.cuda.current_stream() != torch.cuda.default_stream()
    return False


@_contextmanager
def flan_fitq2_v3_f32_out_scope(enabled: bool = True):
    \"\"\"Request direct FP32 output from FITQ2 v3 decode (`0 < M <= 64`,
    `no_atomic_w2 == 0`) so downstream `ws.ar_f32_to_bf16_rmsnorm` consumes
    FP32 directly without a BF16 round-trip.\"\"\"
    prev = getattr(_FLAN_FITQ2_V3_F32_OUT_TL, "enabled", False)
    _FLAN_FITQ2_V3_F32_OUT_TL.enabled = bool(enabled)
    try:
        yield
    finally:
        _FLAN_FITQ2_V3_F32_OUT_TL.enabled = prev


def is_flan_fitq2_v3_f32_out_enabled() -> bool:
    return bool(getattr(_FLAN_FITQ2_V3_F32_OUT_TL, "enabled", False))


def use_mxfp8_epilogue_peer_store() -> bool:
    \"\"\"Return True when Wave B13 Track 4 fused MXFP8 epilogue peer store is enabled.\"\"\"
    if os.environ.get("FLAN_ML5_PCIE_BULK_DISABLE", "0") == "1":
        return False
    if os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") != "1":
        return False
    if os.environ.get("FLAN_ML5_PCIE_FUSED_AR_WIDE", "1") != "1":
        return False
    return os.environ.get("FLAN_ML5_MXFP8_EPILOGUE_PEER_STORE", "1") == "1"


def mxfp8_epilogue_peer_store_min_m() -> int:
    return max(
        1,
        int(os.environ.get("FLAN_ML5_MXFP8_EPILOGUE_PEER_MIN_M", "24") or "24"),
    )


@_contextmanager
def flan_mxfp8_epilogue_peer_store_scope(
    handles: tuple[int, int, int, int, int, int] | None,
    expected_m: int,
    expected_n: int,
):
    \"\"\"Single-shot thread-local scope arming fused MXFP8 epilogue direct peer
    store for the exact next matching `[expected_m, expected_n]` W8A16 TC linear.\"\"\"
    state = [False]
    if handles is None:
        yield state
        return
    prev = getattr(_FLAN_MXFP8_PEER_STORE_TL, "req", None)
    _FLAN_MXFP8_PEER_STORE_TL.req = (
        handles,
        int(expected_m),
        int(expected_n),
        state,
    )
    try:
        yield state
    finally:
        _FLAN_MXFP8_PEER_STORE_TL.req = prev


_USE_FAST_MXFP8_GEMV = os.environ.get("FLAN_ML5_FAST_MXFP8_GEMV", "1") == "1\"""",
        marker="def flan_mxfp8_epilogue_peer_store_scope(",
        desc="flan_ml5_1m: add FITQ2 v3 FP32 out scope and MXFP8 epilogue peer-store scope",
    )

    # H4: Wire single-shot fused MXFP8 epilogue peer store into _apply_mxfp8_linear
    apply_hunk(
        flan_py,
        old="""        if _USE_MXFP8_TC and use_tc_m and (padded_n & 15) == 0:
            tc_ext = _get_mxfp8_smallm_ext()
            out = torch.empty((m, padded_n), dtype=torch.bfloat16, device=x.device)
            if _MXFP8_TC_MODE == "w8a8":
                tc_ext.mxfp8_w8a8_tc_sm120(
                    x_2d.contiguous(),
                    weight.view(torch.uint8),
                    weight_scale_linear,
                    out,
                    b_arg,
                )""",
        new="""        if _USE_MXFP8_TC and use_tc_m and (padded_n & 15) == 0:
            tc_ext = _get_mxfp8_smallm_ext()
            out = torch.empty((m, padded_n), dtype=torch.bfloat16, device=x.device)
            _peer_req = getattr(_FLAN_MXFP8_PEER_STORE_TL, "req", None)
            if (
                _peer_req is not None
                and not _peer_req[3][0]
                and _MXFP8_TC_MODE != "w8a8"
                and padded_n == n_out
                and m == _peer_req[1]
                and n_out == _peer_req[2]
                and hasattr(tc_ext, "mxfp8_w8a16_tc_peer_store_sm120")
            ):
                _handles = _peer_req[0]
                if (out.data_ptr() & 15) != 0:
                    out = out.clone()
                _safe_flag = bool(
                    safe_scales
                    and _USE_MXFP8_SAFE_SCALES
                    and os.environ.get("FLAN_ML5_MXFP8_SAFE_SCALES", "1") == "1"
                )
                tc_ext.mxfp8_w8a16_tc_peer_store_sm120(
                    x_2d.contiguous(),
                    weight.view(torch.uint8),
                    weight_scale_linear,
                    out,
                    _handles[0],
                    _handles[1],
                    _handles[2],
                    _handles[4],
                    _handles[5],
                    bias=b_arg,
                    safe_scales=_safe_flag,
                )
                _peer_req[3][0] = True
            elif _MXFP8_TC_MODE == "w8a8":
                tc_ext.mxfp8_w8a8_tc_sm120(
                    x_2d.contiguous(),
                    weight.view(torch.uint8),
                    weight_scale_linear,
                    out,
                    b_arg,
                )""",
        marker="tc_ext.mxfp8_w8a16_tc_peer_store_sm120(",
        desc="flan_ml5_1m: dispatch single-shot MXFP8 epilogue peer store in _apply_mxfp8_linear",
    )

    # H5: Direct 16B-aligned FP32 output in FlanFitq2MoEMethod.apply
    apply_hunk(
        flan_py,
        old="""        m_total = x_c.shape[0]
        out = torch.empty_like(x_c)
        if m_total == 0:
            return out
        if m_total <= 128:
            if (
                os.environ.get("FLAN_ML5_FITQ2_V3", "1") == "1"
                and m_total >= int(os.environ.get("FLAN_ML5_FITQ2_V3_MIN_M", "4"))
            ):
                v3_ext = _get_fitq2_v3_ext()
                if v3_ext is not None:
                    tc_min_m = int(
                        os.environ.get("FLAN_ML5_FITQ2_V3_TC_MIN_M", "4")
                    )
                    no_atomic_w2 = int(
                        os.environ.get("FLAN_ML5_FITQ2_V3_NO_ATOMIC_W2", "0")
                    )
                    side_max_ctas = int(
                        os.environ.get("FLAN_ML5_FITQ2_V3_SIDE_MAX_CTAS", "0")
                    )
                    max_ctas = (
                        side_max_ctas
                        if (side_max_ctas > 0 and is_flan_fitq2_on_side_stream())
                        else 0
                    )
                    v3_ext.fitq2_ml5_moe_forward(
                        x_c,
                        ids_c,
                        wts_c,
                        layer._fitq2_w1_pool,
                        layer._fitq2_w1_offsets,
                        layer._fitq2_w1_codes,
                        layer._fitq2_w1_srow_u,
                        layer._fitq2_w1_suh,
                        layer._fitq2_w1_svh,
                        layer._fitq2_w2_pool,
                        layer._fitq2_w2_offsets,
                        layer._fitq2_w2_codes,
                        layer._fitq2_w2_srow_u,
                        layer._fitq2_w2_suh,
                        layer._fitq2_w2_svh,
                        self.clamp_scale,
                        out,
                        self.w2_k_splits_override,
                        tc_min_m,
                        no_atomic_w2,
                        max_ctas,
                    )
                    return out
            ext.fitq2_ml5_moe_forward(
                x_c,
                ids_c,
                wts_c,
                layer._fitq2_w1_pool,
                layer._fitq2_w1_offsets,
                layer._fitq2_w1_codes,
                layer._fitq2_w1_srow_u,
                layer._fitq2_w1_suh,
                layer._fitq2_w1_svh,
                layer._fitq2_w2_pool,
                layer._fitq2_w2_offsets,
                layer._fitq2_w2_codes,
                layer._fitq2_w2_srow_u,
                layer._fitq2_w2_suh,
                layer._fitq2_w2_svh,
                self.clamp_scale,
                out,
                self.w2_k_splits_override,
            )
            return out
        chunk = max(""",
        new="""        m_total = x_c.shape[0]
        if m_total == 0:
            return torch.empty_like(x_c)
        if m_total <= 128:
            if (
                os.environ.get("FLAN_ML5_FITQ2_V3", "1") == "1"
                and m_total >= int(os.environ.get("FLAN_ML5_FITQ2_V3_MIN_M", "4"))
            ):
                v3_ext = _get_fitq2_v3_ext()
                if v3_ext is not None:
                    tc_min_m = int(
                        os.environ.get("FLAN_ML5_FITQ2_V3_TC_MIN_M", "4")
                    )
                    no_atomic_w2 = int(
                        os.environ.get("FLAN_ML5_FITQ2_V3_NO_ATOMIC_W2", "0")
                    )
                    side_max_ctas = int(
                        os.environ.get("FLAN_ML5_FITQ2_V3_SIDE_MAX_CTAS", "0")
                    )
                    max_ctas = (
                        side_max_ctas
                        if (side_max_ctas > 0 and is_flan_fitq2_on_side_stream())
                        else 0
                    )
                    if (
                        is_flan_fitq2_v3_f32_out_enabled()
                        and os.environ.get("FLAN_ML5_FITQ2_V3_FP32_OUT", "1") == "1"
                        and 0 < m_total <= 64
                        and no_atomic_w2 == 0
                    ):
                        out_v3 = torch.empty(
                            (m_total, x_c.shape[1]),
                            dtype=torch.float32,
                            device=x_c.device,
                        )
                        if (out_v3.data_ptr() & 15) != 0:
                            out_v3 = out_v3.clone()
                    else:
                        out_v3 = torch.empty_like(x_c)
                    v3_ext.fitq2_ml5_moe_forward(
                        x_c,
                        ids_c,
                        wts_c,
                        layer._fitq2_w1_pool,
                        layer._fitq2_w1_offsets,
                        layer._fitq2_w1_codes,
                        layer._fitq2_w1_srow_u,
                        layer._fitq2_w1_suh,
                        layer._fitq2_w1_svh,
                        layer._fitq2_w2_pool,
                        layer._fitq2_w2_offsets,
                        layer._fitq2_w2_codes,
                        layer._fitq2_w2_srow_u,
                        layer._fitq2_w2_suh,
                        layer._fitq2_w2_svh,
                        self.clamp_scale,
                        out_v3,
                        self.w2_k_splits_override,
                        tc_min_m,
                        no_atomic_w2,
                        max_ctas,
                    )
                    return out_v3
            out = torch.empty_like(x_c)
            ext.fitq2_ml5_moe_forward(
                x_c,
                ids_c,
                wts_c,
                layer._fitq2_w1_pool,
                layer._fitq2_w1_offsets,
                layer._fitq2_w1_codes,
                layer._fitq2_w1_srow_u,
                layer._fitq2_w1_suh,
                layer._fitq2_w1_svh,
                layer._fitq2_w2_pool,
                layer._fitq2_w2_offsets,
                layer._fitq2_w2_codes,
                layer._fitq2_w2_srow_u,
                layer._fitq2_w2_suh,
                layer._fitq2_w2_svh,
                self.clamp_scale,
                out,
                self.w2_k_splits_override,
            )
            return out
        out = torch.empty_like(x_c)
        chunk = max(""",
        marker='os.environ.get("FLAN_ML5_FITQ2_V3_FP32_OUT", "1") == "1"',
        desc="flan_ml5_1m: emit direct 16B-aligned FP32 output in FlanFitq2MoEMethod.apply when scoped",
    )

    # H6: Replicated CPU-pinned full-vocab UVA embedding (0 B GPU VRAM, 0 embed ARs)
    apply_hunk(
        flan_py,
        old="""@triton.jit
def _uva_embed_gather_kernel(
    ids_ptr,
    cpu_weight_ptr,
    out_ptr,
    num_tokens,
    hidden_size: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tok >= num_tokens:
        return
    row_id = tl.load(ids_ptr + tok).to(tl.int64)
    src_row = cpu_weight_ptr + row_id * hidden_size
    dst_row = out_ptr + tok * hidden_size
    for off in range(0, hidden_size, BLOCK_D):
        cols = off + tl.arange(0, BLOCK_D)
        mask = cols < hidden_size
        val = tl.load(src_row + cols, mask=mask)
        tl.store(dst_row + cols, val, mask=mask)


class FlanCpuUvaEmbeddingMethod(UnquantizedEmbeddingMethod):
    \"\"\"Moves embed_tokens shard to pinned host RAM and gathers via CUDA UVA.\"\"\"

    _flan_requires_layerwise_reload = True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w = layer.weight.data
        dev = w.device
        dt = w.dtype
        existing_cpu = getattr(layer, "_flan_cpu_weight", None)
        if existing_cpu is not None:
            # Preserve the exact pinned host UVA pointer captured by CUDA graphs.
            if w.numel() > 0:
                assert existing_cpu.shape == w.shape and existing_cpu.dtype == w.dtype, (
                    f"CPU UVA embed reload mismatch: existing={tuple(existing_cpu.shape)}/{existing_cpu.dtype} "
                    f"vs loaded={tuple(w.shape)}/{w.dtype}"
                )
                existing_cpu.copy_(w)
        else:
            cpu_w = torch.empty(w.shape, dtype=dt, device="cpu", pin_memory=True)
            cpu_w.copy_(w)
            layer._flan_cpu_weight = cpu_w
            layer._flan_embed_dim = w.shape[1]
            layer._flan_embed_dtype = dt
        layer.use_fused_embedding = False
        del w
        # Free the GPU weight shard immediately (bypass replace_parameter which keeps old storage!)
        layer._parameters["weight"] = Parameter(
            torch.empty((0,), dtype=dt, device=dev), requires_grad=False
        )
        torch.cuda.empty_cache()

    def embedding(
        self, layer: torch.nn.Module, input_: torch.Tensor
    ) -> torch.Tensor:
        orig_shape = input_.shape
        flat_ids = input_.reshape(-1).contiguous()
        num_tokens = flat_ids.shape[0]
        hidden_size = layer._flan_embed_dim
        out = torch.empty(
            (num_tokens, hidden_size),
            dtype=layer._flan_embed_dtype,
            device=input_.device,
        )
        if num_tokens > 0:
            _uva_embed_gather_kernel[(num_tokens,)](
                flat_ids,
                layer._flan_cpu_weight,
                out,
                num_tokens,
                hidden_size=hidden_size,
                BLOCK_D=1024,
                num_warps=8,
            )
        return out.view(*orig_shape, hidden_size)""",
        new="""@triton.jit
def _uva_embed_gather_kernel(
    ids_ptr,
    cpu_weight_ptr,
    out_ptr,
    num_tokens,
    vocab_size,
    hidden_size: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tok >= num_tokens:
        return
    row_id = tl.load(ids_ptr + tok).to(tl.int64)
    valid_row = (row_id >= 0) & (row_id < vocab_size)
    safe_row = tl.where(valid_row, row_id, 0)
    src_row = cpu_weight_ptr + safe_row * hidden_size
    dst_row = out_ptr + tok * hidden_size
    for off in range(0, hidden_size, BLOCK_D):
        cols = off + tl.arange(0, BLOCK_D)
        mask = cols < hidden_size
        val = tl.load(src_row + cols, mask=mask & valid_row, other=0.0)
        tl.store(dst_row + cols, val, mask=mask)


class FlanCpuUvaEmbeddingMethod(UnquantizedEmbeddingMethod):
    \"\"\"Moves embed_tokens (full replicated vocab or TP shard) to pinned host RAM and gathers via CUDA UVA.\"\"\"

    _flan_requires_layerwise_reload = True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w = layer.weight.data
        dev = w.device
        dt = w.dtype
        existing_cpu = getattr(layer, "_flan_cpu_weight", None)
        if existing_cpu is not None and w.numel() == 0:
            # Level-2 same-checkpoint wake: pinned host UVA weight is already
            # intact; preserve exact pointer, shape, and replicated flag.
            layer.use_fused_embedding = False
            return

        replicated_eligible = (
            os.environ.get("FLAN_ML5_CPU_EMBED_REPLICATED", "1") == "1"
            and getattr(layer, "tp_size", 1) > 1
            and getattr(layer, "reduce_results", True)
            and not getattr(layer, "has_bias", False)
            and "ParallelLMHead" not in type(layer).__name__
            and getattr(layer, "num_added_embeddings", 0) == 0
            and getattr(layer, "org_vocab_size_padded", -1)
            == getattr(layer, "num_embeddings_padded", -2)
            and getattr(layer, "org_vocab_size", 0) > 0
            and w.ndim == 2
            and w.shape[0] == getattr(layer, "num_embeddings_per_partition", -1)
            and w.shape[0] * getattr(layer, "tp_size", 1)
            == getattr(layer, "num_embeddings_padded", -1)
            and getattr(layer, "shard_indices", None) is not None
            and layer.shard_indices.org_vocab_start_index
            == layer.tp_rank * layer.num_embeddings_per_partition
        )

        if replicated_eligible:
            full_rows = int(layer.num_embeddings_padded)
            part_rows = int(w.shape[0])
            tp_size = int(layer.tp_size)
            hidden_size = int(w.shape[1])
            if existing_cpu is not None:
                assert (
                    existing_cpu.shape == (full_rows, hidden_size)
                    and existing_cpu.dtype == dt
                ), (
                    f"CPU UVA replicated embed reload mismatch: "
                    f"existing={tuple(existing_cpu.shape)}/{existing_cpu.dtype} "
                    f"vs expected=({full_rows}, {hidden_size})/{dt}"
                )
                cpu_w = existing_cpu
            else:
                cpu_w = torch.empty(
                    (full_rows, hidden_size),
                    dtype=dt,
                    device="cpu",
                    pin_memory=True,
                )
            if w.numel() > 0:
                pg = getattr(layer, "parallel_group", None)
                if pg is None:
                    from vllm.distributed.parallel_state import get_tp_group

                    pg = get_tp_group()
                chunk_rows = 8192
                for s in range(0, part_rows, chunk_rows):
                    e = min(s + chunk_rows, part_rows)
                    c = e - s
                    gathered = pg.all_gather(w[s:e].contiguous(), dim=0)
                    for r in range(tp_size):
                        cpu_w[r * part_rows + s : r * part_rows + e].copy_(
                            gathered[r * c : (r + 1) * c]
                        )
                    del gathered
                if int(layer.org_vocab_size) < full_rows:
                    cpu_w[int(layer.org_vocab_size) :].zero_()
            layer._flan_cpu_weight = cpu_w
            layer._flan_embed_dim = hidden_size
            layer._flan_embed_dtype = dt
            layer._flan_vocab_size = int(layer.org_vocab_size)
            layer._flan_cpu_embed_replicated = True
        else:
            if existing_cpu is not None:
                # Preserve the exact pinned host UVA pointer captured by CUDA graphs.
                if w.numel() > 0:
                    assert (
                        existing_cpu.shape == w.shape
                        and existing_cpu.dtype == w.dtype
                    ), (
                        f"CPU UVA embed reload mismatch: "
                        f"existing={tuple(existing_cpu.shape)}/{existing_cpu.dtype} "
                        f"vs loaded={tuple(w.shape)}/{w.dtype}"
                    )
                    existing_cpu.copy_(w)
                cpu_w = existing_cpu
            else:
                cpu_w = torch.empty(w.shape, dtype=dt, device="cpu", pin_memory=True)
                cpu_w.copy_(w)
                layer._flan_cpu_weight = cpu_w
                layer._flan_embed_dim = w.shape[1]
                layer._flan_embed_dtype = dt
            layer._flan_vocab_size = int(cpu_w.shape[0])
            layer._flan_cpu_embed_replicated = False
        layer.use_fused_embedding = False
        del w
        # Free the GPU weight shard immediately (bypass replace_parameter which keeps old storage!)
        layer._parameters["weight"] = Parameter(
            torch.empty((0,), dtype=dt, device=dev), requires_grad=False
        )
        torch.cuda.empty_cache()

    def embedding(
        self, layer: torch.nn.Module, input_: torch.Tensor
    ) -> torch.Tensor:
        orig_shape = input_.shape
        flat_ids = input_.reshape(-1).contiguous()
        num_tokens = flat_ids.shape[0]
        hidden_size = layer._flan_embed_dim
        vocab_size = int(
            getattr(layer, "_flan_vocab_size", layer._flan_cpu_weight.shape[0])
        )
        out = torch.empty(
            (num_tokens, hidden_size),
            dtype=layer._flan_embed_dtype,
            device=input_.device,
        )
        if num_tokens > 0:
            _uva_embed_gather_kernel[(num_tokens,)](
                flat_ids,
                layer._flan_cpu_weight,
                out,
                num_tokens,
                vocab_size,
                hidden_size=hidden_size,
                BLOCK_D=1024,
                num_warps=8,
            )
        return out.view(*orig_shape, hidden_size)""",
        marker="layer._flan_cpu_embed_replicated = True",
        desc="flan_ml5_1m: add replicated CPU-pinned full-vocab UVA embedding and bounds check",
    )

    # H7: Drain _PENDING_SMQA_AG in destroy_flan_pcie_tp2_bulk & bulk_all_reduce_bf16
    apply_hunk(
        flan_py,
        old="""def destroy_flan_pcie_tp2_bulk() -> None:
    ws = _PCIE_BULK_STATE["ws"]
    if ws is not None:
        try:
            ws.close()
        except Exception:
            pass
    _PCIE_BULK_STATE["ws"] = None
    _PCIE_BULK_STATE["ready"] = False
    _PCIE_BULK_STATE["attempted"] = False
    _PCIE_BULK_STATE["rank"] = -1
    _PCIE_BULK_STATE["device_idx"] = -1
    _PCIE_BULK_STATE["slot_bytes"] = 0
    _PCIE_BULK_STATE.pop("async_bf16_meta", None)
    _PCIE_BULK_STATE.pop("async_bf16_metas", None)


def flan_pcie_tp2_bulk_all_reduce_bf16(
    inp: torch.Tensor,
    *,
    cpu_group=None,
    rank: int | None = None,
    min_elems_override: int | None = None,
) -> torch.Tensor | None:
    \"\"\"TP=2 bulk PCIe IPC AllReduce for contiguous 16B-aligned BF16 CUDA tensors.\"\"\"
    if os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") != "1":""",
        new="""def destroy_flan_pcie_tp2_bulk() -> None:
    if _PENDING_SMQA_AG:
        try:
            flan_smqa_drain_pending_ag()
        except Exception:
            _PENDING_SMQA_AG.clear()
    ws = _PCIE_BULK_STATE["ws"]
    if ws is not None:
        try:
            ws.close()
        except Exception:
            pass
    _PCIE_BULK_STATE["ws"] = None
    _PCIE_BULK_STATE["ready"] = False
    _PCIE_BULK_STATE["attempted"] = False
    _PCIE_BULK_STATE["rank"] = -1
    _PCIE_BULK_STATE["device_idx"] = -1
    _PCIE_BULK_STATE["slot_bytes"] = 0
    _PCIE_BULK_STATE.pop("async_bf16_meta", None)
    _PCIE_BULK_STATE.pop("async_bf16_metas", None)
    _SMQA_AG_STREAMS.clear()


def flan_pcie_tp2_bulk_all_reduce_bf16(
    inp: torch.Tensor,
    *,
    cpu_group=None,
    rank: int | None = None,
    min_elems_override: int | None = None,
) -> torch.Tensor | None:
    \"\"\"TP=2 bulk PCIe IPC AllReduce for contiguous 16B-aligned BF16 CUDA tensors.\"\"\"
    if _PENDING_SMQA_AG:
        flan_smqa_drain_pending_ag()
    if os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") != "1":""",
        marker="_SMQA_AG_STREAMS.clear()",
        desc="flan_ml5_1m: drain pending SMQA AG on destroy_flan_pcie_tp2_bulk and bulk_all_reduce_bf16",
    )

    # H8: Add flan_pcie_tp2_get_epilogue_peer_store_handles + fail-closed pre_staged_peer
    #     and _PENDING_SMQA_AG drain in flan_pcie_tp2_all_reduce_wide_write_read_rms_norm
    apply_hunk(
        flan_py,
        old="""def flan_pcie_tp2_all_reduce_wide_write_read_rms_norm(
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
    return True""",
        new="""def flan_pcie_tp2_get_epilogue_peer_store_handles(
    device: torch.device,
    num_tokens: int,
    hidden_size: int,
) -> tuple[int, int, int, int, int, int] | None:
    \"\"\"Return immutable 6-tuple of raw device pointers for Wave B13 Track 4
    fused MXFP8 epilogue direct peer store, or `None` if ineligible.\"\"\"
    if not use_mxfp8_epilogue_peer_store():
        return None
    m_i, h_i = int(num_tokens), int(hidden_size)
    if m_i < mxfp8_epilogue_peer_store_min_m() or m_i > 64:
        return None
    if (h_i % 256) != 0 or not (256 <= h_i <= 4096):
        return None
    if _pcie_is_batch_invariant():
        return None
    if not _pcie_check_tp2_dcp1_if_initialized():
        return None
    if _PENDING_SMQA_AG:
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
        or not hasattr(ws, "get_epilogue_peer_store_handles")
        or not hasattr(ws, "all_reduce_wide_write_read_rms_norm")
    ):
        return None
    if int(_PCIE_BULK_STATE["device_idx"]) >= 0:
        dev_idx = (
            int(device.index)
            if device.index is not None
            else int(torch.cuda.current_device())
        )
        if dev_idx != int(_PCIE_BULK_STATE["device_idx"]):
            return None
    slot_bytes = int(
        getattr(ws, "slot_bytes", _PCIE_BULK_STATE.get("slot_bytes", 0)) or 0
    )
    if slot_bytes <= 0 or slot_bytes < m_i * h_i * 2:
        return None
    try:
        tc_ext = _get_mxfp8_smallm_ext()
    except Exception:
        return None
    if tc_ext is None or not hasattr(tc_ext, "mxfp8_w8a16_tc_peer_store_sm120"):
        return None
    handles = ws.get_epilogue_peer_store_handles()
    if not isinstance(handles, tuple) or len(handles) != 6:
        return None
    need_packs = m_i * (h_i // 8)
    if int(handles[1]) < need_packs:
        return None
    return handles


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
    pre_staged_peer: bool = False,
) -> bool:
    \"\"\"Invoke SM120 TP=2 PCIe-IPC `ws.all_reduce_wide_write_read_rms_norm(...)`.

    Handles both `M <= 64` (1-shot CUDA-graphed IPC, optionally with Wave B13
    Track 4 `pre_staged_peer=True`) and `M > 64` (CE-DMA BF12 fused
    unpack+wide_norm prefill) with rank-invariant alignment normalization.
    Fail-closed invariant: if `pre_staged_peer=True` and ANY guard fails before
    calling `ws.all_reduce_wide_write_read_rms_norm`, raises `RuntimeError`
    rather than leaving an unconsumed bumped peer epoch.
    \"\"\"
    def _fail() -> bool:
        if pre_staged_peer:
            raise RuntimeError(
                "pre_staged_peer=True could not be consumed by PcieTp2Workspace"
            )
        return False

    if _PENDING_SMQA_AG:
        if pre_staged_peer:
            raise RuntimeError(
                "pre_staged_peer=True could not be consumed by PcieTp2Workspace "
                "(deferred SMQA AG pending)"
            )
        flan_smqa_drain_pending_ag()
    if not use_pcie_fused_ar_wide_residual():
        return _fail()
    if not _PCIE_BULK_STATE["ready"]:
        if (
            _PCIE_BULK_STATE["attempted"]
            or torch.cuda.is_current_stream_capturing()
            or not warmup_pcie_fused_ar_wide_residual()
        ):
            return _fail()
    ws = _PCIE_BULK_STATE["ws"]
    if (
        not _PCIE_BULK_STATE["ready"]
        or ws is None
        or not ws.is_connected
        or getattr(ws, "is_poisoned", False)
        or (hasattr(ws, "has_pending_async") and ws.has_pending_async())
        or not hasattr(ws, "all_reduce_wide_write_read_rms_norm")
    ):
        return _fail()
    if int(_PCIE_BULK_STATE["device_idx"]) >= 0 and streams.device.index != int(
        _PCIE_BULK_STATE["device_idx"]
    ):
        return _fail()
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
        return _fail()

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
        pre_staged_peer=bool(pre_staged_peer),
    )
    for dst, src in staged_outs:
        dst.copy_(src)
    return True""",
        marker="def flan_pcie_tp2_get_epilogue_peer_store_handles(",
        desc="flan_ml5_1m: add epilogue peer-store handles helper and fail-closed pre_staged_peer in wide AR",
    )

    # H9: Drain _PENDING_SMQA_AG in flan_pcie_tp2_ar_rmsnorm & flan_pcie_tp2_ar_add_rmsnorm
    apply_hunk(
        flan_py,
        old="""def flan_pcie_tp2_ar_rmsnorm(
    inp: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor | None:
    \"\"\"Wave B11 fused TP=2 PCIe-IPC AllReduce + RMSNorm for decode routed MoE (`M <= 64`).

    Accepts BF16 or FP32 `[M, H]` partial routed output and BF16 `[H]` RMSNorm
    weight. Returns BF16 `[M, H]` normalized output, or `None` on any ineligible
    case (fail-closed; never falls back rank-locally on pointer alignment).
    \"\"\"
    if not use_pcie_fused_routed_ar_norm():""",
        new="""def flan_pcie_tp2_ar_rmsnorm(
    inp: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor | None:
    \"\"\"Wave B11 fused TP=2 PCIe-IPC AllReduce + RMSNorm for decode routed MoE (`M <= 64`).

    Accepts BF16 or FP32 `[M, H]` partial routed output and BF16 `[H]` RMSNorm
    weight. Returns BF16 `[M, H]` normalized output, or `None` on any ineligible
    case (fail-closed; never falls back rank-locally on pointer alignment).
    \"\"\"
    if _PENDING_SMQA_AG:
        flan_smqa_drain_pending_ag()
    if not use_pcie_fused_routed_ar_norm():""",
        marker='    """Wave B11 fused TP=2 PCIe-IPC AllReduce + RMSNorm for decode routed MoE (`M <= 64`).\n\n    Accepts BF16 or FP32 `[M, H]` partial routed output and BF16 `[H]` RMSNorm\n    weight. Returns BF16 `[M, H]` normalized output, or `None` on any ineligible\n    case (fail-closed; never falls back rank-locally on pointer alignment).\n    """\n    if _PENDING_SMQA_AG:\n        flan_smqa_drain_pending_ag()',
        desc="flan_ml5_1m: drain pending SMQA AG in flan_pcie_tp2_ar_rmsnorm",
    )

    # H10: Drain _PENDING_SMQA_AG in ar_add_rmsnorm, bf16_dma_submit & wide_dma_submit
    apply_hunk(
        flan_py,
        old="""    \"\"\"Wave B12 fused TP=2 PCIe-IPC AllReduce + Residual-Add + RMSNorm (`M <= 64`).

    Computes `res_out = (residual_in + AR(inp))` (or `AR(inp)` when
    `residual_in is None`) and `out = RMSNorm(res_out, norm_weight, eps)` in 1
    CUDA-graph-safe kernel launch. Returns `(out, res_out)` or `None` on any
    ineligible case (strict fail-closed; never mutates `residual_in` or
    `residual_out` on failure).
    \"\"\"
    if not use_pcie_fused_mtp_ar_norm():""",
        new="""    \"\"\"Wave B12 fused TP=2 PCIe-IPC AllReduce + Residual-Add + RMSNorm (`M <= 64`).

    Computes `res_out = (residual_in + AR(inp))` (or `AR(inp)` when
    `residual_in is None`) and `out = RMSNorm(res_out, norm_weight, eps)` in 1
    CUDA-graph-safe kernel launch. Returns `(out, res_out)` or `None` on any
    ineligible case (strict fail-closed; never mutates `residual_in` or
    `residual_out` on failure).
    \"\"\"
    if _PENDING_SMQA_AG:
        flan_smqa_drain_pending_ag()
    if not use_pcie_fused_mtp_ar_norm():""",
        marker='    """Wave B12 fused TP=2 PCIe-IPC AllReduce + Residual-Add + RMSNorm (`M <= 64`).\n\n    Computes `res_out = (residual_in + AR(inp))` (or `AR(inp)` when\n    `residual_in is None`) and `out = RMSNorm(res_out, norm_weight, eps)` in 1\n    CUDA-graph-safe kernel launch. Returns `(out, res_out)` or `None` on any\n    ineligible case (strict fail-closed; never mutates `residual_in` or\n    `residual_out` on failure).\n    """\n    if _PENDING_SMQA_AG:\n        flan_smqa_drain_pending_ag()',
        desc="flan_ml5_1m: drain pending SMQA AG in flan_pcie_tp2_ar_add_rmsnorm",
    )

    # H11: Drain _PENDING_SMQA_AG in bf16_dma_submit & wide_dma_submit + add deferred SMQA AG API
    apply_hunk(
        flan_py,
        old="""    \"\"\"Submit Wave B11/B12 2-slot FIFO async prefill CE-DMA BF16/BF12 AllReduce.

    Safe to invoke under `with torch.cuda.stream(fork_stream):`. Supports up to
    2 concurrent single-slot handles in strict FIFO order and optional dim-0
    `slice_offset`/`slice_rows`. Returns an `AsyncDmaHandle` on submission, or
    `None` on fail-closed rejection (never leaves a pending handle on rejection).
    \"\"\"
    if not use_pcie_async_prefill_dma():""",
        new="""    \"\"\"Submit Wave B11/B12 2-slot FIFO async prefill CE-DMA BF16/BF12 AllReduce.

    Safe to invoke under `with torch.cuda.stream(fork_stream):`. Supports up to
    2 concurrent single-slot handles in strict FIFO order and optional dim-0
    `slice_offset`/`slice_rows`. Returns an `AsyncDmaHandle` on submission, or
    `None` on fail-closed rejection (never leaves a pending handle on rejection).
    \"\"\"
    if _PENDING_SMQA_AG:
        flan_smqa_drain_pending_ag()
    if not use_pcie_async_prefill_dma():""",
        marker='    """Submit Wave B11/B12 2-slot FIFO async prefill CE-DMA BF16/BF12 AllReduce.\n\n    Safe to invoke under `with torch.cuda.stream(fork_stream):`. Supports up to\n    2 concurrent single-slot handles in strict FIFO order and optional dim-0\n    `slice_offset`/`slice_rows`. Returns an `AsyncDmaHandle` on submission, or\n    `None` on fail-closed rejection (never leaves a pending handle on rejection).\n    """\n    if _PENDING_SMQA_AG:\n        flan_smqa_drain_pending_ag()',
        desc="flan_ml5_1m: drain pending SMQA AG in flan_pcie_tp2_all_reduce_bf16_dma_submit",
    )

    # Wait: also drain in wide_dma_submit AND add the SMQA deferred AG helpers!
    # Let's make those two clean hunks (H12 & H13 -> total 13 hunks in flan_ml5_1m,
    # total 37 hunks across 9 targets — let's update EXPECTED_HUNK_COUNT below!).
    apply_hunk(
        flan_py,
        old="""    \"\"\"Submit Wave B11/B12 2-slot FIFO async prefill CE-DMA wide-residual AllReduce.

    Caller MUST validate all `wide_residual` + `streams` + `next_wide_reads` +
    `extra_update` eligibility checks BEFORE calling submit so that
    `flan_pcie_tp2_all_reduce_wide_dma_finish` is 100% guaranteed to run.
    \"\"\"
    if not use_pcie_async_prefill_dma():""",
        new="""    \"\"\"Submit Wave B11/B12 2-slot FIFO async prefill CE-DMA wide-residual AllReduce.

    Caller MUST validate all `wide_residual` + `streams` + `next_wide_reads` +
    `extra_update` eligibility checks BEFORE calling submit so that
    `flan_pcie_tp2_all_reduce_wide_dma_finish` is 100% guaranteed to run.
    \"\"\"
    if _PENDING_SMQA_AG:
        flan_smqa_drain_pending_ag()
    if not use_pcie_async_prefill_dma():""",
        marker='    """Submit Wave B11/B12 2-slot FIFO async prefill CE-DMA wide-residual AllReduce.\n\n    Caller MUST validate all `wide_residual` + `streams` + `next_wide_reads` +\n    `extra_update` eligibility checks BEFORE calling submit so that\n    `flan_pcie_tp2_all_reduce_wide_dma_finish` is 100% guaranteed to run.\n    """\n    if _PENDING_SMQA_AG:\n        flan_smqa_drain_pending_ag()',
        desc="flan_ml5_1m: drain pending SMQA AG in flan_pcie_tp2_all_reduce_wide_dma_submit",
    )

    apply_hunk(
        flan_py,
        old="""    if staged_out is not None:
        out_rows.copy_(staged_out)
    return out_rows""",
        new="""    if staged_out is not None:
        out_rows.copy_(staged_out)
    return out_rows


def use_smqa_local_ag_overlap() -> bool:
    \"\"\"Return True when Wave B13-2 deferred TP=2 indexer AG + local-shard Sparse-MQA overlap is enabled.\"\"\"
    return (
        os.environ.get("FLAN_ML5_SMQA_LOCAL_AG_OVERLAP", "1") == "1"
        and os.environ.get("FLAN_ML5_PCIE_BULK_DISABLE", "0") != "1"
    )


def use_smqa_indexer_before_qkv() -> bool:
    \"\"\"Return True when Sparse-MQA runs `self.indexer` before `self.qkv_proj`.\"\"\"
    return os.environ.get("FLAN_ML5_SMQA_INDEXER_BEFORE_QKV", "1") == "1"


def _get_smqa_ag_stream(device: torch.device) -> torch.cuda.Stream:
    dev_idx = (
        int(device.index)
        if device.index is not None
        else int(torch.cuda.current_device())
    )
    stream = _SMQA_AG_STREAMS.get(dev_idx)
    if stream is None:
        highest_prio = torch.cuda.Stream.priority_range()[1]
        stream = torch.cuda.Stream(dev_idx, priority=highest_prio)
        _SMQA_AG_STREAMS[dev_idx] = stream
    return stream


def flan_smqa_drain_pending_ag(buf_ptr: int | None = None) -> None:
    \"\"\"Wait on current CUDA stream for one (or all) deferred Sparse-MQA AG ops.\"\"\"
    if not _PENDING_SMQA_AG:
        return
    if buf_ptr is not None:
        entry = _PENDING_SMQA_AG.pop(int(buf_ptr), None)
        if entry is not None:
            done_ev = entry.get("done_ev")
            if done_ev is not None:
                torch.cuda.current_stream().wait_event(done_ev)
        return
    entries = list(_PENDING_SMQA_AG.values())
    _PENDING_SMQA_AG.clear()
    cur = torch.cuda.current_stream()
    for entry in entries:
        done_ev = entry.get("done_ev")
        if done_ev is not None:
            cur.wait_event(done_ev)


def flan_smqa_pop_pending_ag(buf_ptr: int) -> dict[str, object] | None:
    \"\"\"Pop any pending deferred Sparse-MQA AG state keyed by `topk_indices_buffer.data_ptr()`.\"\"\"
    if not _PENDING_SMQA_AG:
        return None
    return _PENDING_SMQA_AG.pop(int(buf_ptr), None)


def flan_smqa_submit_deferred_ag(
    buf_ptr: int,
    local_topk: torch.Tensor,
    out_topk: torch.Tensor,
    r0: int,
    r1: int,
    n0: int,
    n1: int,
    max_seqlen_k: int,
) -> bool:
    \"\"\"Submit TP=2 `all_gather_i32_packed` on a dedicated high-priority CUDA stream
    so `qkv_proj` and local-shard Sparse-MQA overlap with PCIe top-k exchange.\"\"\"
    if not use_smqa_local_ag_overlap():
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    if not flan_pcie_tp2_all_gather_i32_ready(local_topk.device):
        return False
    ws = _PCIE_BULK_STATE["ws"]
    if (
        ws is None
        or not ws.is_connected
        or getattr(ws, "is_poisoned", False)
        or (hasattr(ws, "has_pending_async") and ws.has_pending_async())
    ):
        return False
    # Drain any stale deferred AG on the workspace before reusing PcieTp2Workspace.
    if _PENDING_SMQA_AG:
        flan_smqa_drain_pending_ag()
    cur_stream = torch.cuda.current_stream()
    ag_stream = _get_smqa_ag_stream(local_topk.device)
    ready_ev = torch.cuda.Event()
    done_ev = torch.cuda.Event()
    ready_ev.record(cur_stream)
    with torch.cuda.stream(ag_stream):
        ag_stream.wait_event(ready_ev)
        res = flan_pcie_tp2_all_gather_i32(
            local_topk,
            out_topk,
            int(n0),
            int(n1),
            max_seqlen_k=int(max_seqlen_k),
        )
        if res is None:
            return False
        if hasattr(local_topk, "record_stream"):
            local_topk.record_stream(ag_stream)
        if hasattr(out_topk, "record_stream"):
            out_topk.record_stream(ag_stream)
        done_ev.record(ag_stream)
    _PENDING_SMQA_AG[int(buf_ptr)] = {
        "r0": int(r0),
        "r1": int(r1),
        "n0": int(n0),
        "n1": int(n1),
        "total_tokens": int(n0) + int(n1),
        "topk_tokens": int(local_topk.shape[1]),
        "local_topk": local_topk,
        "done_ev": done_ev,
        "ag_stream": ag_stream,
    }
    return True""",
        marker="def flan_smqa_submit_deferred_ag(",
        desc="flan_ml5_1m: add deferred SMQA AG stream and submit/pop/drain helpers",
    )

    # =========================================================================
    # Target 2: v1/attention/backends/mla/indexer.py (4 hunks)
    # =========================================================================
    mla_idx_py = _resolve_vllm_file(
        vllm_root, "v1/attention/backends/mla/indexer.py"
    )
    touched.append(mla_idx_py)

    # H14: Add query_req_idx field to DeepseekV32IndexerPrefillChunkMetadata
    apply_hunk(
        mla_idx_py,
        old="""    local_total_seq_lens: int = 0
    max_local_total_seq_lens: int = 0

    pcp_deinterleave_idx: torch.Tensor | None = None""",
        new="""    local_total_seq_lens: int = 0
    max_local_total_seq_lens: int = 0

    pcp_deinterleave_idx: torch.Tensor | None = None
    query_req_idx: torch.Tensor | None = None""",
        marker="query_req_idx: torch.Tensor | None = None",
        desc="mla_indexer: add query_req_idx field to DeepseekV32IndexerPrefillChunkMetadata",
    )

    # H15: Add _get_flan_fp8_mqa_4h_paged_ext & _use_flan_indexer_4h_paged_prefill
    apply_hunk(
        mla_idx_py,
        old="""def _use_flan_indexer_4h_fused_topk_prefill() -> bool:
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            use_indexer_4h_fused_topk_prefill,
        )

        return use_indexer_4h_fused_topk_prefill()
    except Exception:
        return False""",
        new="""def _use_flan_indexer_4h_fused_topk_prefill() -> bool:
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            use_indexer_4h_fused_topk_prefill,
        )

        return use_indexer_4h_fused_topk_prefill()
    except Exception:
        return False


def _get_flan_fp8_mqa_4h_paged_ext():
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            _get_fp8_mqa_4h_paged_ext,
        )

        return _get_fp8_mqa_4h_paged_ext()
    except Exception:
        return None


def _use_flan_indexer_4h_paged_prefill() -> bool:
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            use_indexer_4h_paged_prefill,
        )

        return use_indexer_4h_paged_prefill()
    except Exception:
        return False""",
        marker="def _get_flan_fp8_mqa_4h_paged_ext():",
        desc="mla_indexer: add _get_flan_fp8_mqa_4h_paged_ext and _use_flan_indexer_4h_paged_prefill",
    )

    # H16: Keep flan_4h_fused_topk_eligible True when either 4h or 4h_paged ext is available
    apply_hunk(
        mla_idx_py,
        old="""        _flan_4h_ext = (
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
        new="""        _flan_4h_ext = (
            _get_flan_fp8_mqa_4h_ext()
            if _use_flan_indexer_4h_fused_topk_prefill()
            else None
        )
        _flan_4h_paged_ext = (
            _get_flan_fp8_mqa_4h_paged_ext()
            if _use_flan_indexer_4h_paged_prefill()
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
            and (
                (
                    _flan_4h_ext is not None
                    and hasattr(
                        _flan_4h_ext, "fp8_mqa_logits_4h_fused_topk_prefill_sm120"
                    )
                )
                or (
                    _flan_4h_paged_ext is not None
                    and hasattr(
                        _flan_4h_paged_ext,
                        "fp8_mqa_logits_4h_paged_fused_topk_sm120",
                    )
                )
            )
        )""",
        marker="fp8_mqa_logits_4h_paged_fused_topk_sm120",
        desc="mla_indexer: keep flan_4h_fused_topk_eligible True when paged 4H ext is available",
    )

    # H17: Build query_req_idx in build_prefill_chunk_metadata for multi-req chunks
    apply_hunk(
        mla_idx_py,
        old="""    pcp_deinterleave_idx = pcp_plan.deinterleave_idx if pcp_plan is not None else None

    token_start = query_start_loc_cpu[start_idx].item()
    if query_slice is not None:
        token_end = token_start + qs_stop
        token_start = token_start + qs_start
        skip_kv_gather = skip_kv_gather or qs_start > 0
    else:
        token_end = query_start_loc_cpu[end_idx].item()

    return DeepseekV32IndexerPrefillChunkMetadata(
        pcp_deinterleave_idx=pcp_deinterleave_idx,
        cu_seqlen_ks=cu_seq_len_ks,
        cu_seqlen_ke=cu_seq_len_ke,
        cu_seq_lens=cu_seq_lens,
        token_to_seq=token_to_seq,
        total_seq_lens=total_seq_lens,
        max_seqlen_k=int(compressed_seq_lens_cpu[start_idx:end_idx].max()),
        block_table=block_table[start_idx:end_idx],
        token_start=token_start,
        token_end=token_end,
        num_reqs=num_reqs,
        req_start=start_idx,
        skip_kv_gather=skip_kv_gather,
        local_cu_seq_lens=local_cu_seq_lens,
        local_total_seq_lens=local_total_seq_lens,
        max_local_total_seq_lens=max_local_total_seq_lens,
    )""",
        new="""    pcp_deinterleave_idx = pcp_plan.deinterleave_idx if pcp_plan is not None else None
    query_req_idx: torch.Tensor | None = None
    if num_reqs > 1 and output_query_len > 0 and pcp_plan is None:
        req_q_lens = torch.diff(query_start_loc_cpu[start_idx : end_idx + 1])
        query_req_idx_cpu = torch.repeat_interleave(
            torch.arange(num_reqs, dtype=torch.int32), req_q_lens
        )[qs_start:qs_stop].contiguous()
        if PIN_MEMORY and device.type == "cuda":
            query_req_idx = query_req_idx_cpu.pin_memory().to(
                device, non_blocking=True
            )
        else:
            query_req_idx = query_req_idx_cpu.to(device, non_blocking=True)

    token_start = query_start_loc_cpu[start_idx].item()
    if query_slice is not None:
        token_end = token_start + qs_stop
        token_start = token_start + qs_start
        skip_kv_gather = skip_kv_gather or qs_start > 0
    else:
        token_end = query_start_loc_cpu[end_idx].item()

    return DeepseekV32IndexerPrefillChunkMetadata(
        pcp_deinterleave_idx=pcp_deinterleave_idx,
        query_req_idx=query_req_idx,
        cu_seqlen_ks=cu_seq_len_ks,
        cu_seqlen_ke=cu_seq_len_ke,
        cu_seq_lens=cu_seq_lens,
        token_to_seq=token_to_seq,
        total_seq_lens=total_seq_lens,
        max_seqlen_k=int(compressed_seq_lens_cpu[start_idx:end_idx].max()),
        block_table=block_table[start_idx:end_idx],
        token_start=token_start,
        token_end=token_end,
        num_reqs=num_reqs,
        req_start=start_idx,
        skip_kv_gather=skip_kv_gather,
        local_cu_seq_lens=local_cu_seq_lens,
        local_total_seq_lens=local_total_seq_lens,
        max_local_total_seq_lens=max_local_total_seq_lens,
    )""",
        marker="query_req_idx=query_req_idx,",
        desc="mla_indexer: populate query_req_idx for multi-req prefill chunks",
    )

    # =========================================================================
    # Target 3: model_executor/layers/sparse_attn_indexer.py (5 hunks)
    # =========================================================================
    sai_py = _resolve_vllm_file(
        vllm_root, "model_executor/layers/sparse_attn_indexer.py"
    )
    touched.append(sai_py)

    # H18: Add B13-1 paged/short-ctx helpers, profile helper, deferred AG helper,
    #      and _run_flan_paged_prefill_chunks
    apply_hunk(
        sai_py,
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


def _get_flan_fp8_mqa_4h_paged_ext():
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            _get_fp8_mqa_4h_paged_ext,
        )
        return _get_fp8_mqa_4h_paged_ext()
    except Exception:
        return None


def _use_flan_indexer_4h_paged_prefill() -> bool:
    return os.environ.get("FLAN_ML5_INDEXER_4H_PAGED_PREFILL", "1") == "1"


def _use_flan_indexer_short_ctx_bypass() -> bool:
    return os.environ.get("FLAN_ML5_INDEXER_SHORT_CTX_BYPASS", "1") == "1"


def _can_use_flan_paged_prefill_profile(
    q_quant: torch.Tensor,
    head_dim: int,
    topk_tokens: int,
    use_fp4_cache: bool,
    logits_dtype: torch.dtype,
    dcp_world_size: int,
    use_pcp: bool,
    candidate_blocks: torch.Tensor | None,
) -> bool:
    if not _use_flan_indexer_4h_paged_prefill():
        return False
    if not (
        current_platform.is_cuda()
        and not use_fp4_cache
        and not mqa_logits_use_mx_scales()
        and logits_dtype == torch.float32
        and q_quant.dtype == torch.float8_e4m3fn
        and q_quant.ndim == 3
        and q_quant.shape[1] == 4
        and q_quant.shape[2] == 128
        and head_dim == 128
        and 1 <= topk_tokens <= 2048
        and dcp_world_size == 1
        and not use_pcp
        and candidate_blocks is None
    ):
        return False
    ext = _get_flan_fp8_mqa_4h_paged_ext()
    return ext is not None and hasattr(
        ext, "fp8_mqa_logits_4h_paged_fused_topk_sm120"
    )


def _maybe_submit_flan_smqa_deferred_ag(
    buf_ptr: int,
    local_topk: torch.Tensor,
    out_topk: torch.Tensor,
    r0: int,
    r1: int,
    n0: int,
    n1: int,
    max_seqlen_k: int,
) -> bool:
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            flan_smqa_submit_deferred_ag,
            use_nvfp4_kv,
            use_smqa_local_ag_overlap,
            use_sparse_mqa_nvfp4_cuda,
        )

        if not (
            use_smqa_local_ag_overlap()
            and use_nvfp4_kv()
            and use_sparse_mqa_nvfp4_cuda()
        ):
            return False
        return flan_smqa_submit_deferred_ag(
            buf_ptr,
            local_topk,
            out_topk,
            r0,
            r1,
            n0,
            n1,
            max_seqlen_k,
        )
    except Exception:
        return False


def _drain_flan_smqa_pending_ag(buf_ptr: int) -> None:
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            _PENDING_SMQA_AG,
            flan_smqa_drain_pending_ag,
        )

        if _PENDING_SMQA_AG:
            flan_smqa_drain_pending_ag(buf_ptr)
    except Exception:
        pass


def _run_flan_paged_prefill_chunks(
    *,
    prefill_chunks,
    prefill_kv_cache: torch.Tensor,
    prefill_q: torch.Tensor,
    prefill_weights: torch.Tensor,
    topk_indices_buffer: torch.Tensor,
    topk_tokens: int,
    num_tokens: int,
    has_decode: bool,
    paged_ext,
) -> None:
    single_full_chunk = (
        not has_decode
        and len(prefill_chunks) == 1
        and prefill_chunks[0].token_start == 0
        and prefill_chunks[0].token_end == num_tokens
    )
    for chunk in prefill_chunks:
        row_start, row_end = chunk.token_start, chunk.token_end
        q_slice = prefill_q[row_start:row_end]
        w_slice = prefill_weights[row_start:row_end]
        topk_indices = topk_indices_buffer[row_start:row_end, :topk_tokens]
        if chunk.local_total_seq_lens == 0 or q_slice.shape[0] == 0:
            topk_indices.fill_(-1)
            continue
        row_ends = (
            chunk.cu_seqlen_ke.contiguous()
            if chunk.num_reqs == 1
            else (chunk.cu_seqlen_ke - chunk.cu_seqlen_ks).contiguous()
        )
        req_idx = (
            None
            if chunk.num_reqs == 1
            else chunk.query_req_idx.contiguous()
        )
        if (
            _use_flan_indexer_short_ctx_bypass()
            and chunk.max_seqlen_k <= topk_tokens
            and topk_indices.is_contiguous()
            and hasattr(paged_ext, "fp8_mqa_short_ctx_topk_sm120")
        ):
            paged_ext.fp8_mqa_short_ctx_topk_sm120(
                row_ends,
                topk_indices,
                1,
                int(topk_tokens),
                None,
                int(chunk.max_seqlen_k),
            )
            continue
        bt_c = chunk.block_table
        if bt_c.dim() >= 2 and bt_c.stride(-1) != 1:
            bt_c = bt_c.clone(memory_format=torch.contiguous_format)
        else:
            bt_c = bt_c.contiguous()
        _tp2_fused_shard = None
        if (
            _use_flan_indexer_tp2_shard()
            and not has_decode
            and (topk_tokens % 4) == 0
            and topk_indices.is_contiguous()
        ):
            _tp2_rank_fused = _get_flan_indexer_tp2_shard_rank(q_slice.device)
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
            _req_local = (
                None if req_idx is None else req_idx[_r0:_r1].contiguous()
            )
            paged_ext.fp8_mqa_logits_4h_paged_fused_topk_sm120(
                _q_local_c,
                prefill_kv_cache,
                w_slice[_r0:_r1].to(torch.float32).contiguous(),
                bt_c,
                row_ends[_r0:_r1].contiguous(),
                _local_topk,
                int(chunk.max_seqlen_k),
                int(topk_tokens),
                None,
                _req_local,
            )
            _deferred_ok = False
            if (
                single_full_chunk
                and (_r1 - _r0) > 0
                and ((_n0 + _n1) - (_r1 - _r0)) > 0
            ):
                _deferred_ok = _maybe_submit_flan_smqa_deferred_ag(
                    topk_indices_buffer.data_ptr(),
                    _local_topk,
                    topk_indices,
                    _r0,
                    _r1,
                    _n0,
                    _n1,
                    int(chunk.max_seqlen_k),
                )
            if not _deferred_ok:
                _ag_fused = _flan_tp2_all_gather_i32(
                    _local_topk,
                    topk_indices,
                    _n0,
                    _n1,
                    max_seqlen_k=int(chunk.max_seqlen_k),
                )
                if _ag_fused is None:
                    raise RuntimeError(
                        "FLAN TP=2 prefill paged indexer all_gather_i32 failed"
                    )
        else:
            _q_full_c = q_slice.contiguous()
            if _q_full_c.numel() > 0 and (_q_full_c.data_ptr() & 3) != 0:
                _q_full_c = _q_full_c.clone()
            if topk_indices.is_contiguous():
                paged_ext.fp8_mqa_logits_4h_paged_fused_topk_sm120(
                    _q_full_c,
                    prefill_kv_cache,
                    w_slice.to(torch.float32).contiguous(),
                    bt_c,
                    row_ends,
                    topk_indices,
                    int(chunk.max_seqlen_k),
                    int(topk_tokens),
                    None,
                    req_idx,
                )
            else:
                _tmp_topk = torch.empty(
                    (q_slice.shape[0], topk_tokens),
                    dtype=torch.int32,
                    device=q_slice.device,
                )
                paged_ext.fp8_mqa_logits_4h_paged_fused_topk_sm120(
                    _q_full_c,
                    prefill_kv_cache,
                    w_slice.to(torch.float32).contiguous(),
                    bt_c,
                    row_ends,
                    _tmp_topk,
                    int(chunk.max_seqlen_k),
                    int(topk_tokens),
                    None,
                    req_idx,
                )
                topk_indices.copy_(_tmp_topk)""",
        marker="def _run_flan_paged_prefill_chunks(",
        desc="sparse_attn_indexer: add B13-1 direct paged prefill, short-ctx bypass, and B13-2 deferred AG helpers",
    )

    # H19: Drain stale pending SMQA AG on entry + omit values_spec/scales_spec in dummy profile run (+132 MiB)
    apply_hunk(
        sai_py,
        old="""    # careful! this will be None in dummy run
    forward_context = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    fp8_dtype = current_platform.fp8_dtype()
    k_cache_prefix = _resolve_layer_name(k_cache_prefix)

    if candidate_blocks is not None:
        # Candidate blocks are request-local; the DCP-sharded logits layout
        # would need per-rank translation that is not implemented.
        assert dcp_world_size == 1, (
            "v4.1 two-level candidate filtering is not supported with DCP."
        )
        assert candidate_block_size > 0

    fused_mqa_topk = use_fused_mqa_topk(
        query_shape=q_quant.shape[1:],
        topk=topk_tokens,
        fp4_cache=use_fp4_cache,
        full_context=use_pcp or dcp_world_size == 1,
        candidate_selection=candidate_blocks is not None,
    )

    # DeepSelect ranks BF16 decode logits directly; other top-k backends and
    # the DCP merge read an FP32 copy.
    fp32_decode_logits = topk_backend != "deep_select" or dcp_world_size != 1

    decode_budget = envs.VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB * 1024 * 1024
    chunk_decode = (
        decode_budget > 0
        and current_platform.is_device_capability_family(100)
        and not use_pcp
        and dcp_world_size == 1
        and topk_backend in ("auto", "persistent")
        and topk_tokens in (512, 1024, 2048)
    )

    # assert isinstance(attn_metadata, dict)
    if not isinstance(attn_metadata, dict):
        # Reserve workspace for indexer during profiling run
        values_spec, scales_spec = _gather_workspace_shapes(
            total_seq_lens, head_dim, fp8_dtype, use_fp4_cache
        )
        profile_specs: list[tuple[tuple[int, ...], torch.dtype]] = [
            values_spec,
            scales_spec,
            ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
        ]
        if use_pcp and dcp_world_size > 1:
            # The PCP+DCP path takes an all-gather destination and a
            # de-interleaved result.
            gather_spec = _gather_workspace_shapes(
                total_seq_lens, head_dim, fp8_dtype, use_fp4_cache
            )
            profile_specs.extend(gather_spec * 2)
        current_workspace_manager().get_simultaneous(*profile_specs)""",
        new="""    # Defensively drain any stale deferred SMQA AG across ALL buffers before touching
    # topk_indices_buffer or PcieTp2Workspace (prevents cross-buffer epoch collision).
    _drain_flan_smqa_pending_ag(None)

    # careful! this will be None in dummy run
    forward_context = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    fp8_dtype = current_platform.fp8_dtype()
    k_cache_prefix = _resolve_layer_name(k_cache_prefix)

    if candidate_blocks is not None:
        # Candidate blocks are request-local; the DCP-sharded logits layout
        # would need per-rank translation that is not implemented.
        assert dcp_world_size == 1, (
            "v4.1 two-level candidate filtering is not supported with DCP."
        )
        assert candidate_block_size > 0

    fused_mqa_topk = use_fused_mqa_topk(
        query_shape=q_quant.shape[1:],
        topk=topk_tokens,
        fp4_cache=use_fp4_cache,
        full_context=use_pcp or dcp_world_size == 1,
        candidate_selection=candidate_blocks is not None,
    )

    # DeepSelect ranks BF16 decode logits directly; other top-k backends and
    # the DCP merge read an FP32 copy.
    fp32_decode_logits = topk_backend != "deep_select" or dcp_world_size != 1

    decode_budget = envs.VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB * 1024 * 1024
    chunk_decode = (
        decode_budget > 0
        and current_platform.is_device_capability_family(100)
        and not use_pcp
        and dcp_world_size == 1
        and topk_backend in ("auto", "persistent")
        and topk_tokens in (512, 1024, 2048)
    )

    # assert isinstance(attn_metadata, dict)
    if not isinstance(attn_metadata, dict):
        # Reserve workspace for indexer during profiling run.
        # Wave B13-1 direct paged prefill skips cp_gather_indexer_k_quant_cache
        # completely, saving ~132 MiB of gather workspace reservation.
        if _can_use_flan_paged_prefill_profile(
            q_quant,
            head_dim,
            topk_tokens,
            use_fp4_cache,
            logits_dtype,
            dcp_world_size,
            use_pcp,
            candidate_blocks,
        ):
            profile_specs: list[tuple[tuple[int, ...], torch.dtype]] = [
                ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
            ]
        else:
            values_spec, scales_spec = _gather_workspace_shapes(
                total_seq_lens, head_dim, fp8_dtype, use_fp4_cache
            )
            profile_specs = [
                values_spec,
                scales_spec,
                ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
            ]
            if use_pcp and dcp_world_size > 1:
                # The PCP+DCP path takes an all-gather destination and a
                # de-interleaved result.
                gather_spec = _gather_workspace_shapes(
                    total_seq_lens, head_dim, fp8_dtype, use_fp4_cache
                )
                profile_specs.extend(gather_spec * 2)
        current_workspace_manager().get_simultaneous(*profile_specs)""",
        marker="if _can_use_flan_paged_prefill_profile(",
        desc="sparse_attn_indexer: drain pending SMQA AG and omit gather workspace in B13-1 profiling run",
    )

    # H20: Live prefill direct paged FP8 4H fast path (skips workspace + cp_gather)
    apply_hunk(
        sai_py,
        old="""    if has_prefill:
        prefill_metadata = attn_metadata_narrowed.prefill
        assert prefill_metadata is not None
        prefill_chunks = prefill_metadata.chunks
        prefill_kv_cache = kv_cache
        prefill_dcp_world_size = dcp_world_size
        indices = prefill_metadata.shardq_gather_indices
        if dcp_world_size > 1 and (
            dcp_shardq := dcp_shardq_context(forward_context, k_cache_prefix)
        ):
            # A DCP ShardQ step scores its prefill tokens over a gathered copy
            # of their keys, as a non-DCP ShardQ step does: no top-k merge
            # across ranks. Its decode tokens keep the DCP decode path.
            mla_layer_name, gathered_context = dcp_shardq
            assert num_decode_tokens == gathered_context.num_decode_tokens
            prefill_kv_cache = gathered_context.gather(
                forward_context.no_compile_layers[mla_layer_name].kv_cache,
                attn_metadata[mla_layer_name].block_table,  # type: ignore[attr-defined]
                kv_cache,
                attn_metadata_narrowed.block_table,
            )
            prefill_chunks = gathered_context.indexer_chunks
            prefill_dcp_world_size = 1
            indices = gathered_context.gather_indices

        # Get the shared workspace buffers once, sized for this batch's largest""",
        new="""    _flan_paged_handled = False
    if has_prefill:
        prefill_metadata = attn_metadata_narrowed.prefill
        assert prefill_metadata is not None
        prefill_chunks = prefill_metadata.chunks
        prefill_kv_cache = kv_cache
        prefill_dcp_world_size = dcp_world_size
        indices = prefill_metadata.shardq_gather_indices
        if dcp_world_size > 1 and (
            dcp_shardq := dcp_shardq_context(forward_context, k_cache_prefix)
        ):
            # A DCP ShardQ step scores its prefill tokens over a gathered copy
            # of their keys, as a non-DCP ShardQ step does: no top-k merge
            # across ranks. Its decode tokens keep the DCP decode path.
            mla_layer_name, gathered_context = dcp_shardq
            assert num_decode_tokens == gathered_context.num_decode_tokens
            prefill_kv_cache = gathered_context.gather(
                forward_context.no_compile_layers[mla_layer_name].kv_cache,
                attn_metadata[mla_layer_name].block_table,  # type: ignore[attr-defined]
                kv_cache,
                attn_metadata_narrowed.block_table,
            )
            prefill_chunks = gathered_context.indexer_chunks
            prefill_dcp_world_size = 1
            indices = gathered_context.gather_indices

        _flan_paged_ext = (
            _get_flan_fp8_mqa_4h_paged_ext()
            if _use_flan_indexer_4h_paged_prefill()
            else None
        )
        _all_chunks_paged_eligible = (
            _flan_paged_ext is not None
            and hasattr(
                _flan_paged_ext, "fp8_mqa_logits_4h_paged_fused_topk_sm120"
            )
            and current_platform.is_cuda()
            and not use_fp4_cache
            and not mqa_logits_use_mx_scales()
            and logits_dtype == torch.float32
            and q_quant.dtype == torch.float8_e4m3fn
            and q_quant.ndim == 3
            and q_quant.shape[1] == 4
            and head_dim == 128
            and q_quant.shape[2] == 128
            and 1 <= topk_tokens <= 2048
            and indices is None
            and prefill_dcp_world_size == 1
            and not use_pcp
            and candidate_blocks is None
            and not torch.cuda.is_current_stream_capturing()
            and prefill_kv_cache.is_cuda
            and prefill_kv_cache.dtype == torch.uint8
            and (prefill_kv_cache.data_ptr() & 15) == 0
            and prefill_kv_cache.ndim in (3, 4)
            and prefill_kv_cache.shape[1] == 64
            and _is_valid_flan_4h_kv_cache(prefill_kv_cache)
            and all(
                c.pcp_deinterleave_idx is None
                and (
                    c.num_reqs == 1
                    or getattr(c, "query_req_idx", None) is not None
                )
                for c in prefill_chunks
            )
        )
        if _all_chunks_paged_eligible:
            _run_flan_paged_prefill_chunks(
                prefill_chunks=prefill_chunks,
                prefill_kv_cache=prefill_kv_cache,
                prefill_q=q_quant,
                prefill_weights=weights,
                topk_indices_buffer=topk_indices_buffer,
                topk_tokens=topk_tokens,
                num_tokens=num_tokens,
                has_decode=has_decode,
                paged_ext=_flan_paged_ext,
            )
            _flan_paged_handled = True

    if has_prefill and not _flan_paged_handled:
        # Get the shared workspace buffers once, sized for this batch's largest""",
        marker="_all_chunks_paged_eligible =",
        desc="sparse_attn_indexer: dispatch zero-gather direct paged FP8 4H prefill",
    )

    # H21: Wire deferred SMQA AG into Wave B12 fallback fused TP2-sharded prefill path
    apply_hunk(
        sai_py,
        old="""                    _flan_4h_ext.fp8_mqa_logits_4h_fused_topk_prefill_sm120(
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
                        max_seqlen_k=int(chunk.max_seqlen_k),
                    )
                    if _ag_fused is None:
                        raise RuntimeError(
                            "FLAN TP=2 prefill fused indexer all_gather_i32 failed"
                        )""",
        new="""                    _flan_4h_ext.fp8_mqa_logits_4h_fused_topk_prefill_sm120(
                        _q_local_c,
                        k_quant_c,
                        k_scale_f32,
                        w_slice[_r0:_r1].to(torch.float32).contiguous(),
                        cu_seqlen_ks[_r0:_r1].contiguous(),
                        cu_seqlen_ke[_r0:_r1].contiguous(),
                        _local_topk,
                        topk_tokens,
                    )
                    _deferred_ok = False
                    if (
                        not has_decode
                        and len(prefill_chunks) == 1
                        and chunk.token_start == 0
                        and chunk.token_end == num_tokens
                        and (_r1 - _r0) > 0
                        and ((_n0 + _n1) - (_r1 - _r0)) > 0
                    ):
                        _deferred_ok = _maybe_submit_flan_smqa_deferred_ag(
                            topk_indices_buffer.data_ptr(),
                            _local_topk,
                            topk_indices,
                            _r0,
                            _r1,
                            _n0,
                            _n1,
                            int(chunk.max_seqlen_k),
                        )
                    if not _deferred_ok:
                        _ag_fused = _flan_tp2_all_gather_i32(
                            _local_topk,
                            topk_indices,
                            _n0,
                            _n1,
                            max_seqlen_k=int(chunk.max_seqlen_k),
                        )
                        if _ag_fused is None:
                            raise RuntimeError(
                                "FLAN TP=2 prefill fused indexer all_gather_i32 failed"
                            )""",
        marker='_deferred_ok = _maybe_submit_flan_smqa_deferred_ag(\n                            topk_indices_buffer.data_ptr(),',
        desc="sparse_attn_indexer: wire deferred SMQA AG into Wave B12 fallback fused prefill path",
    )

    # H22: Decode short-context bypass (L <= topk_tokens)
    apply_hunk(
        sai_py,
        old="""                    _flan_apply_mtp_reuse_draft_topk(
                        _step0_buf,
                        _draft_step_t,
                        seq_lens.view(-1),
                        topk_indices_buffer[:num_padded_tokens, :topk_tokens],
                        num_padded_tokens,
                        topk_tokens,
                    )
                    return topk_indices_buffer
        if chunk_decode:""",
        new="""                    _flan_apply_mtp_reuse_draft_topk(
                        _step0_buf,
                        _draft_step_t,
                        seq_lens.view(-1),
                        topk_indices_buffer[:num_padded_tokens, :topk_tokens],
                        num_padded_tokens,
                        topk_tokens,
                    )
                    return topk_indices_buffer
        # Wave B13-1: Short-context decode bypass (L <= topk_tokens) — zero FP8
        # scoring, zero TP=2 all_gather.
        if (
            _use_flan_indexer_short_ctx_bypass()
            and not torch.cuda.is_current_stream_capturing()
            and not has_prefill
            and dcp_world_size == 1
            and not use_pcp
            and candidate_blocks is None
            and decode_metadata.global_seq_lens is None
            and decode_metadata.indices is None
            and not needs_padded_path
            and num_decode_tokens > 0
            and 1 <= next_n <= 4
            and 1 <= topk_tokens <= 2048
            and seq_lens.is_cuda
            and seq_lens.dtype == torch.int32
            and seq_lens.shape[0] == batch_size
            and (seq_lens.dim() == 1 or seq_lens.shape[1] == next_n)
            and int(attn_metadata_narrowed.max_seq_len) <= topk_tokens
            and topk_indices_buffer.shape[0] >= num_padded_tokens
            and topk_indices_buffer.shape[1] >= topk_tokens
            and topk_indices_buffer[:num_padded_tokens, :topk_tokens].is_contiguous()
            and (_flan_paged_dec_ext := _get_flan_fp8_mqa_4h_paged_ext())
            is not None
            and hasattr(_flan_paged_dec_ext, "fp8_mqa_short_ctx_topk_sm120")
        ):
            _flan_paged_dec_ext.fp8_mqa_short_ctx_topk_sm120(
                seq_lens.contiguous(),
                topk_indices_buffer[:num_padded_tokens, :topk_tokens],
                int(next_n),
                int(topk_tokens),
                None,
                int(attn_metadata_narrowed.max_seq_len),
            )
            return topk_indices_buffer
        if chunk_decode:""",
        marker="_flan_paged_dec_ext.fp8_mqa_short_ctx_topk_sm120(",
        desc="sparse_attn_indexer: add L <= topk short-context decode bypass",
    )

    # =========================================================================
    # Target 4: models/mistral/mistral_large5/nvidia/sparse_mqa.py (3 hunks)
    # =========================================================================
    smqa_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/sparse_mqa.py"
    )
    touched.append(smqa_py)

    # H23: Import flan_smqa_pop_pending_ag & use_smqa_indexer_before_qkv
    apply_hunk(
        smqa_py,
        old="""from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
    forward_nvfp4_compacted_prefill,
    nvfp4_prefill_compact_min_subchunk,
    nvfp4_prefill_compact_min_tokens,
    use_nvfp4_kv,
    use_nvfp4_prefill_compact,
)""",
        new="""from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
    flan_smqa_pop_pending_ag,
    forward_nvfp4_compacted_prefill,
    nvfp4_prefill_compact_min_subchunk,
    nvfp4_prefill_compact_min_tokens,
    use_nvfp4_kv,
    use_nvfp4_prefill_compact,
    use_smqa_indexer_before_qkv,
)""",
        marker="flan_smqa_pop_pending_ag,",
        desc="sparse_mqa: import flan_smqa_pop_pending_ag and use_smqa_indexer_before_qkv",
    )

    # H24: Overlapped local-shard -> wait -> peer-shard execution in SparseMQAImpl.forward
    apply_hunk(
        smqa_py,
        old="""        num_tokens = attn_metadata.num_actual_tokens
        query, output = query[:num_tokens], output[:num_tokens]
        topk_indices = cast("Any", layer).topk_indices_buffer[:num_tokens]
        page_size = kv_cache.shape[2]
        rows, block_stride_rows = flat_kv_row_view(kv_cache[:, 0], page_size)
        if self.dcp_world_size > 1:""",
        new="""        num_tokens = attn_metadata.num_actual_tokens
        query, output = query[:num_tokens], output[:num_tokens]
        topk_indices_buf = cast("Any", layer).topk_indices_buffer
        topk_indices = topk_indices_buf[:num_tokens]
        page_size = kv_cache.shape[2]
        rows, block_stride_rows = flat_kv_row_view(kv_cache[:, 0], page_size)
        pending_ag = flan_smqa_pop_pending_ag(topk_indices_buf.data_ptr())
        if pending_ag is not None:
            waited = False
            try:
                prefill = attn_metadata.prefill
                _raw_dec = getattr(attn_metadata, "num_decode_tokens", None)
                _dec_end = (
                    num_tokens
                    if _raw_dec is None
                    else max(0, min(int(_raw_dec), num_tokens))
                )
                _pf_n = num_tokens - _dec_end
                _would_compact = (
                    self.is_fp8
                    and use_nvfp4_kv()
                    and use_nvfp4_prefill_compact()
                    and _pf_n >= nvfp4_prefill_compact_min_tokens()
                    and not torch.cuda.is_current_stream_capturing()
                )
                if (
                    self.dcp_world_size == 1
                    and prefill is None
                    and pending_ag["total_tokens"] == num_tokens
                    and pending_ag["topk_tokens"] == topk_indices.shape[1]
                    and not torch.cuda.is_current_stream_capturing()
                    and not _would_compact
                ):
                    kv = rows.unsqueeze(1)
                    r0 = int(pending_ag["r0"])  # type: ignore[arg-type]
                    r1 = int(pending_ag["r1"])  # type: ignore[arg-type]
                    loc = slice(r0, r1)
                    loc_global, loc_vc = triton_convert_req_index_to_global_index(
                        attn_metadata.token_to_req[loc],
                        attn_metadata.block_table,
                        pending_ag["local_topk"],
                        BLOCK_SIZE=page_size,
                        BLOCK_STRIDE_ROWS=block_stride_rows,
                        NUM_TOPK_TOKENS=topk_indices.shape[1],
                        HAS_PREFILL_WORKSPACE=False,
                        return_valid_counts=True,
                    )
                    self.kernel(
                        query[loc],
                        kv,
                        loc_global.unsqueeze(1),
                        self.scale,
                        None,
                        loc_vc,
                        output[loc],
                    )
                    torch.cuda.current_stream().wait_event(pending_ag["done_ev"])
                    waited = True
                    p0, p1 = (r1, num_tokens) if r0 == 0 else (0, r0)
                    peer = slice(p0, p1)
                    peer_global, peer_vc = triton_convert_req_index_to_global_index(
                        attn_metadata.token_to_req[peer],
                        attn_metadata.block_table,
                        topk_indices[peer],
                        BLOCK_SIZE=page_size,
                        BLOCK_STRIDE_ROWS=block_stride_rows,
                        NUM_TOPK_TOKENS=topk_indices.shape[1],
                        HAS_PREFILL_WORKSPACE=False,
                        return_valid_counts=True,
                    )
                    self.kernel(
                        query[peer],
                        kv,
                        peer_global.unsqueeze(1),
                        self.scale,
                        None,
                        peer_vc,
                        output[peer],
                    )
                    return output
                torch.cuda.current_stream().wait_event(pending_ag["done_ev"])
                waited = True
            finally:
                if not waited:
                    torch.cuda.current_stream().wait_event(pending_ag["done_ev"])
        if self.dcp_world_size > 1:""",
        marker='pending_ag = flan_smqa_pop_pending_ag(topk_indices_buf.data_ptr())',
        desc="sparse_mqa: overlap local-shard Sparse-MQA with deferred TP=2 indexer AG",
    )

    # H25: Run self.indexer before self.qkv_proj in MistralSparseMQAAttention (Dynamo-safe)
    apply_hunk(
        smqa_py,
        old="""        self.attn.register_buffer(
            "topk_indices_buffer", topk_indices_buffer, persistent=False
        )

    def forward_pre_oproj(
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
        return self.attn(query, key, value)""",
        new="""        self.attn.register_buffer(
            "topk_indices_buffer", topk_indices_buffer, persistent=False
        )
        self._indexer_before_qkv = use_smqa_indexer_before_qkv()

    def forward_pre_oproj(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
        normed_hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        \"\"\"Run Sparse-MQA up to right before `o_proj` so the decoder block tail
        can microbatch `o_proj`.\"\"\"
        if self.indexer is not None and self._indexer_before_qkv:
            indexer_input = (
                normed_hidden_states
                if normed_hidden_states is not None
                else hidden_states
            )
            assert isinstance(indexer_input, torch.Tensor)
            self.indexer(indexer_input)
            qkv, _ = self.qkv_proj(hidden_states)
            query, key, value = qkv.split(
                [self.q_size, self.kv_size, self.v_size], dim=-1
            )
            return self.attn(query, key, value)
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
        return self.attn(query, key, value)""",
        marker="self._indexer_before_qkv = use_smqa_indexer_before_qkv()",
        desc="sparse_mqa: run self.indexer before self.qkv_proj when FLAN_ML5_SMQA_INDEXER_BEFORE_QKV=1",
    )

    # =========================================================================
    # Target 5: model_executor/layers/vocab_parallel_embedding.py (1 hunk)
    # =========================================================================
    vpe_py = _resolve_vllm_file(
        vllm_root, "model_executor/layers/vocab_parallel_embedding.py"
    )
    touched.append(vpe_py)

    # H26: Skip TP mask + all-reduce when _flan_cpu_embed_replicated is True
    apply_hunk(
        vpe_py,
        old="""    def forward(self, input_):
        \"\"\"Look up IDs, optionally reducing contributions from vocabulary shards.\"\"\"
        if self.tp_size == 1:
            return self.quant_method.embedding(self, input_.long())""",
        new="""    def forward(self, input_):
        \"\"\"Look up IDs, optionally reducing contributions from vocabulary shards.\"\"\"
        if self.tp_size == 1 or getattr(self, "_flan_cpu_embed_replicated", False):
            return self.quant_method.embedding(self, input_.long())""",
        marker='getattr(self, "_flan_cpu_embed_replicated", False)',
        desc="vocab_parallel_embedding: bypass TP mask+AR when _flan_cpu_embed_replicated is True",
    )

    # =========================================================================
    # Target 6: models/mistral/mistral_large5/nvidia/routed_moe_overlap.py (2 hunks)
    # =========================================================================
    overlap_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/routed_moe_overlap.py"
    )
    touched.append(overlap_py)

    # H27: Enable flan_fitq2_v3_f32_out_scope(True) in RoutedMoEOverlap._launch
    apply_hunk(
        overlap_py,
        old="""    def _launch(
        self,
        shortcut: torch.Tensor,
        side_prologue: bool,
        side_epilogue: bool,
    ) -> None:
        prologue_inputs: tuple[torch.Tensor, ...]
        if self.routed is not None:
            assert not side_prologue, f"{self.name}: fork_routed runs the prologue"
            routed_input, router_logits = prologue_inputs = self.routed
            self.routed = None
        elif side_prologue:
            prologue_inputs = (shortcut,)
        else:
            routed_input, router_logits = self.prologue(shortcut, self.quantized)
            prologue_inputs = (routed_input, router_logits)
        _max_overlap = int(os.getenv("FLAN_ML5_MOE_OVERLAP_MAX_TOKENS", "64"))
        _prefill_overlap = os.getenv("FLAN_ML5_PREFILL_MOE_OVERLAP", "0") == "1"
        if (
            isinstance(self.runner._quant_method, _FLAN_FITQ_EXPERTS)
            and (
                (
                    not _prefill_overlap
                    and not torch.cuda.is_current_stream_capturing()
                    and shortcut.shape[0] > 128
                )
                or (_captures_whole_forward() and shortcut.shape[0] > _max_overlap)
            )
        ):
            assert not side_prologue and not side_epilogue
            try:
                from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                    flan_fitq2_side_stream_scope,
                )
            except ImportError:
                flan_fitq2_side_stream_scope = None
            if flan_fitq2_side_stream_scope is not None:
                with flan_fitq2_side_stream_scope(False):
                    self.pending = self.runner(routed_input, router_logits)
            else:
                self.pending = self.runner(routed_input, router_logits)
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
                    self.pending = self.runner(routed_input, router_logits)""",
        new="""    def _launch(
        self,
        shortcut: torch.Tensor,
        side_prologue: bool,
        side_epilogue: bool,
    ) -> None:
        from_fork_routed = self.routed is not None
        prologue_inputs: tuple[torch.Tensor, ...]
        if self.routed is not None:
            assert not side_prologue, f"{self.name}: fork_routed runs the prologue"
            routed_input, router_logits = prologue_inputs = self.routed
            self.routed = None
        elif side_prologue:
            prologue_inputs = (shortcut,)
        else:
            routed_input, router_logits = self.prologue(shortcut, self.quantized)
            prologue_inputs = (routed_input, router_logits)

        _use_fitq2_f32_out = False
        _flan_f32_scope = None
        if (
            not from_fork_routed
            and os.environ.get("FLAN_ML5_FITQ2_V3_FP32_OUT", "1") == "1"
            and isinstance(self.runner._quant_method, _FLAN_FITQ_EXPERTS)
            and 0 < int(shortcut.shape[0]) <= 64
            and not self.runner.moe_config.moe_parallel_config.is_sequence_parallel
            and getattr(self.runner.moe_config, "skip_final_all_reduce", True)
        ):
            try:
                from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                    flan_fitq2_v3_f32_out_scope,
                    use_pcie_fused_routed_ar_norm,
                )

                if use_pcie_fused_routed_ar_norm():
                    _use_fitq2_f32_out = True
                    _flan_f32_scope = flan_fitq2_v3_f32_out_scope
            except ImportError:
                pass

        _max_overlap = int(os.getenv("FLAN_ML5_MOE_OVERLAP_MAX_TOKENS", "64"))
        _prefill_overlap = os.getenv("FLAN_ML5_PREFILL_MOE_OVERLAP", "0") == "1"
        if (
            isinstance(self.runner._quant_method, _FLAN_FITQ_EXPERTS)
            and (
                (
                    not _prefill_overlap
                    and not torch.cuda.is_current_stream_capturing()
                    and shortcut.shape[0] > 128
                )
                or (_captures_whole_forward() and shortcut.shape[0] > _max_overlap)
            )
        ):
            assert not side_prologue and not side_epilogue
            try:
                from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                    flan_fitq2_side_stream_scope,
                )
            except ImportError:
                flan_fitq2_side_stream_scope = None
            if flan_fitq2_side_stream_scope is not None:
                with flan_fitq2_side_stream_scope(False):
                    if _use_fitq2_f32_out and _flan_f32_scope is not None:
                        with _flan_f32_scope(True):
                            self.pending = self.runner(routed_input, router_logits)
                    else:
                        self.pending = self.runner(routed_input, router_logits)
            elif _use_fitq2_f32_out and _flan_f32_scope is not None:
                with _flan_f32_scope(True):
                    self.pending = self.runner(routed_input, router_logits)
            else:
                self.pending = self.runner(routed_input, router_logits)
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
                        if _use_fitq2_f32_out and _flan_f32_scope is not None:
                            with _flan_f32_scope(True):
                                self.pending = self.runner(
                                    routed_input, router_logits
                                )
                        else:
                            self.pending = self.runner(routed_input, router_logits)
                elif _use_fitq2_f32_out and _flan_f32_scope is not None:
                    with _flan_f32_scope(True):
                        self.pending = self.runner(routed_input, router_logits)
                else:
                    self.pending = self.runner(routed_input, router_logits)""",
        marker="flan_fitq2_v3_f32_out_scope,",
        desc="routed_moe_overlap: enable FITQ2 v3 direct FP32 output scope in _launch",
    )

    # H28: Guard _mistral_large5_routed_moe_join dtype parity with fake impl
    apply_hunk(
        overlap_py,
        old="""    return _get_overlap(layer_name).join()


def _mistral_large5_routed_moe_join_fake(""",
        new="""    out = _get_overlap(layer_name).join()
    return out if out.dtype == shortcut.dtype else out.to(shortcut.dtype)


def _mistral_large5_routed_moe_join_fake(""",
        marker="return out if out.dtype == shortcut.dtype else out.to(shortcut.dtype)",
        desc="routed_moe_overlap: ensure _mistral_large5_routed_moe_join matches fake impl dtype",
    )

    # =========================================================================
    # Target 7: models/mistral/mistral_large5/nvidia/moe.py (1 hunk)
    # =========================================================================
    moe_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/moe.py"
    )
    touched.append(moe_py)

    # H29: Cast FP32 routed_output to BF16 on ar_rmsnorm fallback and reduced=True
    apply_hunk(
        moe_py,
        old="""                    if fused is not None:
                        routed_output, _ = self.routed_expert_up_proj(fused)
                        return routed_output
            routed_output = tensor_model_parallel_all_reduce(routed_output)
        routed_output = self.routed_expert_norm(routed_output)""",
        new="""                    if fused is not None:
                        routed_output, _ = self.routed_expert_up_proj(fused)
                        return routed_output
            if routed_output.dtype != torch.bfloat16:
                routed_output = routed_output.to(torch.bfloat16)
            routed_output = tensor_model_parallel_all_reduce(routed_output)
        elif routed_output.dtype != torch.bfloat16:
            routed_output = routed_output.to(torch.bfloat16)
        routed_output = self.routed_expert_norm(routed_output)""",
        marker="elif routed_output.dtype != torch.bfloat16:",
        desc="moe: cast FP32 routed_output to BF16 on fallback and reduced=True in routed_epilogue",
    )

    # =========================================================================
    # Target 8: models/mistral/mistral_large5/nvidia/mtp.py (4 hunks)
    # =========================================================================
    mtp_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/mtp.py"
    )
    touched.append(mtp_py)

    # H30: Import get_forward_context & LayerNameType/_encode_layer_name/_resolve_layer_name
    apply_hunk(
        mtp_py,
        old="""from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op""",
        new="""from vllm.forward_context import get_forward_context
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)""",
        marker="_resolve_layer_name,",
        desc="mtp: import forward_context and layer-name helpers",
    )

    # H31: Register Dynamo-safe mistral_large5_mtp_routed_moe_ar_norm custom op
    apply_hunk(
        mtp_py,
        old="""direct_register_custom_op(
    op_name="mistral_large5_mtp_ar_add_rmsnorm",
    op_func=_mistral_large5_mtp_ar_add_rmsnorm,
    fake_impl=_mistral_large5_mtp_ar_add_rmsnorm_fake,
)""",
        new="""direct_register_custom_op(
    op_name="mistral_large5_mtp_ar_add_rmsnorm",
    op_func=_mistral_large5_mtp_ar_add_rmsnorm,
    fake_impl=_mistral_large5_mtp_ar_add_rmsnorm_fake,
)


def _mistral_large5_mtp_routed_moe_ar_norm_fake(
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    layer_name: LayerNameType,
) -> torch.Tensor:
    del router_logits, eps, layer_name
    return torch.empty(
        routed_input.shape,
        dtype=norm_weight.dtype,
        device=routed_input.device,
    )


def _mistral_large5_mtp_routed_moe_ar_norm(
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    layer_name: LayerNameType,
) -> torch.Tensor:
    \"\"\"Dynamo-safe Wave B13 MTP routed MoE: FITQ2 v3 direct FP32 -> fused TP=2
    PCIe `ar_f32_to_bf16_rmsnorm` for decode (`0 < M <= 64`), with exact BF16
    all-reduce + RMSNorm fallback for prefill (`M > 64`) or ineligible.\"\"\"
    moe = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    if (
        routed_input.is_cuda
        and routed_input.ndim == 2
        and 0 < int(routed_input.shape[0]) <= 64
    ):
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            flan_fitq2_v3_f32_out_scope,
            flan_pcie_tp2_ar_rmsnorm,
            use_pcie_fused_routed_ar_norm,
        )

        if use_pcie_fused_routed_ar_norm():
            with flan_fitq2_v3_f32_out_scope(True):
                raw = moe.experts(routed_input, router_logits)
            normed = flan_pcie_tp2_ar_rmsnorm(raw, norm_weight, float(eps))
            if normed is not None:
                return normed
            if raw.dtype != torch.bfloat16:
                raw = raw.to(torch.bfloat16)
            raw = tensor_model_parallel_all_reduce(raw)
            return moe.routed_expert_norm(raw)
    raw = moe.experts(routed_input, router_logits)
    if raw.dtype != torch.bfloat16:
        raw = raw.to(torch.bfloat16)
    raw = tensor_model_parallel_all_reduce(raw)
    return moe.routed_expert_norm(raw)


direct_register_custom_op(
    op_name="mistral_large5_mtp_routed_moe_ar_norm",
    op_func=_mistral_large5_mtp_routed_moe_ar_norm,
    fake_impl=_mistral_large5_mtp_routed_moe_ar_norm_fake,
)""",
        marker='op_name="mistral_large5_mtp_routed_moe_ar_norm",',
        desc="mtp: register Dynamo-safe mistral_large5_mtp_routed_moe_ar_norm custom op",
    )

    # H32: Wire fuse_mtp_moe_ar & static_forward_context registration in MistralLarge5MTPDecoderLayer.__init__
    apply_hunk(
        mtp_py,
        old="""        self.fuse_mtp_ar = bool(fuse_mtp_ar)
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
            )""",
        new="""        self.fuse_mtp_ar = bool(fuse_mtp_ar)
        self.fuse_mtp_moe_ar = bool(
            fuse_mtp_ar
            and is_moe
            and os.environ.get("FLAN_ML5_MTP_FUSE_MOE_AR", "1") == "1"
        )
        self.fuse_mlp_ar = bool(
            (fuse_mtp_ar and not is_moe) or self.fuse_mtp_moe_ar
        )
        self._mtp_routed_moe_name: LayerNameType | None = None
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
                reduce_results=not self.fuse_mtp_moe_ar,
                has_shortcut=self.has_shortcut,
                uses_wide_residual=False,
            )
            if self.fuse_mtp_moe_ar:
                try:
                    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                        FlanFitq2MoEMethod,
                    )

                    qm = getattr(self.mlp.experts, "_quant_method", None)
                    if qm is None:
                        qm = getattr(self.mlp.experts, "quant_method", None)
                    compilation_config = getattr(
                        vllm_config, "compilation_config", None
                    )
                    if (
                        isinstance(qm, FlanFitq2MoEMethod)
                        and compilation_config is not None
                    ):
                        moe_cfg = getattr(self.mlp.experts, "moe_config", None)
                        if moe_cfg is not None:
                            moe_cfg.skip_final_all_reduce = True
                            reg_name = f"{prefix}.mtp_routed_moe"
                            if reg_name in compilation_config.static_forward_context:
                                raise ValueError(
                                    f"Duplicate layer name: {reg_name}"
                                )
                            compilation_config.static_forward_context[reg_name] = (
                                self.mlp
                            )
                            self._mtp_routed_moe_name = _encode_layer_name(
                                reg_name
                            )
                except ImportError:
                    pass""",
        marker="self.fuse_mtp_moe_ar = bool(",
        desc="mtp: wire fuse_mtp_moe_ar, unreduced shared_experts, and FITQ2 routed registration",
    )

    # H33: Route MTP MoE forward through mistral_large5_mtp_routed_moe_ar_norm + return (shared_out, residual + routed_out)
    apply_hunk(
        mtp_py,
        old="""        if isinstance(self.mlp, MistralLatentMoE):
            if self.has_shortcut:
                assert shortcut_in is not None and self.mlp.shortcut_norm is not None
                routed_in = self.mlp.shortcut_norm(shortcut_in)
            else:
                routed_in = normed_ffn
            routed_out, shared_out = self.mlp(normed_ffn, routed_in, routed_in)
            ffn_out = routed_out + shared_out
        else:
            ffn_out = self.mlp(normed_ffn)
        return ffn_out, residual""",
        new="""        if isinstance(self.mlp, MistralLatentMoE):
            if self.has_shortcut:
                assert shortcut_in is not None and self.mlp.shortcut_norm is not None
                routed_in = self.mlp.shortcut_norm(shortcut_in)
            else:
                routed_in = normed_ffn
            if self.fuse_mtp_moe_ar:
                if self._mtp_routed_moe_name is not None:
                    router_logits = self.mlp._flan_compute_router(routed_in)
                    routed_input, _ = self.mlp.routed_expert_down_proj(routed_in)
                    routed_normed = (
                        torch.ops.vllm.mistral_large5_mtp_routed_moe_ar_norm(
                            routed_input,
                            router_logits,
                            self.mlp.routed_expert_norm.weight,
                            self.mlp.routed_expert_norm.variance_epsilon,
                            self._mtp_routed_moe_name,
                        )
                    )
                    routed_out, _ = self.mlp.routed_expert_up_proj(routed_normed)
                    shared_out = self.mlp.shared_experts(normed_ffn)
                else:
                    routed_out, shared_out = self.mlp(
                        normed_ffn, routed_in, routed_in
                    )
                residual = residual + routed_out
                return shared_out, residual
            routed_out, shared_out = self.mlp(normed_ffn, routed_in, routed_in)
            ffn_out = routed_out + shared_out
        else:
            ffn_out = self.mlp(normed_ffn)
        return ffn_out, residual""",
        marker="torch.ops.vllm.mistral_large5_mtp_routed_moe_ar_norm(",
        desc="mtp: fuse MTP MoE routed AR+RMSNorm and shared AR+Add+RMSNorm in forward",
    )

    # =========================================================================
    # Target 9: models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py (7 hunks)
    # =========================================================================
    ar_wide_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py"
    )
    touched.append(ar_wide_py)

    # H34: Import MXFP8 epilogue peer-store helpers from flan_ml5_1m
    apply_hunk(
        ar_wide_py,
        old="""from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
    _PCIE_BULK_STATE,
    flan_pcie_tp2_all_reduce_wide_dma_finish,
    flan_pcie_tp2_all_reduce_wide_dma_submit,
    flan_pcie_tp2_all_reduce_wide_write_read_rms_norm,
    flan_pcie_tp2_can_pingpong_split,
    use_pcie_async_prefill_dma,
    use_pcie_fused_ar_wide_residual,
    use_pcie_prefill_pingpong,
    warmup_pcie_fused_ar_wide_residual,
)""",
        new="""from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
    _PCIE_BULK_STATE,
    flan_mxfp8_epilogue_peer_store_scope,
    flan_pcie_tp2_all_reduce_wide_dma_finish,
    flan_pcie_tp2_all_reduce_wide_dma_submit,
    flan_pcie_tp2_all_reduce_wide_write_read_rms_norm,
    flan_pcie_tp2_can_pingpong_split,
    flan_pcie_tp2_get_epilogue_peer_store_handles,
    use_pcie_async_prefill_dma,
    use_pcie_fused_ar_wide_residual,
    use_pcie_prefill_pingpong,
    warmup_pcie_fused_ar_wide_residual,
)""",
        marker="flan_pcie_tp2_get_epilogue_peer_store_handles,",
        desc="all_reduce_wide_residual: import MXFP8 epilogue peer-store helpers",
    )

    # H35: Add fail-closed pre_staged_peer: bool = False to _fused_allreduce_wide_write_read_rms_norm
    apply_hunk(
        ar_wide_py,
        old="""def _fused_allreduce_wide_write_read_rms_norm(
    streams: torch.Tensor,
    update: torch.Tensor | None,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor | None,
    retention_logit: torch.Tensor | None,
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
) -> _Outputs:""",
        new="""def _fused_allreduce_wide_write_read_rms_norm(
    streams: torch.Tensor,
    update: torch.Tensor | None,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor | None,
    retention_logit: torch.Tensor | None,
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
    pre_staged_peer: bool = False,
) -> _Outputs:""",
        marker="    quantize2: bool,\n    pre_staged_peer: bool = False,\n) -> _Outputs:",
        desc="all_reduce_wide_residual: add pre_staged_peer kwarg to _fused_allreduce_wide_write_read_rms_norm",
    )

    # H36: Forward pre_staged_peer + fail-closed RuntimeError + add _can_arm_wide_peer_store
    apply_hunk(
        ar_wide_py,
        old="""    if op is not None and num_tokens <= op.capacity:""",
        new="""    if op is not None and num_tokens <= op.capacity and not pre_staged_peer:""",
        marker="if op is not None and num_tokens <= op.capacity and not pre_staged_peer:",
        desc="all_reduce_wide_residual: bypass CuTe DSL op when pre_staged_peer=True",
    )

    apply_hunk(
        ar_wide_py,
        old="""            out2=out2 if (read2 and store_normed2) else None,
            q2=q2 if (read2 and quantize2) else None,
            scales2=scales2 if (read2 and quantize2) else None,
        ):
            return outputs

    reduced = (""",
        new="""            out2=out2 if (read2 and store_normed2) else None,
            q2=q2 if (read2 and quantize2) else None,
            scales2=scales2 if (read2 and quantize2) else None,
            pre_staged_peer=pre_staged_peer,
        ):
            return outputs

    if pre_staged_peer:
        raise RuntimeError(
            "pre_staged_peer=True could not be consumed by PcieTp2Workspace"
        )

    reduced = (""",
        marker='            pre_staged_peer=pre_staged_peer,\n        ):\n            return outputs\n\n    if pre_staged_peer:',
        desc="all_reduce_wide_residual: forward pre_staged_peer and fail-closed on unconsumed epoch",
    )

    # H37: Add _can_arm_wide_peer_store and arm Track 4 peer store on Case B o_proj & dense mlp.w2
    apply_hunk(
        ar_wide_py,
        old="""    # --- Case B: Exact Wave B11 single-batch / decode CUDA-graph path ---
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
    )""",
        new="""    # --- Case B: Single-batch / decode CUDA-graph path (+ Wave B13 Track 4 peer store) ---
    from vllm.models.mistral.mistral_large5.nvidia.moe import MistralLatentMoE

    overlap = getattr(layer, "routed_moe_overlap", None)
    mlp = layer.mlp  # type: ignore[attr-defined]
    num_tokens = int(streams.shape[0])
    hidden_size = int(ffn_norm_w.shape[0])
    oproj_pre_staged = False
    oproj_handles = (
        _can_arm_wide_peer_store(
            streams=streams,
            write_logit=w_attn_write,
            retention_logit=w_attn_ret,
            read_logit1=ffn_read_logit,
            weight1=ffn_norm_w,
            read_logit2=None,
            weight2=None,
            quantize1=ffn_quantize,
            quantize2=False,
        )
        if (
            (overlap is None or not overlap.deferred)
            and not getattr(
                getattr(getattr(layer, "self_attn", None), "o_proj", None),
                "reduce_results",
                True,
            )
        )
        else None
    )
    if oproj_handles is not None:
        with flan_mxfp8_epilogue_peer_store_scope(
            oproj_handles, num_tokens, hidden_size
        ) as _oproj_peer_written:
            mixer_out = _run_mixer_oproj(layer, attn_out, norm_gate)
        oproj_pre_staged = bool(_oproj_peer_written[0])
    else:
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
            pre_staged_peer=oproj_pre_staged,
        )
    )""",
        marker="oproj_handles = (",
        desc="all_reduce_wide_residual: arm Track 4 epilogue peer store on Case B o_proj -> wide_norm",
    )

    apply_hunk(
        ar_wide_py,
        old="""    dense_update = mlp(ffn_input)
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
    )""",
        new="""    dense_pre_staged = False
    dense_handles = (
        _can_arm_wide_peer_store(
            streams=mid_streams,
            write_logit=w_ffn_write,
            retention_logit=w_ffn_ret,
            read_logit1=next_read_logit1,
            weight1=next_w1,
            read_logit2=next_read_logit2,
            weight2=next_w2,
            quantize1=next_quant1,
            quantize2=next_quant2,
        )
        if (
            hasattr(mlp, "w1")
            and hasattr(mlp, "w2")
            and hasattr(mlp, "clamp_scale")
            and not getattr(mlp.w2, "reduce_results", True)
            and hasattr(torch.ops.vllm, "mistral_large5_clamped_relu2")
        )
        else None
    )
    if dense_handles is not None:
        from vllm.models.mistral.mistral_large5.nvidia.sp_residual import (
            call_row_parallel,
        )

        x_mid, _ = mlp.w1(ffn_input)
        x_mid = torch.ops.vllm.mistral_large5_clamped_relu2(x_mid, mlp.clamp_scale)
        with flan_mxfp8_epilogue_peer_store_scope(
            dense_handles, int(mid_streams.shape[0]), int(next_w1.shape[0])
        ) as _dense_peer_written:
            dense_update, _ = call_row_parallel(mlp.w2, x_mid)
        dense_pre_staged = bool(_dense_peer_written[0])
    else:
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
        pre_staged_peer=dense_pre_staged,
    )""",
        marker="dense_handles = (",
        desc="all_reduce_wide_residual: arm Track 4 epilogue peer store on Case B dense mlp.w2 -> wide_norm",
    )

    apply_hunk(
        ar_wide_py,
        old="""def _run_mixer_oproj(
    layer: object,
    attn_out: torch.Tensor,
    norm_gate: torch.Tensor | None,
) -> torch.Tensor:""",
        new="""def _can_arm_wide_peer_store(
    *,
    streams: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    read_logit1: torch.Tensor,
    weight1: torch.Tensor,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    quantize1: bool,
    quantize2: bool,
) -> tuple[int, int, int, int, int, int] | None:
    \"\"\"Strict pre-check mirroring EVERY guard of `_fused_allreduce_wide_write_read_rms_norm`
    and `flan_pcie_tp2_all_reduce_wide_write_read_rms_norm` before arming Wave B13
    Track 4 MXFP8 epilogue direct peer store.\"\"\"
    if envs.VLLM_BATCH_INVARIANT:
        return None
    if os.getenv("VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL") == "0":
        return None
    if not use_pcie_fused_ar_wide_residual():
        return None
    if not (
        model_parallel_is_initialized()
        and get_tp_group().world_size == 2
        and get_dcp_world_size_and_rank()[0] == 1
    ):
        return None
    if (
        not streams.is_cuda
        or streams.ndim != 2
        or not streams.is_contiguous()
        or streams.dtype not in (torch.float32, torch.bfloat16)
        or not weight1.is_cuda
        or weight1.ndim != 1
        or weight1.dtype != torch.bfloat16
        or weight1.device != streams.device
    ):
        return None
    num_tokens, width = int(streams.shape[0]), int(streams.shape[1])
    hidden_size = int(weight1.shape[0])
    if (
        num_tokens <= 0
        or hidden_size <= 0
        or (hidden_size % 256) != 0
        or not (256 <= hidden_size <= 4096)
        or width <= 0
        or (width % hidden_size) != 0
    ):
        return None
    num_streams = width // hidden_size
    if not (1 <= num_streams <= 8):
        return None
    dev = streams.device
    for logit in (write_logit, retention_logit, read_logit1):
        if (
            not logit.is_cuda
            or logit.device != dev
            or logit.dtype != torch.float32
            or tuple(logit.shape) != (num_streams,)
        ):
            return None
    if read_logit2 is not None and (
        weight2 is None
        or not read_logit2.is_cuda
        or read_logit2.device != dev
        or read_logit2.dtype != torch.float32
        or tuple(read_logit2.shape) != (num_streams,)
        or not weight2.is_cuda
        or weight2.device != dev
        or weight2.dtype != torch.bfloat16
        or tuple(weight2.shape) != (hidden_size,)
    ):
        return None
    if (quantize1 or (read_logit2 is not None and quantize2)) and (
        hidden_size % 128
    ) != 0:
        return None
    if _get_or_create_workspace(hidden_size, num_streams) is not None:
        return None
    return flan_pcie_tp2_get_epilogue_peer_store_handles(
        dev, num_tokens, hidden_size
    )


def _run_mixer_oproj(
    layer: object,
    attn_out: torch.Tensor,
    norm_gate: torch.Tensor | None,
) -> torch.Tensor:""",
        marker="def _can_arm_wide_peer_store(",
        desc="all_reduce_wide_residual: add strict _can_arm_wide_peer_store pre-check helper",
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
