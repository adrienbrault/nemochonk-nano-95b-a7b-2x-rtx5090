#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Wave B8 (`r14-waveb8`) lossless SM120 serving optimizations on top of nemochonk-vllm:r13-waveb7.

Idempotent, Level-2 sleep/wake safe, CUDA-graph safe, env-gated patch script
for Mistral 5 NemoChonk-Nano-95B-A7B on flan (2x RTX 5090, SM120, TP=2, MTP=3,
FITQ 2.0 3.15bpw, NVFP4 KV cache):

1. Patch 1 — Fix non-greedy distributed stochastic sampler
   (`v1/worker/gpu/model_runner.py`,
    `models/mistral/mistral_large5/nvidia/flan_ml5_1m.py`):
   - Replace the buggy `(_ss_seeds_np[idx_np] >= 0).any()` check in
     `_can_use_target_dist_stochastic` and `_try_sample_target_dist_stochastic`
     with `ss.any_explicit_seed(idx_np)` (failing closed to `True` ONLY when
     `ss` lacks `any_explicit_seed`), fixing the 99.9985% false bailout at c16
     caused by vLLM filling unseeded `seeds.np` with random signed int64.
   - Pass `all_unseeded=True` into `flan_pcie_tp2_dist_stochastic_mtp_sample(...)`
     with graceful signature check & older-`.so` fallback (`torch.full_like(..., -1)`)
     so CUDA ALWAYS uses the TP-identical `unseeded_key` and NEVER reads
     rank-divergent `ss.seeds.gpu` (also fixed in the legacy Python fallback).
   - Default `FLAN_ML5_TARGET_DIST_STOCHASTIC_SYNC_MIN_REQS` to `"1"`, and when
     Wave B8's zero-fallback exact top-p C++ kernel is available in
     `_flan_pcie_tp2_bulk_C`, skip the `num_reqs < sync_min_reqs` bailout so
     BOTH `c1` and `c16` run zero-fallback exact distributed sampling with ZERO
     `all_to_all_vocab_shards` and ZERO D2H syncs.

2. Patch 2 — Astra #3: TP=2 Query-Sharded Sparse Indexer + Top-K
   (`model_executor/layers/sparse_attn_indexer.py`,
    `models/mistral/mistral_large5/nvidia/flan_ml5_1m.py`):
   - Add `flan_pcie_tp2_get_rank()`, `flan_pcie_tp2_all_gather_i32_ready()`, and
     `flan_pcie_tp2_all_gather_i32(local_rows, out_rows, n0, n1)` in
     `flan_ml5_1m.py` wrapping `_flan_pcie_tp2_bulk_C`'s `all_gather_i32` /
     `tp2_all_gather_i32` (fail-closed readiness + rank-invariant checks).
   - Behind `FLAN_ML5_INDEXER_TP2_SHARD` (default `"1"`),
     `FLAN_ML5_INDEXER_TP2_SHARD_PREFILL_MIN_TOKENS` (default `"64"`), and
     `FLAN_ML5_INDEXER_TP2_SHARD_DECODE_MIN_TOKENS` (default `"16"`):
     - Pure prefill (eager, `dcp_world_size == 1`, `M >= prefill_min_tokens`):
       split queries at `mid = M // 2` (`n0 = mid`, `n1 = M - mid`); Rank 0 runs
       `fp8_mqa_logits_4h_prefill_sm120` + `top_k_per_row_prefill_sm120` on
       `[0..mid)`, Rank 1 on `[mid..M)`, then `flan_pcie_tp2_all_gather_i32`
       writes the exact `[M, topk]` `int32` result on BOTH ranks.
     - Pure uniform decode (CUDA-graph safe!, `dcp_world_size == 1`,
       `batch_size >= 2`, `M = batch_size * next_n >= decode_min_tokens`):
       split by request at `b0 = batch_size // 2` (`n0 = b0 * next_n`,
       `n1 = (batch_size - b0) * next_n`) keeping `next_n`-token verify groups
       intact; slice `q_fp8`, `weights`, `block_table`, `seq_lens`, run 4H MQA
       + SM120 top-k on local requests only, then `flan_pcie_tp2_all_gather_i32`.
     - Fail closed to full local execution on mixed prefill+decode, ragged /
       padded batches, `batch_size < 2`, DCP/PCP, or candidate-block filtering.

3. Patch 3 — Pro H5: MTP Draft Steps 1 & 2 Indexer Reuse
   (`models/mistral/mistral_large5/nvidia/mtp.py`,
    `models/mistral/mistral_large5/nvidia/flan_ml5_1m.py`,
    `v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py`,
    `model_executor/layers/sparse_attn_indexer.py`):
   - Behind `FLAN_ML5_MTP_REUSE_DRAFT_TOPK` (default `"0"` for clean A/B):
   - Step 0 (`_prefill`, eager or FULL CUDA graph) runs layer-40 indexer normally
     and gathers each request's `last_token_indices[r]` top-k row into a static
     `[max_num_reqs, topk]` buffer `_flan_draft_step0_topk` via 1-launch Triton.
   - Steps `k >= 1` (`_decode`, fused/unfused CUDA graph or eager): indexer
     K-cache write STILL runs unconditionally BEFORE `sparse_attn_indexer`, then
     `sparse_attn_indexer` skips `fp8_paged_mqa_logits_4h_sm120` +
     `top_k_per_row_decode_sm120` and runs 1-launch CUDA-graph-safe Triton
     `_flan_mtp_reuse_draft_topk_kernel` (exact `[0..seq_len-1, -1..]` when
     `seq_len <= topk`; reuses step-0 top-k while inserting newly drafted
     positions `seq_len - step .. seq_len - 1` into tail slots `topk - step ..
     topk - 1` when `seq_len > topk`).
   - Target verification (layers 0..39) is 100% untouched (zero KL change).

4. Patch 4 — GDP Prefill Zero-Copy + Fused SM120 Expand & Skip-Even-Row `chunk_o`
   (`models/mistral/mistral_large5/nvidia/gdp.py`,
    `models/mistral/mistral_large5/nvidia/flan_ml5_1m.py`,
    `third_party/flash_linear_attention/ops/chunk_o.py`,
    `third_party/flash_linear_attention/ops/chunk.py`):
   - Fix `fuse_gate_copy` waste on eager prefill in `MistralGDPAttention.forward`:
     allocate/copy `gate_out` only when `torch.compiler.is_compiling()` or
     `self._use_fused_decode_prep()`; on eager prefill pass `gate` directly to
     `self.o_norm(output, gate)`.
   - Behind `FLAN_ML5_GDP_PREFILL_FUSED` (default `"1"`): load cached
     `_flan_gdp_prefill_C` and invoke `gdp_prefill_fused_expand_l2norm_sm120`
     in `_forward_non_spec` -> `chunk_gated_delta_rule(..., use_qk_l2norm_in_kernel=False)`.
   - Behind `FLAN_ML5_GDP_PREFILL_ODD_O` (default `"1"`): add
     `chunk_fwd_kernel_o_odd` in `chunk_o.py` (plumbed via `odd_rows_only=True`
     through `chunk.py`) that skips all even rows (`q[:, 0] == 0` for
     `num_householder == 2`), halving `chunk_o` MMA FLOPs and writing directly
     into `[T, Hv, Dv]` output with zero trailing slice copy.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import py_compile
import sysconfig

EXPECTED_TARGET_COUNT = 8
EXPECTED_HUNK_COUNT = 32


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
    # Target 1: models/mistral/mistral_large5/nvidia/flan_ml5_1m.py
    #   - Cached _get_gdp_prefill_ext() loader
    #   - MTP draft topk reuse scope ContextVar helpers
    #   - Enable PCIe bulk init when FLAN_ML5_INDEXER_TP2_SHARD=1
    #   - all_unseeded + zero-fallback exact top-p support on dist_stochastic
    #   - flan_pcie_tp2_get_rank / flan_pcie_tp2_all_gather_i32_ready /
    #     flan_pcie_tp2_all_gather_i32 helpers
    # =========================================================================
    flan_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/flan_ml5_1m.py"
    )
    touched.append(flan_py)

    apply_hunk(
        flan_py,
        old="""_FP8_MQA_4H_EXT = None
_TOPK_PER_ROW_EXT = None
_TARGET_PREFILL_EMBED_CACHE: tuple[object, torch.Tensor, torch.Tensor] | None = None""",
        new="""_FP8_MQA_4H_EXT = None
_TOPK_PER_ROW_EXT = None
_GDP_PREFILL_EXT = None
_TARGET_PREFILL_EMBED_CACHE: tuple[object, torch.Tensor, torch.Tensor] | None = None""",
        marker="_GDP_PREFILL_EXT = None",
        desc="flan_ml5_1m: add _GDP_PREFILL_EXT global",
    )

    apply_hunk(
        flan_py,
        old="""_SAME_CHECKPOINT_RELOAD: _ContextVar[bool] = _ContextVar(
    "flan_ml5_same_checkpoint_reload", default=False
)""",
        new="""_SAME_CHECKPOINT_RELOAD: _ContextVar[bool] = _ContextVar(
    "flan_ml5_same_checkpoint_reload", default=False
)
_MTP_REUSE_DRAFT_TOPK_CTX: _ContextVar[
    tuple[torch.Tensor, torch.Tensor, frozenset[str]] | None
] = _ContextVar("flan_ml5_mtp_reuse_draft_topk_ctx", default=None)""",
        marker="_MTP_REUSE_DRAFT_TOPK_CTX:",
        desc="flan_ml5_1m: add _MTP_REUSE_DRAFT_TOPK_CTX ContextVar",
    )

    apply_hunk(
        flan_py,
        old="""def _get_topk_per_row_ext():
    global _TOPK_PER_ROW_EXT
    if _TOPK_PER_ROW_EXT is None:
        try:
            from vllm.models.mistral.mistral_large5.nvidia import (
                _flan_topk_per_row_C,
            )
            _TOPK_PER_ROW_EXT = _flan_topk_per_row_C
        except ImportError:
            _TOPK_PER_ROW_EXT = False
    return None if _TOPK_PER_ROW_EXT is False else _TOPK_PER_ROW_EXT""",
        new="""def _get_topk_per_row_ext():
    global _TOPK_PER_ROW_EXT
    if _TOPK_PER_ROW_EXT is None:
        try:
            from vllm.models.mistral.mistral_large5.nvidia import (
                _flan_topk_per_row_C,
            )
            _TOPK_PER_ROW_EXT = _flan_topk_per_row_C
        except ImportError:
            _TOPK_PER_ROW_EXT = False
    return None if _TOPK_PER_ROW_EXT is False else _TOPK_PER_ROW_EXT


def _get_gdp_prefill_ext():
    global _GDP_PREFILL_EXT
    if _GDP_PREFILL_EXT is None:
        try:
            from vllm.models.mistral.mistral_large5.nvidia import (
                _flan_gdp_prefill_C,
            )
            _GDP_PREFILL_EXT = _flan_gdp_prefill_C
        except ImportError:
            _GDP_PREFILL_EXT = False
    return None if _GDP_PREFILL_EXT is False else _GDP_PREFILL_EXT


@_contextmanager
def flan_mtp_reuse_draft_topk_scope(
    step0_topk_buf: torch.Tensor | None,
    current_draft_step: torch.Tensor | None,
    k_cache_prefixes: frozenset[str],
):
    \"\"\"Activate Pro H5 MTP draft steps k >= 1 indexer top-k reuse for the
    enclosed draft decode forward call (always reset in finally:).\"\"\"
    if (
        step0_topk_buf is None
        or current_draft_step is None
        or not k_cache_prefixes
        or os.environ.get("FLAN_ML5_MTP_REUSE_DRAFT_TOPK", "0") != "1"
    ):
        yield
        return
    token = _MTP_REUSE_DRAFT_TOPK_CTX.set(
        (step0_topk_buf, current_draft_step, k_cache_prefixes)
    )
    try:
        yield
    finally:
        _MTP_REUSE_DRAFT_TOPK_CTX.reset(token)


def get_flan_mtp_reuse_draft_topk_ctx() -> (
    tuple[torch.Tensor, torch.Tensor, frozenset[str]] | None
):
    return _MTP_REUSE_DRAFT_TOPK_CTX.get()""",
        marker="def _get_gdp_prefill_ext():",
        desc="flan_ml5_1m: add _get_gdp_prefill_ext and MTP draft topk reuse scope helpers",
    )

    apply_hunk(
        flan_py,
        old="""        or os.environ.get("FLAN_ML5_TARGET_DIST_STOCHASTIC", "1") == "1"
        or os.environ.get("FLAN_ML5_MTP_LOCAL_ARGMAX", "1") == "1"
    )""",
        new="""        or os.environ.get("FLAN_ML5_TARGET_DIST_STOCHASTIC", "1") == "1"
        or os.environ.get("FLAN_ML5_MTP_LOCAL_ARGMAX", "1") == "1"
        or os.environ.get("FLAN_ML5_INDEXER_TP2_SHARD", "1") == "1"
    )""",
        marker='os.environ.get("FLAN_ML5_INDEXER_TP2_SHARD", "1") == "1"',
        desc="flan_ml5_1m: enable PCIe bulk init when FLAN_ML5_INDEXER_TP2_SHARD=1",
    )

    apply_hunk(
        flan_py,
        old="""def flan_pcie_tp2_dist_stochastic_mtp_sample(
    local_logits: torch.Tensor,
    cu_num_logits: torch.Tensor,
    expanded_idx: torch.Tensor,
    positions: torch.Tensor,
    draft_sampled: torch.Tensor | None,
    ss_temp: torch.Tensor,
    ss_top_p: torch.Tensor,
    ss_top_k: torch.Tensor,
    ss_min_p: torch.Tensor,
    ss_seeds: torch.Tensor,
    lbs_min_lens: torch.Tensor | None,
    lbs_num_stops: torch.Tensor | None,
    lbs_stop_ids: torch.Tensor | None,
    max_stops: int,
    vocab_start: int,
    vocab_end: int,
    vocab_size: int,
    scale: float,
    soft_cap: float,
    step_counter: int,
    decode_width: int,
    has_drafts: bool,
    all_pure_temp: bool,
    all_cpu_certified: bool,
    out_sampled_token_ids: torch.Tensor,
    out_num_sampled_raw: torch.Tensor,
) -> bool | None:
    \"\"\"Invoke fully fused C++ `ws.dist_stochastic_mtp_sample(...)` (native BF16/FP32).

    Returns:
      - `True`:  100%-exact certified outputs written directly into `out_*` (0 D2H syncs
                 when `all_cpu_certified` is True).
      - `False`: Top-64 certificate miss -> caller falls back reusing `local_logits`.
      - `None`:  Extension/workspace unavailable -> caller falls back.
    \"\"\"
    if not flan_pcie_tp2_dist_stochastic_ready(local_logits.device):
        return None
    ws = _PCIE_BULK_STATE["ws"]
    if ws is None or not hasattr(ws, "dist_stochastic_mtp_sample"):
        return None
    if local_logits.dtype not in (torch.bfloat16, torch.float32):
        return None
    logits_in = local_logits if local_logits.is_contiguous() else local_logits.contiguous()
    enable_pdl = os.environ.get("FLAN_ML5_PCIE_BULK_PDL", "1") == "1"
    return bool(
        ws.dist_stochastic_mtp_sample(
            logits_in,
            cu_num_logits.contiguous(),
            expanded_idx.contiguous(),
            positions.contiguous(),
            draft_sampled.contiguous() if draft_sampled is not None else None,
            ss_temp.contiguous(),
            ss_top_p.contiguous(),
            ss_top_k.contiguous(),
            ss_min_p.contiguous(),
            ss_seeds.contiguous(),
            lbs_min_lens.contiguous() if lbs_min_lens is not None else None,
            lbs_num_stops.contiguous() if lbs_num_stops is not None else None,
            lbs_stop_ids.contiguous() if lbs_stop_ids is not None else None,
            int(max_stops),
            int(vocab_start),
            int(vocab_end),
            int(vocab_size),
            float(scale),
            float(soft_cap),
            int(step_counter),
            int(decode_width),
            bool(has_drafts),
            bool(all_pure_temp),
            bool(all_cpu_certified),
            out_sampled_token_ids,
            out_num_sampled_raw,
            enable_pdl,
        )
    )""",
        new="""_WS_ALL_UNSEEDED_CACHE: dict[type, bool] = {}


def _ws_dist_stochastic_supports_all_unseeded(ws: object) -> bool:
    \"\"\"Detect whether `ws.dist_stochastic_mtp_sample` accepts `all_unseeded`.\"\"\"
    if ws is None:
        return False
    ws_key = type(ws)
    cached = _WS_ALL_UNSEEDED_CACHE.get(ws_key)
    if cached is not None:
        return cached
    fn = getattr(ws, "dist_stochastic_mtp_sample", None)
    if fn is None:
        _WS_ALL_UNSEEDED_CACHE[ws_key] = False
        return False
    supported = False
    try:
        import inspect

        sig = inspect.signature(fn)
        if "all_unseeded" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in sig.parameters.values()
        ):
            supported = True
    except (ValueError, TypeError):
        doc = getattr(fn, "__doc__", None) or ""
        supported = "all_unseeded" in doc
    _WS_ALL_UNSEEDED_CACHE[ws_key] = supported
    return supported


def flan_pcie_tp2_dist_stochastic_zero_fallback_ready(
    device: torch.device | None = None,
) -> bool:
    \"\"\"Return True when `_flan_pcie_tp2_bulk_C` provides Wave B8's zero-fallback
    exact distributed top-p/min-p `dist_stochastic_mtp_sample` kernel.\"\"\"
    if not flan_pcie_tp2_dist_stochastic_ready(device):
        return False
    ws = _PCIE_BULK_STATE["ws"]
    if ws is None or not hasattr(ws, "dist_stochastic_mtp_sample"):
        return False
    ext = _get_pcie_bulk_ext()
    for obj, attr in (
        (ws, "has_zero_fallback_top_p"),
        (ext, "has_zero_fallback_top_p"),
        (ws, "supports_zero_fallback_top_p"),
        (ws, "has_exact_top_p"),
        (ext, "HAS_ZERO_FALLBACK_TOP_P"),
        (ext, "HAS_EXACT_TOP_P"),
    ):
        if obj is not None and hasattr(obj, attr):
            val = getattr(obj, attr)
            return bool(val() if callable(val) else val)
    return _ws_dist_stochastic_supports_all_unseeded(ws)


def flan_pcie_tp2_dist_stochastic_mtp_sample(
    local_logits: torch.Tensor,
    cu_num_logits: torch.Tensor,
    expanded_idx: torch.Tensor,
    positions: torch.Tensor,
    draft_sampled: torch.Tensor | None,
    ss_temp: torch.Tensor,
    ss_top_p: torch.Tensor,
    ss_top_k: torch.Tensor,
    ss_min_p: torch.Tensor,
    ss_seeds: torch.Tensor,
    lbs_min_lens: torch.Tensor | None,
    lbs_num_stops: torch.Tensor | None,
    lbs_stop_ids: torch.Tensor | None,
    max_stops: int,
    vocab_start: int,
    vocab_end: int,
    vocab_size: int,
    scale: float,
    soft_cap: float,
    step_counter: int,
    decode_width: int,
    has_drafts: bool,
    all_pure_temp: bool,
    all_cpu_certified: bool,
    out_sampled_token_ids: torch.Tensor,
    out_num_sampled_raw: torch.Tensor,
    all_unseeded: bool = False,
) -> bool | None:
    \"\"\"Invoke fully fused C++ `ws.dist_stochastic_mtp_sample(...)` (native BF16/FP32).

    When `all_unseeded=True`, forwards `all_unseeded=True` to Wave B8 C++ so CUDA
    always uses the TP-identical `unseeded_key` and never reads rank-divergent
    `ss_seeds`. If running against an older `.so` that lacks `all_unseeded`,
    gracefully falls back by passing an all-(-1) seeds tensor so older CUDA
    kernels also take `unseeded_key` identically on both TP ranks.

    Returns:
      - `True`:  100%-exact certified outputs written directly into `out_*`.
      - `False`: Top-64 certificate miss -> caller falls back reusing `local_logits`.
      - `None`:  Extension/workspace unavailable -> caller falls back.
    \"\"\"
    if not flan_pcie_tp2_dist_stochastic_ready(local_logits.device):
        return None
    ws = _PCIE_BULK_STATE["ws"]
    if ws is None or not hasattr(ws, "dist_stochastic_mtp_sample"):
        return None
    if local_logits.dtype not in (torch.bfloat16, torch.float32):
        return None
    logits_in = local_logits if local_logits.is_contiguous() else local_logits.contiguous()
    enable_pdl = os.environ.get("FLAN_ML5_PCIE_BULK_PDL", "1") == "1"
    cu_c = cu_num_logits.contiguous()
    exp_c = expanded_idx.contiguous()
    pos_c = positions.contiguous()
    draft_c = draft_sampled.contiguous() if draft_sampled is not None else None
    temp_c = ss_temp.contiguous()
    top_p_c = ss_top_p.contiguous()
    top_k_c = ss_top_k.contiguous()
    min_p_c = ss_min_p.contiguous()
    seeds_c = ss_seeds.contiguous()
    lbs_ml_c = lbs_min_lens.contiguous() if lbs_min_lens is not None else None
    lbs_ns_c = lbs_num_stops.contiguous() if lbs_num_stops is not None else None
    lbs_si_c = lbs_stop_ids.contiguous() if lbs_stop_ids is not None else None

    if all_unseeded:
        if _ws_dist_stochastic_supports_all_unseeded(ws):
            try:
                return bool(
                    ws.dist_stochastic_mtp_sample(
                        logits_in,
                        cu_c,
                        exp_c,
                        pos_c,
                        draft_c,
                        temp_c,
                        top_p_c,
                        top_k_c,
                        min_p_c,
                        seeds_c,
                        lbs_ml_c,
                        lbs_ns_c,
                        lbs_si_c,
                        int(max_stops),
                        int(vocab_start),
                        int(vocab_end),
                        int(vocab_size),
                        float(scale),
                        float(soft_cap),
                        int(step_counter),
                        int(decode_width),
                        bool(has_drafts),
                        bool(all_pure_temp),
                        bool(all_cpu_certified),
                        out_sampled_token_ids,
                        out_num_sampled_raw,
                        enable_pdl,
                        all_unseeded=True,
                    )
                )
            except TypeError:
                try:
                    return bool(
                        ws.dist_stochastic_mtp_sample(
                            logits_in,
                            cu_c,
                            exp_c,
                            pos_c,
                            draft_c,
                            temp_c,
                            top_p_c,
                            top_k_c,
                            min_p_c,
                            seeds_c,
                            lbs_ml_c,
                            lbs_ns_c,
                            lbs_si_c,
                            int(max_stops),
                            int(vocab_start),
                            int(vocab_end),
                            int(vocab_size),
                            float(scale),
                            float(soft_cap),
                            int(step_counter),
                            int(decode_width),
                            bool(has_drafts),
                            bool(all_pure_temp),
                            bool(all_cpu_certified),
                            out_sampled_token_ids,
                            out_num_sampled_raw,
                            enable_pdl,
                            True,
                        )
                    )
                except TypeError:
                    _WS_ALL_UNSEEDED_CACHE[id(ws)] = False
        # Graceful backward-compatible fallback for older .so lacking `all_unseeded`:
        # force all-(-1) seeds so CUDA takes `unseeded_key` identically on both ranks.
        seeds_c = torch.full_like(seeds_c, -1)

    return bool(
        ws.dist_stochastic_mtp_sample(
            logits_in,
            cu_c,
            exp_c,
            pos_c,
            draft_c,
            temp_c,
            top_p_c,
            top_k_c,
            min_p_c,
            seeds_c,
            lbs_ml_c,
            lbs_ns_c,
            lbs_si_c,
            int(max_stops),
            int(vocab_start),
            int(vocab_end),
            int(vocab_size),
            float(scale),
            float(soft_cap),
            int(step_counter),
            int(decode_width),
            bool(has_drafts),
            bool(all_pure_temp),
            bool(all_cpu_certified),
            out_sampled_token_ids,
            out_num_sampled_raw,
            enable_pdl,
        )
    )


def flan_pcie_tp2_get_rank() -> int:
    \"\"\"Return TP rank (0 or 1) of the connected PCIe IPC workspace, or -1.\"\"\"
    ws = _PCIE_BULK_STATE["ws"]
    if not _PCIE_BULK_STATE["ready"] or ws is None or not ws.is_connected:
        return -1
    rank = int(_PCIE_BULK_STATE["rank"])
    return rank if rank in (0, 1) else -1


def flan_pcie_tp2_all_gather_i32_ready(
    device: torch.device | None = None,
) -> bool:
    \"\"\"Fail-closed readiness check for TP=2 PCIe IPC `all_gather_i32`.\"\"\"
    ws = _PCIE_BULK_STATE["ws"]
    ext = _get_pcie_bulk_ext()
    has_op = (ws is not None and hasattr(ws, "all_gather_i32")) or (
        ext is not None and hasattr(ext, "tp2_all_gather_i32")
    )
    if (
        not _PCIE_BULK_STATE["ready"]
        or ws is None
        or not ws.is_connected
        or not has_op
        or int(_PCIE_BULK_STATE["rank"]) not in (0, 1)
    ):
        return False
    if device is not None and int(_PCIE_BULK_STATE["device_idx"]) >= 0:
        dev_idx = (
            device.index
            if device.index is not None
            else torch.cuda.current_device()
        )
        if int(dev_idx) != int(_PCIE_BULK_STATE["device_idx"]):
            return False
    return True


def flan_pcie_tp2_all_gather_i32(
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
        marker="def flan_pcie_tp2_all_gather_i32(",
        desc="flan_ml5_1m: add all_unseeded + zero-fallback top-p + all_gather_i32 helpers",
    )

    # =========================================================================
    # Target 2: v1/worker/gpu/model_runner.py
    #   - Fix any_explicit_seed check (replacing buggy seeds.np >= 0)
    #   - Pass all_unseeded=True into flan_pcie_tp2_dist_stochastic_mtp_sample
    #   - Allow FLAN_ML5_TARGET_DIST_STOCHASTIC_SYNC_MIN_REQS=1 and skip bailout
    #     when zero-fallback exact top-p C++ kernel is ready
    # =========================================================================
    mr_py = _resolve_vllm_file(vllm_root, "v1/worker/gpu/model_runner.py")
    touched.append(mr_py)

    apply_hunk(
        mr_py,
        old="""def _flan_is_sampling_params_dist_stochastic_eligible(
    sampling_params: SamplingParams | None,
) -> tuple[bool, float, float, int, float]:""",
        new="""def _flan_has_explicit_seed(ss: Any, idx_np: Any) -> bool:
    \"\"\"Return True iff any active request in `idx_np` has an explicit user seed.

    vLLM's SamplingStates fills unseeded `seeds.np` with random signed int64,
    so `(seeds.np[idx_np] >= 0).any()` falsely rejects ~50% per slot (99.9985%
    at c16). Use `ss.any_explicit_seed(idx_np)` and fail closed (`True`) ONLY
    when `ss` lacks `any_explicit_seed`.
    \"\"\"
    if ss is None:
        return True
    fn = getattr(ss, "any_explicit_seed", None)
    if not callable(fn):
        return True
    try:
        return bool(fn(idx_np))
    except Exception:
        return True


def _flan_is_sampling_params_dist_stochastic_eligible(
    sampling_params: SamplingParams | None,
) -> tuple[bool, float, float, int, float]:""",
        marker="def _flan_has_explicit_seed(",
        desc="model_runner: add _flan_has_explicit_seed helper",
    )

    apply_hunk(
        mr_py,
        old="""        # C7: Bail out if any active request has an explicit non-negative seed.
        _ss_seeds_np = getattr(
            getattr(getattr(sampler, "sampling_states", None), "seeds", None),
            "np",
            None,
        )
        if _ss_seeds_np is not None and bool((_ss_seeds_np[idx_np] >= 0).any()):
            return False
        # C6: If any active request has min_tokens > 0, require discoverable LogitBiasState.
        if bool(self._flan_req_has_min_tokens[idx_np].any()):
            _lbs = _flan_find_logit_bias_state(sampler)
            if _lbs is None:
                return False
            _lbs_stops_np = getattr(
                getattr(_lbs, "num_stop_token_ids", None), "np", None
            )
            if _lbs_stops_np is None or int(_lbs_stops_np[idx_np].max()) > 128:
                return False
        if self.batch_sharder is not None:
            sync_min_reqs = int(
                os.environ.get("FLAN_ML5_TARGET_DIST_STOCHASTIC_SYNC_MIN_REQS", "2")
            )
            if input_batch.num_reqs < sync_min_reqs:
                req_pure = (
                    (self._flan_req_dist_stoch_top_p[idx_np] >= 1.0)
                    & (self._flan_req_dist_stoch_top_k[idx_np] <= 0)
                    & (self._flan_req_dist_stoch_min_p[idx_np] <= 0.0)
                )
                req_topk = (self._flan_req_dist_stoch_top_k[idx_np] > 0) & (
                    self._flan_req_dist_stoch_top_k[idx_np] <= 64
                )
                if not bool((req_pure | req_topk).all()):
                    return False""",
        new="""        # C7 (Wave B8 fix): Use ss.any_explicit_seed(idx_np); fail closed ONLY
        # if `any_explicit_seed` does not exist on SamplingStates.
        if _flan_has_explicit_seed(
            getattr(sampler, "sampling_states", None), idx_np
        ):
            return False
        # C6: If any active request has min_tokens > 0, require discoverable LogitBiasState.
        if bool(self._flan_req_has_min_tokens[idx_np].any()):
            _lbs = _flan_find_logit_bias_state(sampler)
            if _lbs is None:
                return False
            _lbs_stops_np = getattr(
                getattr(_lbs, "num_stop_token_ids", None), "np", None
            )
            if _lbs_stops_np is None or int(_lbs_stops_np[idx_np].max()) > 128:
                return False
        if self.batch_sharder is not None:
            _zero_fb_ready = False
            if (
                os.environ.get(
                    "FLAN_ML5_TARGET_DIST_STOCHASTIC_ZERO_FALLBACK", "1"
                )
                == "1"
            ):
                try:
                    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                        flan_pcie_tp2_dist_stochastic_zero_fallback_ready,
                    )

                    _zero_fb_ready = (
                        flan_pcie_tp2_dist_stochastic_zero_fallback_ready(
                            self.device
                        )
                    )
                except ImportError:
                    _zero_fb_ready = False
            if not _zero_fb_ready:
                sync_min_reqs = int(
                    os.environ.get(
                        "FLAN_ML5_TARGET_DIST_STOCHASTIC_SYNC_MIN_REQS", "2"
                    )
                )
                if input_batch.num_reqs < sync_min_reqs:
                    req_pure = (
                        (self._flan_req_dist_stoch_top_p[idx_np] >= 1.0)
                        & (self._flan_req_dist_stoch_top_k[idx_np] <= 0)
                        & (self._flan_req_dist_stoch_min_p[idx_np] <= 0.0)
                    )
                    req_topk = (self._flan_req_dist_stoch_top_k[idx_np] > 0) & (
                        self._flan_req_dist_stoch_top_k[idx_np] <= 64
                    )
                    if not bool((req_pure | req_topk).all()):
                        return False""",
        marker="flan_pcie_tp2_dist_stochastic_zero_fallback_ready",
        desc="model_runner: fix any_explicit_seed and zero-fallback sync_min_reqs in _can_use_target_dist_stochastic",
    )

    apply_hunk(
        mr_py,
        old="""        # C7 defensive check: bail out cleanly if any request has explicit seed >= 0.
        _ss_seeds_np = getattr(getattr(ss, "seeds", None), "np", None)
        if _ss_seeds_np is not None and bool((_ss_seeds_np[idx_np] >= 0).any()):
            return None, _prepare_fallback_logits()""",
        new="""        # C7 defensive check (Wave B8 fix): bail out iff any request has an explicit seed.
        if _flan_has_explicit_seed(ss, idx_np):
            return None, _prepare_fallback_logits()""",
        marker="if _flan_has_explicit_seed(ss, idx_np):",
        desc="model_runner: fix any_explicit_seed in _try_sample_target_dist_stochastic",
    )

    apply_hunk(
        mr_py,
        old="""            all_cpu_certified,
            out_sampled,
            out_num_sampled_raw,
        )""",
        new="""            all_cpu_certified,
            out_sampled,
            out_num_sampled_raw,
            all_unseeded=True,
        )""",
        marker="all_unseeded=True,",
        desc="model_runner: pass all_unseeded=True into flan_pcie_tp2_dist_stochastic_mtp_sample",
    )

    apply_hunk(
        mr_py,
        old="""        raw_seeds = ss.seeds.gpu[exp_idx].to(torch.int64)
        unseeded_key = (
            (int(self._flan_dist_stoch_step) << 16)
            ^ exp_idx.to(torch.int64)
        )
        rng_seed = torch.where(raw_seeds >= 0, raw_seeds, unseeded_key)""",
        new="""        # All requests entering dist_stochastic are verified unseeded; always
        # use the TP-identical unseeded_key (never rank-divergent ss.seeds.gpu).
        unseeded_key = (
            (int(self._flan_dist_stoch_step) << 16)
            ^ exp_idx.to(torch.int64)
        )
        rng_seed = unseeded_key""",
        marker="rng_seed = unseeded_key",
        desc="model_runner: use TP-identical unseeded_key in legacy dist_stochastic fallback",
    )

    # =========================================================================
    # Target 3: model_executor/layers/sparse_attn_indexer.py
    #   - Astra #3: TP=2 query-sharded prefill & uniform decode 4H MQA + Top-K
    #     via flan_pcie_tp2_all_gather_i32
    #   - Pro H5: MTP draft steps k >= 1 indexer top-k reuse (after K-cache write!)
    # =========================================================================
    sai_py = _resolve_vllm_file(
        vllm_root, "model_executor/layers/sparse_attn_indexer.py"
    )
    touched.append(sai_py)

    apply_hunk(
        sai_py,
        old="""def _call_flan_topk_prefill_sm120(
    ext,
    logits: torch.Tensor,
    row_starts: torch.Tensor | None,
    row_ends: torch.Tensor,
    out: torch.Tensor,
    topk_tokens: int,
) -> None:
    rs_c = row_starts.contiguous() if row_starts is not None else None
    re_c = row_ends.contiguous()
    try:
        ext.top_k_per_row_prefill_sm120(logits, rs_c, re_c, out, topk_tokens)
    except TypeError:
        rs = rs_c if rs_c is not None else torch.zeros_like(re_c)
        ext.top_k_per_row_prefill_sm120(logits, rs, re_c, out, topk_tokens)""",
        new="""def _call_flan_topk_prefill_sm120(
    ext,
    logits: torch.Tensor,
    row_starts: torch.Tensor | None,
    row_ends: torch.Tensor,
    out: torch.Tensor,
    topk_tokens: int,
) -> None:
    rs_c = row_starts.contiguous() if row_starts is not None else None
    re_c = row_ends.contiguous()
    try:
        ext.top_k_per_row_prefill_sm120(logits, rs_c, re_c, out, topk_tokens)
    except TypeError:
        rs = rs_c if rs_c is not None else torch.zeros_like(re_c)
        ext.top_k_per_row_prefill_sm120(logits, rs, re_c, out, topk_tokens)


def _use_flan_indexer_tp2_shard() -> bool:
    return os.environ.get("FLAN_ML5_INDEXER_TP2_SHARD", "1") == "1"


def _flan_indexer_tp2_shard_prefill_min_tokens() -> int:
    return max(
        2,
        int(
            os.environ.get(
                "FLAN_ML5_INDEXER_TP2_SHARD_PREFILL_MIN_TOKENS", "64"
            )
            or "64"
        ),
    )


def _flan_indexer_tp2_shard_decode_min_tokens() -> int:
    return max(
        2,
        int(
            os.environ.get(
                "FLAN_ML5_INDEXER_TP2_SHARD_DECODE_MIN_TOKENS", "16"
            )
            or "16"
        ),
    )


def _get_flan_indexer_tp2_shard_rank(device: torch.device) -> int:
    \"\"\"Return TP rank (0 or 1) iff TP=2 and PCIe IPC all_gather_i32 is ready.\"\"\"
    try:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            flan_pcie_tp2_all_gather_i32_ready,
            flan_pcie_tp2_get_rank,
        )

        if get_tensor_model_parallel_world_size() != 2:
            return -1
        if not flan_pcie_tp2_all_gather_i32_ready(device):
            return -1
        tp_rank = int(get_tensor_model_parallel_rank())
        ipc_rank = int(flan_pcie_tp2_get_rank())
        if tp_rank in (0, 1) and tp_rank == ipc_rank:
            return tp_rank
        return -1
    except Exception:
        return -1


def _flan_tp2_all_gather_i32(
    local_rows: torch.Tensor,
    out_rows: torch.Tensor,
    n0: int,
    n1: int,
) -> torch.Tensor | None:
    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
        flan_pcie_tp2_all_gather_i32,
    )

    return flan_pcie_tp2_all_gather_i32(local_rows, out_rows, n0, n1)


def _compute_tp2_prefill_shard(
    num_rows: int,
    tp_rank: int,
    min_tokens: int,
) -> tuple[int, int, int, int] | None:
    \"\"\"Return `(r_start, r_end, n0, n1)` for TP=2 prefill query sharding, or None.\"\"\"
    if tp_rank not in (0, 1):
        return None
    thresh = max(2, int(min_tokens))
    if num_rows < thresh:
        return None
    n0 = num_rows // 2
    n1 = num_rows - n0
    if n0 <= 0 or n1 <= 0:
        return None
    if tp_rank == 0:
        return 0, n0, n0, n1
    return n0, num_rows, n0, n1


def _compute_tp2_decode_shard(
    batch_size: int,
    next_n: int,
    tp_rank: int,
    min_tokens: int,
) -> tuple[int, int, int, int, int, int] | None:
    \"\"\"Return `(req_start, req_end, tok_start, tok_end, n0, n1)` for TP=2
    uniform-decode query sharding (keeping `next_n`-token verify groups intact),
    or None if ineligible (`batch_size < 2` or total tokens < `min_tokens`).\"\"\"
    if tp_rank not in (0, 1) or batch_size < 2 or next_n < 1:
        return None
    total_tokens = batch_size * next_n
    thresh = max(2, int(min_tokens))
    if total_tokens < thresh:
        return None
    b0 = batch_size // 2
    b1 = batch_size - b0
    n0 = b0 * next_n
    n1 = b1 * next_n
    if b0 <= 0 or b1 <= 0 or n0 <= 0 or n1 <= 0:
        return None
    if tp_rank == 0:
        return 0, b0, 0, n0, n0, n1
    return b0, batch_size, n0, total_tokens, n0, n1


def _get_flan_mtp_reuse_draft_topk_ctx():
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            get_flan_mtp_reuse_draft_topk_ctx,
        )

        return get_flan_mtp_reuse_draft_topk_ctx()
    except Exception:
        return None


from vllm.triton_utils import tl, triton


@triton.jit
def _flan_mtp_reuse_draft_topk_kernel(
    step0_topk_ptr,
    step0_s0,
    draft_step_ptr,
    seq_lens_ptr,
    out_topk_ptr,
    out_s0,
    step0_rows,
    TOPK_TOKENS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    seq_len = tl.load(seq_lens_ptr + row).to(tl.int32)
    out_base = out_topk_ptr + row.to(tl.int64) * out_s0
    if seq_len <= 0:
        neg1 = tl.full((BLOCK_SIZE,), -1, dtype=tl.int32)
        for start in tl.static_range(0, TOPK_TOKENS, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            tl.store(out_base + offs, neg1, mask=offs < TOPK_TOKENS)
        return
    if seq_len <= TOPK_TOKENS:
        for start in tl.static_range(0, TOPK_TOKENS, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            vals = tl.where(offs < seq_len, offs.to(tl.int32), -1)
            tl.store(out_base + offs, vals, mask=offs < TOPK_TOKENS)
        return
    if row >= step0_rows:
        neg1 = tl.full((BLOCK_SIZE,), -1, dtype=tl.int32)
        for start in tl.static_range(0, TOPK_TOKENS, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            tl.store(out_base + offs, neg1, mask=offs < TOPK_TOKENS)
        return
    step = tl.load(draft_step_ptr).to(tl.int32)
    step = tl.maximum(1, tl.minimum(step, TOPK_TOKENS))
    keep_end = TOPK_TOKENS - step
    new_start = seq_len - step
    step0_base = step0_topk_ptr + row.to(tl.int64) * step0_s0
    for start in tl.static_range(0, TOPK_TOKENS, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        m = offs < TOPK_TOKENS
        prev_val = tl.load(step0_base + offs, mask=m, other=-1).to(tl.int32)
        prev_val = tl.where(prev_val >= new_start, -1, prev_val)
        new_val = seq_len - (TOPK_TOKENS - offs.to(tl.int32))
        out_val = tl.where(offs >= keep_end, new_val, prev_val)
        tl.store(out_base + offs, out_val, mask=m)


def _flan_apply_mtp_reuse_draft_topk(
    step0_topk_buf: torch.Tensor,
    current_draft_step: torch.Tensor,
    seq_lens: torch.Tensor,
    out_topk: torch.Tensor,
    num_rows: int,
    topk_tokens: int,
) -> None:
    \"\"\"1-launch CUDA-graph-safe reuse of step-0 top-k indices for MTP draft
    steps k >= 1, inserting newly drafted positions `seq_len - step .. seq_len - 1`.\"\"\"
    if num_rows <= 0 or topk_tokens <= 0:
        return
    if out_topk.is_cuda and step0_topk_buf.is_cuda and seq_lens.is_cuda:
        _flan_mtp_reuse_draft_topk_kernel[(num_rows,)](
            step0_topk_buf,
            step0_topk_buf.stride(0),
            current_draft_step,
            seq_lens.contiguous(),
            out_topk,
            out_topk.stride(0),
            int(step0_topk_buf.shape[0]),
            TOPK_TOKENS=int(topk_tokens),
            BLOCK_SIZE=256,
            num_warps=4,
        )
        return
    step = max(1, min(int(current_draft_step.item()), int(topk_tokens)))
    keep_end = int(topk_tokens) - step
    for r in range(num_rows):
        sl = int(seq_lens[r].item())
        if sl <= 0:
            out_topk[r, :topk_tokens] = -1
        elif sl <= topk_tokens:
            for c in range(topk_tokens):
                out_topk[r, c] = c if c < sl else -1
        elif r >= int(step0_topk_buf.shape[0]):
            out_topk[r, :topk_tokens] = -1
        else:
            new_start = sl - step
            for c in range(keep_end):
                v = int(step0_topk_buf[r, c].item())
                out_topk[r, c] = -1 if v >= new_start else v
            for c in range(keep_end, topk_tokens):
                out_topk[r, c] = sl - (topk_tokens - c)""",
        marker="def _compute_tp2_prefill_shard(",
        desc="sparse_attn_indexer: add Astra #3 TP=2 shard & Pro H5 MTP reuse helpers",
    )

    apply_hunk(
        sai_py,
        old="""                    if current_platform.is_xpu():""",
        new="""                    _tp2_prefill_done = False
                    if current_platform.is_xpu():""",
        marker="_tp2_prefill_done = False\n                    if current_platform.is_xpu():",
        desc="sparse_attn_indexer: reset _tp2_prefill_done at start of each prefill sub-window",
    )

    apply_hunk(
        sai_py,
        old="""                        if _flan_4h_prefill_ext is not None:
                            logits = torch.empty(
                                (q_rows.shape[0], chunk.max_seqlen_k),
                                dtype=torch.float32,
                                device=q_rows.device,
                            )
                            _flan_4h_prefill_ext.fp8_mqa_logits_4h_prefill_sm120(
                                q_rows.contiguous(),
                                k_quant_cast.contiguous(),
                                k_scale_cast.contiguous(),
                                prefill_weights[tokens].contiguous(),
                                cu_seqlen_ks[rows].contiguous(),
                                cu_seqlen_ke[rows].contiguous(),
                                logits,
                            )
                            use_deep_select = False""",
        new="""                        if _flan_4h_prefill_ext is not None:
                            _tp2_pf_shard = None
                            _tp2_pf_tk_ext = None
                            if (
                                _use_flan_indexer_tp2_shard()
                                and not has_decode
                                and not torch.cuda.is_current_stream_capturing()
                                and indices is None
                                and deinterleave_idx is None
                                and prefill_dcp_world_size == 1
                                and not use_pcp
                                and candidate_blocks is None
                                and chunk.max_seqlen_k > 0
                                and _use_flan_topk_prefill_sm120()
                                and topk_backend == "per_row"
                                and 1 <= topk_tokens <= 4096
                                and (topk_tokens % 4) == 0
                                and topk_indices[rows].is_contiguous()
                            ):
                                _cand_tk_pf = _get_flan_topk_per_row_ext()
                                if _cand_tk_pf is not None and hasattr(
                                    _cand_tk_pf, "top_k_per_row_prefill_sm120"
                                ):
                                    _tp2_rank_pf = _get_flan_indexer_tp2_shard_rank(
                                        q_rows.device
                                    )
                                    _tp2_pf_shard = _compute_tp2_prefill_shard(
                                        q_rows.shape[0],
                                        _tp2_rank_pf,
                                        _flan_indexer_tp2_shard_prefill_min_tokens(),
                                    )
                                    if _tp2_pf_shard is not None:
                                        _tp2_pf_tk_ext = _cand_tk_pf
                            if (
                                _tp2_pf_shard is not None
                                and _tp2_pf_tk_ext is not None
                            ):
                                _r0, _r1, _n0, _n1 = _tp2_pf_shard
                                _n_local = _r1 - _r0
                                _ks_l = cu_seqlen_ks[rows][_r0:_r1].contiguous()
                                _ke_l = cu_seqlen_ke[rows][_r0:_r1].contiguous()
                                _re_l = (_ke_l - _ks_l).contiguous()
                                logits = torch.empty(
                                    (_n_local, chunk.max_seqlen_k),
                                    dtype=torch.float32,
                                    device=q_rows.device,
                                )
                                _flan_4h_prefill_ext.fp8_mqa_logits_4h_prefill_sm120(
                                    q_rows[_r0:_r1].contiguous(),
                                    k_quant_cast.contiguous(),
                                    k_scale_cast.contiguous(),
                                    prefill_weights[tokens][_r0:_r1].contiguous(),
                                    _ks_l,
                                    _ke_l,
                                    logits,
                                )
                                _local_topk = torch.empty(
                                    (_n_local, topk_tokens),
                                    dtype=torch.int32,
                                    device=q_rows.device,
                                )
                                _call_flan_topk_prefill_sm120(
                                    _tp2_pf_tk_ext,
                                    logits,
                                    None,
                                    _re_l,
                                    _local_topk,
                                    topk_tokens,
                                )
                                _ag_pf = _flan_tp2_all_gather_i32(
                                    _local_topk,
                                    topk_indices[rows],
                                    _n0,
                                    _n1,
                                )
                                if _ag_pf is None:
                                    raise RuntimeError(
                                        "FLAN TP=2 prefill indexer all_gather_i32 failed"
                                    )
                                use_deep_select = False
                                _tp2_prefill_done = True
                            else:
                                logits = torch.empty(
                                    (q_rows.shape[0], chunk.max_seqlen_k),
                                    dtype=torch.float32,
                                    device=q_rows.device,
                                )
                                _flan_4h_prefill_ext.fp8_mqa_logits_4h_prefill_sm120(
                                    q_rows.contiguous(),
                                    k_quant_cast.contiguous(),
                                    k_scale_cast.contiguous(),
                                    prefill_weights[tokens].contiguous(),
                                    cu_seqlen_ks[rows].contiguous(),
                                    cu_seqlen_ke[rows].contiguous(),
                                    logits,
                                )
                                use_deep_select = False""",
        marker="_tp2_prefill_done = True",
        desc="sparse_attn_indexer: Astra #3 TP=2 query-sharded prefill MQA + top-k + all_gather_i32",
    )

    apply_hunk(
        sai_py,
        old="""                    if use_deep_select:
                        deep_select_topk(""",
        new="""                    if _tp2_prefill_done:
                        continue
                    if use_deep_select:
                        deep_select_topk(""",
        marker="if _tp2_prefill_done:\n                        continue",
        desc="sparse_attn_indexer: skip duplicate unsharded top-k after TP=2 prefill shard",
    )

    apply_hunk(
        sai_py,
        old="""        padded_q_quant_cast = (
            padded_q_quant_decode_tokens.view(torch.int8)
            if use_fp4_cache
            else padded_q_quant_decode_tokens
        )
        if chunk_decode:""",
        new="""        padded_q_quant_cast = (
            padded_q_quant_decode_tokens.view(torch.int8)
            if use_fp4_cache
            else padded_q_quant_decode_tokens
        )
        # Pro H5 (Wave B8): MTP draft steps k >= 1 indexer top-k reuse.
        # Indexer K-cache was ALREADY updated before this op; skip MQA+topk and
        # reuse step-0 top-k with newly drafted token positions inserted.
        if (
            os.environ.get("FLAN_ML5_MTP_REUSE_DRAFT_TOPK", "0") == "1"
            and not has_prefill
            and dcp_world_size == 1
            and not use_pcp
            and candidate_blocks is None
            and num_decode_tokens > 0
            and not needs_padded_path
            and next_n == 1
            and decode_metadata.indices is None
            and decode_metadata.global_seq_lens is None
        ):
            _reuse_ctx = _get_flan_mtp_reuse_draft_topk_ctx()
            if _reuse_ctx is not None and k_cache_prefix in _reuse_ctx[2]:
                _step0_buf, _draft_step_t, _ = _reuse_ctx
                if (
                    _step0_buf.shape[0] > 0
                    and _step0_buf.shape[1] >= topk_tokens
                    and topk_indices_buffer.shape[0] >= num_padded_tokens
                    and topk_indices_buffer.stride(-1) == 1
                    and seq_lens.numel() == num_padded_tokens
                ):
                    _flan_apply_mtp_reuse_draft_topk(
                        _step0_buf,
                        _draft_step_t,
                        seq_lens.view(-1),
                        topk_indices_buffer[:num_padded_tokens, :topk_tokens],
                        num_padded_tokens,
                        topk_tokens,
                    )
                    return topk_indices_buffer
        if chunk_decode:""",
        marker="_reuse_ctx = _get_flan_mtp_reuse_draft_topk_ctx()",
        desc="sparse_attn_indexer: Pro H5 MTP draft steps 1 & 2 top-k reuse in decode path",
    )

    apply_hunk(
        sai_py,
        old="""                logits = torch.empty(
                    (num_padded_tokens, _logits_w),
                    dtype=torch.float32,
                    device=padded_q_quant_cast.device,
                )
                _bt = decode_metadata.block_table[:batch_size]
                if _bt.dim() >= 2 and _bt.stride(-1) != 1:
                    _bt = _bt.clone(memory_format=torch.contiguous_format)
                else:
                    _bt = _bt.contiguous()
                _flan_4h_decode_ext.fp8_paged_mqa_logits_4h_sm120(
                    padded_q_quant_cast.contiguous(),
                    kv_cache,
                    weights[:num_padded_tokens].contiguous(),
                    seq_lens.contiguous(),
                    _bt,
                    logits,
                )""",
        new="""                _tp2_dec_shard = None
                _tp2_dec_tk_ext = None
                if (
                    _use_flan_indexer_tp2_shard()
                    and not has_prefill
                    and num_decode_tokens > 0
                    and not needs_padded_path
                    and getattr(decode_metadata, "decode_is_uniform", False)
                    and dcp_world_size == 1
                    and not use_pcp
                    and candidate_blocks is None
                    and decode_metadata.global_seq_lens is None
                    and _use_flan_topk_decode_sm120()
                    and topk_backend == "per_row"
                    and 1 <= topk_tokens <= 4096
                    and (topk_tokens % 4) == 0
                    and (
                        seq_lens.shape[0] == batch_size
                        and (seq_lens.dim() == 1 or seq_lens.shape[1] == next_n)
                    )
                    and topk_indices_buffer[
                        :num_padded_tokens, :topk_tokens
                    ].is_contiguous()
                ):
                    _cand_tk_dec = _get_flan_topk_per_row_ext()
                    if _cand_tk_dec is not None and hasattr(
                        _cand_tk_dec, "top_k_per_row_decode_sm120"
                    ):
                        _tp2_rank_dec = _get_flan_indexer_tp2_shard_rank(
                            padded_q_quant_cast.device
                        )
                        _tp2_dec_shard = _compute_tp2_decode_shard(
                            batch_size,
                            next_n,
                            _tp2_rank_dec,
                            _flan_indexer_tp2_shard_decode_min_tokens(),
                        )
                        if _tp2_dec_shard is not None:
                            _tp2_dec_tk_ext = _cand_tk_dec
                if _tp2_dec_shard is not None and _tp2_dec_tk_ext is not None:
                    _req0, _req1, _tok0, _tok1, _n0, _n1 = _tp2_dec_shard
                    _n_local = _tok1 - _tok0
                    logits = torch.empty(
                        (_n_local, _logits_w),
                        dtype=torch.float32,
                        device=padded_q_quant_cast.device,
                    )
                    _bt_l = decode_metadata.block_table[_req0:_req1]
                    if _bt_l.dim() >= 2 and _bt_l.stride(-1) != 1:
                        _bt_l = _bt_l.clone(
                            memory_format=torch.contiguous_format
                        )
                    else:
                        _bt_l = _bt_l.contiguous()
                    _sl_l = seq_lens[_req0:_req1].contiguous()
                    _flan_4h_decode_ext.fp8_paged_mqa_logits_4h_sm120(
                        padded_q_quant_cast[_req0:_req1].contiguous(),
                        kv_cache,
                        weights[_tok0:_tok1].contiguous(),
                        _sl_l,
                        _bt_l,
                        logits,
                    )
                    _local_topk = torch.empty(
                        (_n_local, topk_tokens),
                        dtype=torch.int32,
                        device=padded_q_quant_cast.device,
                    )
                    _tp2_dec_tk_ext.top_k_per_row_decode_sm120(
                        logits,
                        _sl_l,
                        next_n,
                        _local_topk,
                        topk_tokens,
                    )
                    _ag_dec = _flan_tp2_all_gather_i32(
                        _local_topk,
                        topk_indices_buffer[:num_padded_tokens, :topk_tokens],
                        _n0,
                        _n1,
                    )
                    if _ag_dec is None:
                        raise RuntimeError(
                            "FLAN TP=2 decode indexer all_gather_i32 failed"
                        )
                    return topk_indices_buffer
                logits = torch.empty(
                    (num_padded_tokens, _logits_w),
                    dtype=torch.float32,
                    device=padded_q_quant_cast.device,
                )
                _bt = decode_metadata.block_table[:batch_size]
                if _bt.dim() >= 2 and _bt.stride(-1) != 1:
                    _bt = _bt.clone(memory_format=torch.contiguous_format)
                else:
                    _bt = _bt.contiguous()
                _flan_4h_decode_ext.fp8_paged_mqa_logits_4h_sm120(
                    padded_q_quant_cast.contiguous(),
                    kv_cache,
                    weights[:num_padded_tokens].contiguous(),
                    seq_lens.contiguous(),
                    _bt,
                    logits,
                )""",
        marker="_tp2_dec_shard = _compute_tp2_decode_shard(",
        desc="sparse_attn_indexer: Astra #3 TP=2 query-sharded uniform decode MQA + top-k + all_gather_i32",
    )

    # =========================================================================
    # Target 4: models/mistral/mistral_large5/nvidia/mtp.py
    #   - Expose draft indexer k_cache prefixes and topk_indices_buffer for Pro H5
    # =========================================================================
    mtp_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/mtp.py"
    )
    touched.append(mtp_py)

    apply_hunk(
        mtp_py,
        old="""    def forward_cache_only(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> None:
        self.model.forward_cache_only(
            input_ids, positions, hidden_states, inputs_embeds
        )""",
        new="""    def forward_cache_only(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> None:
        self.model.forward_cache_only(
            input_ids, positions, hidden_states, inputs_embeds
        )

    def get_flan_indexer_k_cache_prefixes(self) -> frozenset[str]:
        \"\"\"Return k_cache prefixes of all DSA indexers owned by this MTP model.\"\"\"
        prefixes: list[str] = []
        inner = getattr(self, "model", None)
        layers = getattr(inner, "layers", None)
        if layers is not None:
            vals = layers.values() if hasattr(layers, "values") else layers
            for layer in vals:
                attn = getattr(layer, "self_attn", None)
                idx = getattr(attn, "indexer", None)
                kc = getattr(idx, "k_cache", None)
                pref = getattr(kc, "prefix", None)
                if isinstance(pref, str) and pref:
                    prefixes.append(pref)
        return frozenset(prefixes)

    def get_flan_topk_indices_buffer(self) -> torch.Tensor | None:
        inner = getattr(self, "model", None)
        buf = getattr(inner, "topk_indices_buffer", None)
        return buf if isinstance(buf, torch.Tensor) else None""",
        marker="def get_flan_indexer_k_cache_prefixes(",
        desc="mtp: expose draft indexer k_cache prefixes and topk_indices_buffer",
    )

    # =========================================================================
    # Target 5: v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py
    #   - Pro H5: gather step-0 top-k rows into static buffer at end of _prefill
    #     and activate reuse scope during _decode (CUDA-graph & L2 safe)
    # =========================================================================
    spec_py = _resolve_vllm_file(
        vllm_root,
        "v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py",
    )
    touched.append(spec_py)

    apply_hunk(
        spec_py,
        old="""def _clear_flan_target_prefill_embeds() -> None:
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            clear_cached_target_prefill_embeds,
        )
        clear_cached_target_prefill_embeds()
    except Exception:
        pass""",
        new="""def _clear_flan_target_prefill_embeds() -> None:
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            clear_cached_target_prefill_embeds,
        )
        clear_cached_target_prefill_embeds()
    except Exception:
        pass


def _flan_mtp_reuse_draft_topk_context(
    step0_topk_buf: torch.Tensor | None,
    current_draft_step: torch.Tensor | None,
    k_cache_prefixes: frozenset[str],
):
    import contextlib

    if (
        step0_topk_buf is None
        or current_draft_step is None
        or not k_cache_prefixes
        or os.environ.get("FLAN_ML5_MTP_REUSE_DRAFT_TOPK", "0") != "1"
    ):
        return contextlib.nullcontext()
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            flan_mtp_reuse_draft_topk_scope,
        )

        return flan_mtp_reuse_draft_topk_scope(
            step0_topk_buf, current_draft_step, k_cache_prefixes
        )
    except Exception:
        return contextlib.nullcontext()""",
        marker="def _flan_mtp_reuse_draft_topk_context(",
        desc="speculator: add _flan_mtp_reuse_draft_topk_context helper",
    )

    apply_hunk(
        spec_py,
        old="""        self.inputs_embeds: torch.Tensor | None = None""",
        new="""        self.inputs_embeds: torch.Tensor | None = None
        self._flan_draft_step0_topk: torch.Tensor | None = None
        self._flan_draft_indexer_k_cache_prefixes: frozenset[str] = frozenset()""",
        marker="self._flan_draft_step0_topk: torch.Tensor | None = None",
        desc="speculator: initialize Pro H5 step-0 top-k buffer fields",
    )

    apply_hunk(
        spec_py,
        old="""    def load_model(self, target_model: nn.Module) -> None:
        super().load_model(target_model)
        if not self.supports_mm_inputs:
            return""",
        new="""    def load_model(self, target_model: nn.Module) -> None:
        super().load_model(target_model)
        if os.environ.get("FLAN_ML5_MTP_REUSE_DRAFT_TOPK", "0") == "1":
            get_prefixes = getattr(
                self.model, "get_flan_indexer_k_cache_prefixes", None
            )
            get_buf = getattr(self.model, "get_flan_topk_indices_buffer", None)
            if callable(get_prefixes) and callable(get_buf):
                prefixes = get_prefixes()
                topk_buf = get_buf()
                if (
                    prefixes
                    and isinstance(topk_buf, torch.Tensor)
                    and topk_buf.ndim == 2
                    and topk_buf.shape[1] > 0
                ):
                    self._flan_draft_indexer_k_cache_prefixes = frozenset(
                        prefixes
                    )
                    self._flan_draft_step0_topk = torch.full(
                        (self.max_num_reqs, int(topk_buf.shape[1])),
                        -1,
                        dtype=torch.int32,
                        device=self.device,
                    )
        if not self.supports_mm_inputs:
            return""",
        marker="self._flan_draft_indexer_k_cache_prefixes = frozenset(",
        desc="speculator: allocate static Pro H5 step-0 top-k buffer in load_model()",
    )

    apply_hunk(
        spec_py,
        old="""        self.input_buffers.positions[:num_reqs] = positions
        self.sample_src_positions[:num_reqs] = sample_src_positions""",
        new="""        self.input_buffers.positions[:num_reqs] = positions
        self.sample_src_positions[:num_reqs] = sample_src_positions
        if (
            self._flan_draft_step0_topk is not None
            and self.pcp_manager is None
            and os.environ.get("FLAN_ML5_MTP_REUSE_DRAFT_TOPK", "0") == "1"
        ):
            _get_topk_buf = getattr(
                self.model, "get_flan_topk_indices_buffer", None
            )
            _topk_buf = _get_topk_buf() if callable(_get_topk_buf) else None
            if (
                isinstance(_topk_buf, torch.Tensor)
                and _topk_buf.ndim == 2
                and _topk_buf.shape[1] == self._flan_draft_step0_topk.shape[1]
            ):
                _flan_gather_step0_topk(
                    _topk_buf,
                    last_token_indices,
                    self._flan_draft_step0_topk,
                    num_reqs,
                )""",
        marker='_get_topk_buf = getattr(\n                self.model, "get_flan_topk_indices_buffer", None',
        desc="speculator: gather step-0 top-k rows at end of _prefill()",
    )

    apply_hunk(
        spec_py,
        old="""        idx_mapping = self.idx_mapping[:num_reqs]
        # Run the draft model forward pass.
        last_hidden_states, hidden_states = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )""",
        new="""        idx_mapping = self.idx_mapping[:num_reqs]
        _reuse_scope = _flan_mtp_reuse_draft_topk_context(
            self._flan_draft_step0_topk
            if (
                self.pcp_manager is None
                and os.environ.get("FLAN_ML5_MTP_REUSE_DRAFT_TOPK", "0") == "1"
            )
            else None,
            self.current_draft_step,
            self._flan_draft_indexer_k_cache_prefixes,
        )
        # Run the draft model forward pass.
        with _reuse_scope:
            last_hidden_states, hidden_states = self._run_model(
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
            )""",
        marker="with _reuse_scope:",
        desc="speculator: wrap _decode() _run_model with Pro H5 draft top-k reuse scope",
    )

    apply_hunk(
        spec_py,
        old="""@triton.jit
def _prepare_prefill_inputs_kernel(""",
        new="""@triton.jit
def _flan_gather_step0_topk_kernel(
    src_topk_ptr,
    src_s0,
    last_token_indices_ptr,
    dst_topk_ptr,
    dst_s0,
    max_src_rows,
    TOPK_TOKENS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    src_row = tl.load(last_token_indices_ptr + req_idx).to(tl.int64)
    src_row = tl.maximum(0, tl.minimum(src_row, max_src_rows - 1))
    src_base = src_topk_ptr + src_row * src_s0
    dst_base = dst_topk_ptr + req_idx.to(tl.int64) * dst_s0
    for start in tl.static_range(0, TOPK_TOKENS, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        m = offs < TOPK_TOKENS
        vals = tl.load(src_base + offs, mask=m, other=-1)
        tl.store(dst_base + offs, vals, mask=m)


def _flan_gather_step0_topk(
    src_topk: torch.Tensor,
    last_token_indices: torch.Tensor,
    dst_topk: torch.Tensor,
    num_reqs: int,
) -> None:
    \"\"\"1-launch CUDA-graph-safe gather of step-0 top-k rows into static buffer.\"\"\"
    n = min(int(num_reqs), int(dst_topk.shape[0]))
    if n <= 0 or src_topk.shape[0] <= 0 or dst_topk.shape[1] <= 0:
        return
    topk_tokens = int(dst_topk.shape[1])
    if src_topk.is_cuda and dst_topk.is_cuda and last_token_indices.is_cuda:
        _flan_gather_step0_topk_kernel[(n,)](
            src_topk,
            src_topk.stride(0),
            last_token_indices,
            dst_topk,
            dst_topk.stride(0),
            int(src_topk.shape[0]),
            TOPK_TOKENS=topk_tokens,
            BLOCK_SIZE=256,
            num_warps=4,
        )
        return
    max_row = int(src_topk.shape[0]) - 1
    for r in range(n):
        src_r = max(0, min(int(last_token_indices[r].item()), max_row))
        dst_topk[r].copy_(src_topk[src_r])


@triton.jit
def _prepare_prefill_inputs_kernel(""",
        marker="def _flan_gather_step0_topk_kernel(",
        desc="speculator: add 1-launch CUDA-graph-safe _flan_gather_step0_topk kernel",
    )

    # =========================================================================
    # Target 6: models/mistral/mistral_large5/nvidia/gdp.py
    #   - Fix fuse_gate_copy waste on eager prefill
    #   - Wire _flan_gdp_prefill_C.gdp_prefill_fused_expand_l2norm_sm120
    #   - Wire odd_rows_only=True direct-output chunk_o (FLAN_ML5_GDP_PREFILL_ODD_O)
    # =========================================================================
    gdp_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/gdp.py"
    )
    touched.append(gdp_py)

    apply_hunk(
        gdp_py,
        old="""def gated_delta_net_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    \"\"\"Gated DeltaNet over packed sequences: each token applies its decay, then
    its num_householder delta-rule updates, then reads the state with q.

    Runs each token's updates as consecutive steps of the vendored chunked gated
    delta rule kernel, on devices without `gated_delta_net_prefill_cudnn_in_pool`.

    Args:
        q: [tokens, heads, key_dim].
        k: [tokens, heads, num_householder, key_dim].
        v: [tokens, value_heads, num_householder, value_dim].
        g: [tokens, value_heads] log decays, in float32.
        beta: [tokens, value_heads, num_householder] update strengths.
        initial_state: [sequences, value_heads, value_dim, key_dim].
        cu_seqlens: [sequences + 1] token offsets of the sequences.

    Returns:
        The outputs, [tokens, value_heads, value_dim], and the final states,
        [sequences, value_heads, value_dim, key_dim] in float32.

    \"\"\"
    num_householder = k.shape[2]
    q, k, v, g, beta = _expand_householder_updates(q, k, v, g, beta)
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
    )
    assert final_state is not None, "GDN kernel did not return its final state"
    return output[0].unflatten(0, (-1, num_householder))[:, -1], final_state""",
        new="""_CHUNK_GDR_SUPPORTS_ODD_ROWS: bool | None = None


def _get_flan_gdp_prefill_ext():
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            _get_gdp_prefill_ext,
        )

        return _get_gdp_prefill_ext()
    except Exception:
        return None


def _use_flan_gdp_prefill_fused() -> bool:
    return os.environ.get("FLAN_ML5_GDP_PREFILL_FUSED", "1") == "1"


def _use_flan_gdp_prefill_odd_o() -> bool:
    return os.environ.get("FLAN_ML5_GDP_PREFILL_ODD_O", "1") == "1"


def _chunk_gdr_supports_odd_rows() -> bool:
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
    return q_exp, k_exp, v_exp, g_exp, beta_exp


def gated_delta_net_prefill_fused(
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
    return output[0].unflatten(0, (-1, num_householder))[:, -1], final_state


def gated_delta_net_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    \"\"\"Gated DeltaNet over packed sequences: each token applies its decay, then
    its num_householder delta-rule updates, then reads the state with q.

    Runs each token's updates as consecutive steps of the vendored chunked gated
    delta rule kernel, on devices without `gated_delta_net_prefill_cudnn_in_pool`.

    Args:
        q: [tokens, heads, key_dim].
        k: [tokens, heads, num_householder, key_dim].
        v: [tokens, value_heads, num_householder, value_dim].
        g: [tokens, value_heads] log decays, in float32.
        beta: [tokens, value_heads, num_householder] update strengths.
        initial_state: [sequences, value_heads, value_dim, key_dim].
        cu_seqlens: [sequences + 1] token offsets of the sequences.

    Returns:
        The outputs, [tokens, value_heads, value_dim], and the final states,
        [sequences, value_heads, value_dim, key_dim] in float32.

    \"\"\"
    num_tokens = q.shape[0]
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
        marker="def gated_delta_net_prefill_fused(",
        desc="gdp: add fused SM120 expand+l2norm & odd-row chunk_o prefill helpers",
    )

    apply_hunk(
        gdp_py,
        old="""            initial_state = ssm_state[prefill_indices]
            initial_state[~prefill_has_state] = 0
            g, beta = self._gates(
                decay[num_decode_tokens:], beta_logits[num_decode_tokens:]
            )
            prefill_output, final_state = gated_delta_net_prefill(
                q[num_decode_tokens:],
                k[num_decode_tokens:],
                v[num_decode_tokens:],
                g,
                beta,
                initial_state,
                prefill_starts,
            )
            output[num_decode_tokens:] = prefill_output
            ssm_state[prefill_indices] = final_state.to(ssm_state.dtype)""",
        new="""            initial_state = ssm_state[prefill_indices]
            initial_state[~prefill_has_state] = 0
            q_pf = q[num_decode_tokens:]
            k_pf = k[num_decode_tokens:]
            v_pf = v[num_decode_tokens:]
            decay_pf = decay[num_decode_tokens:]
            beta_logits_pf = beta_logits[num_decode_tokens:]
            out_pf = output[num_decode_tokens:]
            _gdp_pf_ext = (
                _get_flan_gdp_prefill_ext()
                if (
                    _use_flan_gdp_prefill_fused()
                    and q_pf.is_cuda
                    and q_pf.shape[0] > 0
                    and q_pf.dtype == torch.bfloat16
                    and k_pf.dtype == torch.bfloat16
                    and v_pf.dtype == torch.bfloat16
                    and decay_pf.dtype in (torch.bfloat16, torch.float32)
                    and beta_logits_pf.dtype in (torch.bfloat16, torch.float32)
                    and self.A_log.dtype == torch.float32
                    and self.dt_bias.dtype == torch.float32
                )
                else None
            )
            if _gdp_pf_ext is not None and hasattr(
                _gdp_pf_ext, "gdp_prefill_fused_expand_l2norm_sm120"
            ):
                prefill_output, final_state = gated_delta_net_prefill_fused(
                    _gdp_pf_ext,
                    q_pf,
                    k_pf,
                    v_pf,
                    decay_pf,
                    beta_logits_pf,
                    self.A_log,
                    self.dt_bias,
                    self.decay_lower_bound,
                    initial_state,
                    prefill_starts,
                    out=out_pf,
                )
            else:
                g, beta = self._gates(decay_pf, beta_logits_pf)
                prefill_output, final_state = gated_delta_net_prefill(
                    q_pf,
                    k_pf,
                    v_pf,
                    g,
                    beta,
                    initial_state,
                    prefill_starts,
                    out=out_pf,
                )
            if prefill_output.data_ptr() != out_pf.data_ptr():
                out_pf.copy_(prefill_output)
            ssm_state[prefill_indices] = final_state.to(ssm_state.dtype)""",
        marker="prefill_output, final_state = gated_delta_net_prefill_fused(",
        desc="gdp: dispatch SM120 fused expand+l2norm & direct-out prefill in _forward_non_spec",
    )

    apply_hunk(
        gdp_py,
        old="""        if self.fuse_gate_copy:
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
        norm_gate = gate_out if self.fuse_gate_copy else gate""",
        new="""        use_gate_out = self.fuse_gate_copy and (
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
        norm_gate = gate_out if use_gate_out else gate""",
        marker="use_gate_out = self.fuse_gate_copy and (",
        desc="gdp: skip gate_out alloc & copy on eager prefill in MistralGDPAttention.forward",
    )

    # =========================================================================
    # Target 7: third_party/flash_linear_attention/ops/chunk_o.py
    #   - Skip-even-row chunk_fwd_kernel_o_odd for num_householder == 2 GDP
    # =========================================================================
    chunk_o_py = _resolve_vllm_file(
        vllm_root,
        "third_party/flash_linear_attention/ops/chunk_o.py",
        "model_executor/layers/fla/ops/chunk_o.py",
    )
    touched.append(chunk_o_py)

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
) -> torch.Tensor:
    B, T, Hg, K, V = *q.shape, v.shape[-1]
    H = v.shape[-2]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    if core_attn_out is not None:
        assert core_attn_out.numel() >= v.numel(), (
            f"core_attn_out too small: {core_attn_out.numel()} < {v.numel()}"
        )
        o = core_attn_out[: v.numel()].view(*v.shape)
    else:
        o = torch.empty_like(v)

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), NT, B * H)

    chunk_fwd_kernel_o[grid](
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
    )
    return o""",
        new="""@triton.heuristics(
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
    key=["H", "K", "V", "BT"],
)
@triton.jit(do_not_specialize=["T"])
def chunk_fwd_kernel_o_odd(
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
    BT_ODD: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    \"\"\"GDP (num_householder == 2) odd-row-only output kernel.

    Even steps have q == 0 and are discarded; computes only odd query steps
    `o_t_q = i_t * BT + 2 * j + 1` against all `BT` key/value steps and stores
    directly into the compact `[B, T // 2, H, V]` output tensor.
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
        bos_out = bos // 2
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T
        bos_out = bos // 2

    q += (bos * Hg + i_h // (H // Hg)) * K
    k += (bos * Hg + i_h // (H // Hg)) * K
    v += (bos * H + i_h) * V
    o += (bos_out * H + i_h) * V
    h += (i_tg * H + i_h).to(tl.int64) * V * K

    b_o = tl.zeros([BT_ODD, BV], dtype=tl.float32)
    b_A = tl.zeros([BT_ODD, BT], dtype=tl.float32)

    o_t_k = i_t * BT + tl.arange(0, BT)
    o_t_out = i_t * BT_ODD + tl.arange(0, BT_ODD)
    o_t_q = o_t_out * 2 + 1
    m_k = o_t_k < T
    m_q = o_t_q < T
    o_v = i_v * BV + tl.arange(0, BV)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k_dim = o_k < K
        p_q = q + o_t_q[:, None] * (Hg * K) + o_k[None, :]
        p_k = k + o_k[:, None] + o_t_k[None, :] * (Hg * K)
        p_h = h + o_v[:, None] * K + o_k[None, :]
        # [BT_ODD, BK]
        b_q = tl.load(p_q, mask=m_q[:, None] & m_k_dim[None, :], other=0.0)
        # [BK, BT]
        b_k = tl.load(p_k, mask=m_k_dim[:, None] & m_k[None, :], other=0.0)
        # [BV, BK]
        b_h = tl.load(p_h, mask=(o_v[:, None] < V) & m_k_dim[None, :], other=0.0)

        # [BT_ODD, BK] @ [BK, BV] -> [BT_ODD, BV]
        b_o += tl.dot(b_q, tl.trans(b_h))
        # [BT_ODD, BK] @ [BK, BT] -> [BT_ODD, BT]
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
    p_o = o + o_t_out[:, None] * (H * V) + o_v[None, :]
    b_v = tl.load(p_v, mask=m_k[:, None] & (o_v < V)[None, :], other=0.0)

    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_q[:, None] & (o_v < V)[None, :])


def chunk_fwd_o(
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
        return o

    if core_attn_out is not None:
        assert core_attn_out.numel() >= v.numel(), (
            f"core_attn_out too small: {core_attn_out.numel()} < {v.numel()}"
        )
        o = core_attn_out[: v.numel()].view(*v.shape)
    else:
        o = torch.empty_like(v)

    chunk_fwd_kernel_o[grid](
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
    )
    return o""",
        marker="def chunk_fwd_kernel_o_odd(",
        desc="chunk_o: add skip-even-row chunk_fwd_kernel_o_odd & odd_rows_only dispatch",
    )

    # =========================================================================
    # Target 8: third_party/flash_linear_attention/ops/chunk.py
    #   - Plumb odd_rows_only=False down to chunk_fwd_o
    # =========================================================================
    chunk_py = _resolve_vllm_file(
        vllm_root,
        "third_party/flash_linear_attention/ops/chunk.py",
        "model_executor/layers/fla/ops/chunk.py",
    )
    touched.append(chunk_py)

    apply_hunk(
        chunk_py,
        old="""    core_attn_out: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
):
    g = chunk_local_cumsum(""",
        new="""    core_attn_out: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    odd_rows_only: bool = False,
):
    g = chunk_local_cumsum(""",
        marker="odd_rows_only: bool = False,\n):\n    g = chunk_local_cumsum(",
        desc="chunk: accept odd_rows_only in chunk_gated_delta_rule_fwd",
    )

    apply_hunk(
        chunk_py,
        old="""    o = chunk_fwd_o(
        q=q,
        k=k,
        v=v_new,
        h=h,
        g=g,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        core_attn_out=core_attn_out,
    )""",
        new="""    o = chunk_fwd_o(
        q=q,
        k=k,
        v=v_new,
        h=h,
        g=g,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        core_attn_out=core_attn_out,
        odd_rows_only=odd_rows_only,
    )""",
        marker="odd_rows_only=odd_rows_only,\n    )",
        desc="chunk: pass odd_rows_only to chunk_fwd_o",
    )

    apply_hunk(
        chunk_py,
        old="""        use_qk_l2norm_in_kernel: bool = False,
        core_attn_out: torch.Tensor | None = None,
        checkpoint_state: torch.Tensor | None = None,
        checkpoint_offsets: torch.Tensor | None = None,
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
        )""",
        new="""        use_qk_l2norm_in_kernel: bool = False,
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
        marker="checkpoint_offsets=checkpoint_offsets,\n            odd_rows_only=odd_rows_only,",
        desc="chunk: plumb odd_rows_only through ChunkGatedDeltaRuleFunction.forward",
    )

    apply_hunk(
        chunk_py,
        old='''    use_qk_l2norm_in_kernel: bool = False,
    core_attn_out: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
):
    r"""''',
        new='''    use_qk_l2norm_in_kernel: bool = False,
    core_attn_out: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    odd_rows_only: bool = False,
):
    r"""''',
        marker='odd_rows_only: bool = False,\n):\n    r"""',
        desc="chunk: add odd_rows_only arg to chunk_gated_delta_rule",
    )

    apply_hunk(
        chunk_py,
        old="""        use_qk_l2norm_in_kernel,
        core_attn_out,
        checkpoint_state,
        checkpoint_offsets,
    )
    return o, final_state""",
        new="""        use_qk_l2norm_in_kernel,
        core_attn_out,
        checkpoint_state,
        checkpoint_offsets,
        odd_rows_only,
    )
    return o, final_state""",
        marker="checkpoint_offsets,\n        odd_rows_only,\n    )\n    return o, final_state",
        desc="chunk: forward odd_rows_only to ChunkGatedDeltaRuleFunction.apply",
    )

    return touched


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply Wave B8 patches to vLLM")
    parser.add_argument(
        "--vllm-root",
        type=Path,
        default=Path(sysconfig.get_paths()["purelib"]) / "vllm",
        help="Path to vllm package directory",
    )
    args = parser.parse_args()
    touched = patch_all(args.vllm_root)
    for p in touched:
        py_compile.compile(str(p), doraise=True)
    print(f"All {len(touched)} Wave B8 target files compiled cleanly.")


if __name__ == "__main__":
    main()
