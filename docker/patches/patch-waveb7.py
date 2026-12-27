#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Wave B7 (`r13-waveb7`) lossless SM120 serving optimizations on top of nemochonk-vllm:r12-waveb6.

Idempotent, Level-2 sleep/wake safe, CUDA-graph safe, env-gated patch script
for Mistral 5 NemoChonk-Nano-95B-A7B on flan (2x RTX 5090, SM120, TP=2, MTP=3,
FITQ 2.0 3.15bpw, NVFP4 KV cache):

1. Patch 1 (`models/mistral/mistral_large5/nvidia/flan_ml5_1m.py`):
   - Keep `_FAST_MXFP8_LARGE_M_MAX_ELEMS` default at `"12582912"` (FlashInfer
     CUTLASS SM120 FP8 TC beats W8A16 on the 3 huge M=64 shapes >12.58M elems;
     env override `FLAN_ML5_FAST_MXFP8_LARGE_M_MAX_ELEMS` stays intact).
   - Add cached extension loaders `_get_fp8_mqa_4h_ext()` (`_flan_fp8_mqa_4h_C`)
     and `_get_topk_per_row_ext()` (`_flan_topk_per_row_C`).
   - Add zero-leak Target->MTP prefill embedding reuse cache helpers
     (`set_cached_target_prefill_embeds`, `take_cached_target_prefill_embeds`,
     `clear_cached_target_prefill_embeds`) cleared on consume and on Level 2
     `same_checkpoint_reload`.

2. Patch 2 (`models/mistral/mistral_large5/nvidia/gdp_decode_prep.py`):
   - Make `_MAX_GEMV_BATCH = int(os.environ.get("FLAN_ML5_GDP_MAX_GEMV_BATCH", "4"))`
     (was hardcoded `24`). On the 24-SM Green partition, TC GEMM beats GEMV
     starting at `M=8` (-40% at `c4` / `M=16`).

3. Patch 3 (`models/mistral/mistral_large5/nvidia/routed_moe_overlap.py`):
   - Add env-gated eager prefill Green Context in `RoutedMoEOverlap.fork()` and
     `fork_routed()` (`FLAN_ML5_PREFILL_GREEN_SM_COUNT`, default `"144"`;
     `FLAN_ML5_PREFILL_GREEN_MIN_TOKENS`, default `"129"`) when
     `FLAN_ML5_PREFILL_MOE_OVERLAP=1` and `FlanFitq2MoEMethod` is active.
   - Support opt-in `FLAN_ML5_PREFILL_SIDE_EPILOGUE` (default `"0"`) in `fork()`
     ONLY when `self.epilogue is not None` and `self.runs_side_all_reduce` is
     True (matching `model.py`'s `late_fork(stage=2)` and `join_ordered`).
   - Decode CUDA graphs (`_captures_whole_forward()`) remain 100% untouched.

4. Patch 4 (`v1/attention/backends/mla/indexer.py`,
            `models/mistral/mistral_large5/nvidia/indexer.py`,
            `model_executor/layers/sparse_attn_indexer.py`):
   - Fix upstream SM120 bug in `_supports_native_decode(next_n)`: enable native
     `next_n` decode on SM120 when `FLAN_ML5_INDEXER_NATIVE_NEXT_N=1` (default).
   - Unpadded 4-head indexer Q quant (`_use_flan_indexer_4h`, `n_heads_padded = 4`)
     under `FLAN_ML5_INDEXER_4H_SM120=1` (eliminating 8x 4->32 zero padding).
   - Wire `_flan_fp8_mqa_4h_C` for decode (`fp8_paged_mqa_logits_4h_sm120`) and
     prefill (`fp8_mqa_logits_4h_prefill_sm120`) with automatic on-the-fly
     4->32 zero-padding safety before any DeepGEMM fallback.
   - Wire `_flan_topk_per_row_C` (`top_k_per_row_decode_sm120` and
     `top_k_per_row_prefill_sm120`) under `FLAN_ML5_TOPK_SM120=1` when
     `topk_backend == "per_row"`, `dcp_world_size == 1`, `fp32` logits, and
     `1 <= topk_tokens <= 4096`.

5. Patch 5 (`models/mistral/mistral_large5/nvidia/model.py`,
            `v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py`):
   - Target->MTP Prefill HBM Embedding Reuse (`FLAN_ML5_MTP_PREFILL_REUSE_EMBED=1`):
     on eager cache-only MTP prefill (`skip_sample=True`, `not dummy_run`,
     `not is_profile`, non-capturing, `mm_inputs is None`, `pcp_manager is None`,
     `num_tokens > 16`), copy shifted `target_embeds[1:num_tokens]` directly in
     HBM and re-embed ONLY exact request boundary positions (and any short
     `<= 1 + num_speculative_steps` requests that could have rejected tokens).
     Always consumes/clears the cached reference inside `propose()`'s `finally:`
     so zero VRAM is ever held across steps or sleep/wake.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import py_compile
import sysconfig

EXPECTED_TARGET_COUNT = 9
EXPECTED_HUNK_COUNT = 27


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
    # Patch 1: models/mistral/mistral_large5/nvidia/flan_ml5_1m.py
    #   - Keep _FAST_MXFP8_LARGE_M_MAX_ELEMS default at 12582912
    #   - Add _get_fp8_mqa_4h_ext() and _get_topk_per_row_ext()
    #   - Add Target->MTP prefill embed reuse cache helpers (cleared on reload)
    # =========================================================================
    flan_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/flan_ml5_1m.py"
    )
    touched.append(flan_py)

    apply_hunk(
        flan_py,
        old="""_MXFP8_SMALLM_EXT = None
_BF16_ROUTER_EXT = None""",
        new="""_MXFP8_SMALLM_EXT = None
_BF16_ROUTER_EXT = None
_FP8_MQA_4H_EXT = None
_TOPK_PER_ROW_EXT = None
_TARGET_PREFILL_EMBED_CACHE: tuple[object, torch.Tensor, torch.Tensor] | None = None""",
        marker="_FP8_MQA_4H_EXT = None",
        desc="flan_ml5_1m: add Wave B7 extension & target embed cache globals",
    )

    apply_hunk(
        flan_py,
        old="""@_contextmanager
def same_checkpoint_reload(enabled: bool = True):
    \"\"\"Mark a Level 2 wake reload of the same checkpoint (CPU UVA embed_tokens
    stays intact in pinned host RAM and need not be re-materialized on GPU).\"\"\"
    token = _SAME_CHECKPOINT_RELOAD.set(bool(enabled))
    try:
        yield
    finally:
        _SAME_CHECKPOINT_RELOAD.reset(token)""",
        new="""@_contextmanager
def same_checkpoint_reload(enabled: bool = True):
    \"\"\"Mark a Level 2 wake reload of the same checkpoint (CPU UVA embed_tokens
    stays intact in pinned host RAM and need not be re-materialized on GPU).\"\"\"
    clear_cached_target_prefill_embeds()
    token = _SAME_CHECKPOINT_RELOAD.set(bool(enabled))
    try:
        yield
    finally:
        clear_cached_target_prefill_embeds()
        _SAME_CHECKPOINT_RELOAD.reset(token)""",
        marker="clear_cached_target_prefill_embeds()",
        desc="flan_ml5_1m: clear target embed cache around Level 2 same_checkpoint_reload",
    )

    apply_hunk(
        flan_py,
        old="""def _get_bf16_router_ext():
    global _BF16_ROUTER_EXT
    if _BF16_ROUTER_EXT is None:
        try:
            from vllm.models.mistral.mistral_large5.nvidia import (
                _flan_bf16_router_C,
            )
            _BF16_ROUTER_EXT = _flan_bf16_router_C
        except ImportError:
            _BF16_ROUTER_EXT = False
    return None if _BF16_ROUTER_EXT is False else _BF16_ROUTER_EXT""",
        new="""def _get_bf16_router_ext():
    global _BF16_ROUTER_EXT
    if _BF16_ROUTER_EXT is None:
        try:
            from vllm.models.mistral.mistral_large5.nvidia import (
                _flan_bf16_router_C,
            )
            _BF16_ROUTER_EXT = _flan_bf16_router_C
        except ImportError:
            _BF16_ROUTER_EXT = False
    return None if _BF16_ROUTER_EXT is False else _BF16_ROUTER_EXT


def _get_fp8_mqa_4h_ext():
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


def _get_topk_per_row_ext():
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


def clear_cached_target_prefill_embeds() -> None:
    global _TARGET_PREFILL_EMBED_CACHE
    _TARGET_PREFILL_EMBED_CACHE = None


def set_cached_target_prefill_embeds(
    embed_module: object,
    input_ids: torch.Tensor,
    embeds: torch.Tensor,
) -> None:
    global _TARGET_PREFILL_EMBED_CACHE
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return
    if os.environ.get("FLAN_ML5_MTP_PREFILL_REUSE_EMBED", "1") != "1":
        _TARGET_PREFILL_EMBED_CACHE = None
        return
    if (
        hasattr(torch, "cuda")
        and hasattr(torch.cuda, "is_current_stream_capturing")
        and torch.cuda.is_current_stream_capturing()
    ):
        _TARGET_PREFILL_EMBED_CACHE = None
        return
    if (
        isinstance(input_ids, torch.Tensor)
        and isinstance(embeds, torch.Tensor)
        and input_ids.is_cuda
        and embeds.is_cuda
        and input_ids.dim() == 1
        and embeds.dim() == 2
        and input_ids.is_contiguous()
        and embeds.is_contiguous()
        and input_ids.shape[0] > 16
        and embeds.shape[0] == input_ids.shape[0]
    ):
        _TARGET_PREFILL_EMBED_CACHE = (embed_module, input_ids, embeds)
    else:
        _TARGET_PREFILL_EMBED_CACHE = None


def take_cached_target_prefill_embeds() -> (
    tuple[object, torch.Tensor, torch.Tensor] | None
):
    global _TARGET_PREFILL_EMBED_CACHE
    cached = _TARGET_PREFILL_EMBED_CACHE
    _TARGET_PREFILL_EMBED_CACHE = None
    return cached""",
        marker="def _get_fp8_mqa_4h_ext():",
        desc="flan_ml5_1m: add _get_fp8_mqa_4h_ext, _get_topk_per_row_ext, and target embed cache helpers",
    )

    apply_hunk(
        flan_py,
        old="""def collect_flan_graph_tensor_inventory(
    root: torch.nn.Module | None,
    prefix: str = "",
) -> dict[str, tuple[int, tuple[int, ...], str]]:
    \"\"\"Capture `(data_ptr, shape, dtype)` of every CUDA-graph-backed Flan tensor.\"\"\"
    inventory: dict[str, tuple[int, tuple[int, ...], str]] = {}""",
        new="""def collect_flan_graph_tensor_inventory(
    root: torch.nn.Module | None,
    prefix: str = "",
) -> dict[str, tuple[int, tuple[int, ...], str]]:
    \"\"\"Capture `(data_ptr, shape, dtype)` of every CUDA-graph-backed Flan tensor.\"\"\"
    clear_cached_target_prefill_embeds()
    inventory: dict[str, tuple[int, tuple[int, ...], str]] = {}""",
        marker="clear_cached_target_prefill_embeds()\n    inventory: dict[str, tuple[int, tuple[int, ...], str]] = {}",
        desc="flan_ml5_1m: clear target embed cache on pre-sleep inventory collection",
    )

    # =========================================================================
    # Patch 2: models/mistral/mistral_large5/nvidia/gdp_decode_prep.py
    #   - Env-tunable _MAX_GEMV_BATCH defaulting to 4 (was hardcoded 24)
    # =========================================================================
    gdp_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/gdp_decode_prep.py"
    )
    touched.append(gdp_py)

    apply_hunk(
        gdp_py,
        old="""import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.worker.workspace import current_workspace_manager

_CONV_WIDTH = 4
_MAX_GEMV_BATCH = 24""",
        new="""import os

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.worker.workspace import current_workspace_manager

_CONV_WIDTH = 4
_MAX_GEMV_BATCH = int(os.environ.get("FLAN_ML5_GDP_MAX_GEMV_BATCH") or "4")""",
        marker='FLAN_ML5_GDP_MAX_GEMV_BATCH',
        desc="gdp_decode_prep: make _MAX_GEMV_BATCH env-configurable (default 4)",
    )

    # =========================================================================
    # Patch 3: models/mistral/mistral_large5/nvidia/routed_moe_overlap.py
    #   - Eager prefill Green Context in fork() and fork_routed()
    #   - Opt-in FLAN_ML5_PREFILL_SIDE_EPILOGUE (default "0") in fork() only
    # =========================================================================
    rmo_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/routed_moe_overlap.py"
    )
    touched.append(rmo_py)

    apply_hunk(
        rmo_py,
        old="""        elif not torch.cuda.is_current_stream_capturing():
            self._launch(shortcut, False, False)
        else:
            self.deferred = True""",
        new="""        elif not torch.cuda.is_current_stream_capturing():
            use_prefill_side_epilogue = False
            if (
                os.getenv("FLAN_ML5_PREFILL_MOE_OVERLAP", "0") == "1"
                and isinstance(self.runner._quant_method, _FLAN_FITQ_EXPERTS)
            ):
                num_tokens = shortcut.shape[0]
                prefill_green_sm = int(
                    os.getenv("FLAN_ML5_PREFILL_GREEN_SM_COUNT", "144")
                )
                prefill_green_min_toks = int(
                    os.getenv("FLAN_ML5_PREFILL_GREEN_MIN_TOKENS", "129")
                )
                if prefill_green_sm > 0 and num_tokens >= prefill_green_min_toks:
                    self.fork_stream = _green_side_stream(
                        shortcut.device.index, prefill_green_sm
                    )
                if (
                    os.getenv("FLAN_ML5_PREFILL_SIDE_EPILOGUE", "0") == "1"
                    and self.epilogue is not None
                    and self.runs_side_all_reduce
                    and num_tokens >= prefill_green_min_toks
                ):
                    use_prefill_side_epilogue = True
            self._launch(shortcut, False, use_prefill_side_epilogue)
        else:
            self.deferred = True""",
        marker="FLAN_ML5_PREFILL_GREEN_SM_COUNT",
        desc="routed_moe_overlap: eager prefill Green Context + opt-in side epilogue in fork()",
    )

    apply_hunk(
        rmo_py,
        old="""        elif not torch.cuda.is_current_stream_capturing():
            self._launch(routed_input, False, False)
        else:
            self.deferred = True""",
        new="""        elif not torch.cuda.is_current_stream_capturing():
            if (
                os.getenv("FLAN_ML5_PREFILL_MOE_OVERLAP", "0") == "1"
                and isinstance(self.runner._quant_method, _FLAN_FITQ_EXPERTS)
            ):
                prefill_green_sm = int(
                    os.getenv("FLAN_ML5_PREFILL_GREEN_SM_COUNT", "144")
                )
                prefill_green_min_toks = int(
                    os.getenv("FLAN_ML5_PREFILL_GREEN_MIN_TOKENS", "129")
                )
                if (
                    prefill_green_sm > 0
                    and routed_input.shape[0] >= prefill_green_min_toks
                ):
                    self.fork_stream = _green_side_stream(
                        routed_input.device.index, prefill_green_sm
                    )
            self._launch(routed_input, False, False)
        else:
            self.deferred = True""",
        marker="routed_input.shape[0] >= prefill_green_min_toks",
        desc="routed_moe_overlap: eager prefill Green Context in fork_routed()",
    )

    # =========================================================================
    # Patch 4a: v1/attention/backends/mla/indexer.py
    #   - Fix SM120 _supports_native_decode(next_n) under FLAN_ML5_INDEXER_NATIVE_NEXT_N
    # =========================================================================
    mla_idx_py = _resolve_vllm_file(
        vllm_root, "v1/attention/backends/mla/indexer.py"
    )
    touched.append(mla_idx_py)

    apply_hunk(
        mla_idx_py,
        old="""from dataclasses import dataclass
from typing import Any""",
        new="""import os
from dataclasses import dataclass
from typing import Any""",
        marker="import os\nfrom dataclasses import dataclass",
        desc="mla/indexer: import os",
    )

    apply_hunk(
        mla_idx_py,
        old="""    if current_platform.is_device_capability_family(90):
        return native_next_n_supported(next_n)
    return next_n in (1, 2)""",
        new="""    if current_platform.is_device_capability_family(90) or (
        os.environ.get("FLAN_ML5_INDEXER_NATIVE_NEXT_N", "1") == "1"
        and current_platform.is_device_capability_family(120)
    ):
        return native_next_n_supported(next_n)
    return next_n in (1, 2)""",
        marker="FLAN_ML5_INDEXER_NATIVE_NEXT_N",
        desc="mla/indexer: enable native next_n decode on SM120 in _supports_native_decode",
    )

    # =========================================================================
    # Patch 4b: models/mistral/mistral_large5/nvidia/indexer.py
    #   - Unpadded 4-head indexer Q quant under FLAN_ML5_INDEXER_4H_SM120=1
    # =========================================================================
    ml5_idx_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/indexer.py"
    )
    touched.append(ml5_idx_py)

    apply_hunk(
        ml5_idx_py,
        old="""import math
from typing import Any""",
        new="""import math
import os
from typing import Any""",
        marker="import math\nimport os\nfrom typing import Any",
        desc="nvidia/indexer: import os",
    )

    apply_hunk(
        ml5_idx_py,
        old="""def _padded_indexer_num_heads(num_heads: int) -> int:
    \"\"\"Pad indexer Q head count up to DeepGEMM's supported MQA-logits counts.\"\"\"
    if not is_deep_gemm_supported():
        return num_heads
    return next(
        (h for h in sorted(_DEEP_GEMM_MQA_LOGITS_NUM_HEADS) if h >= num_heads),
        num_heads,
    )""",
        new="""def _padded_indexer_num_heads(num_heads: int) -> int:
    \"\"\"Pad indexer Q head count up to DeepGEMM's supported MQA-logits counts.\"\"\"
    if not is_deep_gemm_supported():
        return num_heads
    return next(
        (h for h in sorted(_DEEP_GEMM_MQA_LOGITS_NUM_HEADS) if h >= num_heads),
        num_heads,
    )


def _use_flan_indexer_4h(n_heads: int, head_dim: int, is_fp8: bool) -> bool:
    \"\"\"Use unpadded 4-head SM120 FP8 MQA indexer path when eligible.\"\"\"
    return (
        os.environ.get("FLAN_ML5_INDEXER_4H_SM120", "1") == "1"
        and is_fp8
        and n_heads == 4
        and head_dim == 128
        and current_platform.is_cuda()
        and not mqa_logits_use_mx_scales()
    )""",
        marker="def _use_flan_indexer_4h(",
        desc="nvidia/indexer: add _use_flan_indexer_4h helper",
    )

    apply_hunk(
        ml5_idx_py,
        old="""        self.n_heads_padded = (
            _padded_indexer_num_heads(self.n_heads) if self.is_fp8 else self.n_heads
        )""",
        new="""        self.n_heads_padded = (
            self.n_heads
            if _use_flan_indexer_4h(self.n_heads, self.head_dim, self.is_fp8)
            else (
                _padded_indexer_num_heads(self.n_heads)
                if self.is_fp8
                else self.n_heads
            )
        )""",
        marker="_use_flan_indexer_4h(self.n_heads, self.head_dim, self.is_fp8)",
        desc="nvidia/indexer: keep n_heads_padded=4 when _use_flan_indexer_4h is active",
    )

    # =========================================================================
    # Patch 4c: model_executor/layers/sparse_attn_indexer.py
    #   - Wire _flan_fp8_mqa_4h_C (decode + prefill) with 4->32 DeepGEMM fallback
    #   - Wire _flan_topk_per_row_C (decode + prefill) under FLAN_ML5_TOPK_SM120=1
    # =========================================================================
    sai_py = _resolve_vllm_file(
        vllm_root, "model_executor/layers/sparse_attn_indexer.py"
    )
    touched.append(sai_py)

    apply_hunk(
        sai_py,
        old="""import math
from functools import partial
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import nn""",
        new="""import math
import os
from functools import partial
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn


def _get_flan_fp8_mqa_4h_ext():
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            _get_fp8_mqa_4h_ext,
        )
        return _get_fp8_mqa_4h_ext()
    except Exception:
        return None


def _get_flan_topk_per_row_ext():
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            _get_topk_per_row_ext,
        )
        return _get_topk_per_row_ext()
    except Exception:
        return None


def _pad_indexer_q_weights_for_deepgemm(
    q: torch.Tensor, weights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    \"\"\"Zero-pad H < 32 (e.g. 4-head SM120 unpadded Q) to 32 heads before any
    DeepGEMM / fused_mqa_topk fallback. Views 1-byte dtypes (float8_e4m3fn) as
    uint8 before F.pad to avoid CUDA NotImplementedError.\"\"\"
    n_heads = q.shape[-2]
    if n_heads < 32:
        pad_h = 32 - n_heads
        if q.element_size() == 1:
            q = F.pad(q.view(torch.uint8), (0, 0, 0, pad_h)).view(q.dtype)
        else:
            q = F.pad(q, (0, 0, 0, pad_h))
        weights = F.pad(weights, (0, pad_h))
    return q, weights


def _is_valid_flan_4h_kv_cache(kv_cache: torch.Tensor) -> bool:
    \"\"\"Validate FP8 paged indexer KV cache layout for fp8_paged_mqa_logits_4h_sm120.

    Supports both contiguous caches and strided BLHNC packed hybrid KV caches
    where stride(0) >= block_size * 132 and is 16-byte aligned.
    \"\"\"
    if (
        kv_cache.dtype != torch.uint8
        or kv_cache.ndim not in (3, 4)
        or kv_cache.shape[1] < 16
        or (kv_cache.shape[1] % 16) != 0
    ):
        return False
    min_block_stride = kv_cache.shape[1] * 132
    if kv_cache.ndim == 4:
        return (
            kv_cache.shape[2] == 1
            and kv_cache.shape[3] == 132
            and kv_cache.stride(1) == 132
            and kv_cache.stride(3) == 1
            and kv_cache.stride(0) >= min_block_stride
            and (kv_cache.stride(0) & 15) == 0
        )
    return (
        kv_cache.shape[2] == 132
        and kv_cache.stride(1) == 132
        and kv_cache.stride(2) == 1
        and kv_cache.stride(0) >= min_block_stride
        and (kv_cache.stride(0) & 15) == 0
    )


def _use_flan_topk_decode_sm120() -> bool:
    raw = os.environ.get("FLAN_ML5_TOPK_DECODE_SM120")
    if raw is None or raw == "":
        raw = os.environ.get("FLAN_ML5_TOPK_SM120") or "1"
    return raw == "1"


def _use_flan_topk_prefill_sm120() -> bool:
    raw = os.environ.get("FLAN_ML5_TOPK_PREFILL_SM120")
    if raw is None or raw == "":
        raw = os.environ.get("FLAN_ML5_TOPK_SM120") or "1"
    return raw == "1"


def _call_flan_topk_prefill_sm120(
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
        marker="def _pad_indexer_q_weights_for_deepgemm(",
        desc="sparse_attn_indexer: add Wave B7 4H MQA + strided BLHNC + SM120 top-k helpers",
    )

    apply_hunk(
        sai_py,
        old="""                fused_mqa_topk_prefill(
                    q_slice,
                    k_quant,
                    fused_mqa_topk_key_scales(k_scale),
                    prefill_weights[row_start:row_end],
                    cu_seqlen_ks,
                    cu_seqlen_ke,
                    topk_indices,
                )""",
        new="""                _q_fused, _w_fused = _pad_indexer_q_weights_for_deepgemm(
                    q_slice, prefill_weights[row_start:row_end]
                )
                fused_mqa_topk_prefill(
                    _q_fused,
                    k_quant,
                    fused_mqa_topk_key_scales(k_scale),
                    _w_fused,
                    cu_seqlen_ks,
                    cu_seqlen_ke,
                    topk_indices,
                )""",
        marker="_q_fused, _w_fused = _pad_indexer_q_weights_for_deepgemm(",
        desc="sparse_attn_indexer: defense-in-depth 4->32 pad before fused_mqa_topk_prefill",
    )

    apply_hunk(
        sai_py,
        old="""                    else:
                        q_scale_rows, chunk_weights = mqa_logits_mx_inputs(
                            q_slice_cast[rows],
                            q_scale_slice[rows] if q_scale_slice is not None else None,
                            prefill_weights[tokens],
                            logits_dtype,
                        )
                        row_ends = cu_seqlen_ke[rows] - cu_seqlen_ks[rows]
                        logits = fp8_fp4_mqa_logits(
                            (q_slice_cast[rows], q_scale_rows),
                            (k_quant_cast, k_scale_cast),
                            chunk_weights,
                            cu_seqlen_ks[rows],
                            cu_seqlen_ke[rows],
                            chunk.max_seqlen_k,
                            logits_dtype=logits_dtype,
                        )
                        # DeepSelect ranks the bf16 logits in place of their exact
                        # fp32 copy; fp32 logits keep the per-row top-k.
                        use_deep_select = get_indexer_topk(
                            topk_backend
                        ).prefill_takes_bf16_logits(
                            logits, topk_tokens, prefill_dcp_world_size
                        )
                        if not use_deep_select:
                            logits = as_fp32_logits(logits, row_ends)""",
        new="""                    else:
                        q_rows = q_slice_cast[rows]
                        row_ends = cu_seqlen_ke[rows] - cu_seqlen_ks[rows]
                        _flan_4h_prefill_ext = None
                        if (
                            os.environ.get("FLAN_ML5_INDEXER_4H_PREFILL_SM120", "1")
                            == "1"
                            and current_platform.is_cuda()
                            and not use_fp4_cache
                            and not mqa_logits_use_mx_scales()
                            and logits_dtype == torch.float32
                            and q_rows.shape[1] == 4
                            and q_rows.shape[2] == 128
                        ):
                            _cand_ext = _get_flan_fp8_mqa_4h_ext()
                            if _cand_ext is not None and hasattr(
                                _cand_ext, "fp8_mqa_logits_4h_prefill_sm120"
                            ):
                                _flan_4h_prefill_ext = _cand_ext
                        if _flan_4h_prefill_ext is not None:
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
                            use_deep_select = False
                        else:
                            _q_dg, _w_dg = _pad_indexer_q_weights_for_deepgemm(
                                q_rows, prefill_weights[tokens]
                            )
                            q_scale_rows, chunk_weights = mqa_logits_mx_inputs(
                                _q_dg,
                                q_scale_slice[rows]
                                if q_scale_slice is not None
                                else None,
                                _w_dg,
                                logits_dtype,
                            )
                            logits = fp8_fp4_mqa_logits(
                                (_q_dg, q_scale_rows),
                                (k_quant_cast, k_scale_cast),
                                chunk_weights,
                                cu_seqlen_ks[rows],
                                cu_seqlen_ke[rows],
                                chunk.max_seqlen_k,
                                logits_dtype=logits_dtype,
                            )
                            # DeepSelect ranks the bf16 logits in place of their exact
                            # fp32 copy; fp32 logits keep the per-row top-k.
                            use_deep_select = get_indexer_topk(
                                topk_backend
                            ).prefill_takes_bf16_logits(
                                logits, topk_tokens, prefill_dcp_world_size
                            )
                            if not use_deep_select:
                                logits = as_fp32_logits(logits, row_ends)""",
        marker="fp8_mqa_logits_4h_prefill_sm120",
        desc="sparse_attn_indexer: wire SM120 4H prefill MQA logits + 4->32 DeepGEMM fallback",
    )

    apply_hunk(
        sai_py,
        old="""                    if use_deep_select:
                        deep_select_topk(
                            logits,
                            topk_tokens,
                            end=row_ends,
                            output_idx=topk_indices[rows],
                            mask_out_of_range=True,
                        )
                    else:
                        get_indexer_topk(topk_backend).forward_prefill(
                            logits,
                            row_starts,
                            row_ends,
                            topk_indices[rows],
                            topk_tokens,
                        )""",
        new="""                    if use_deep_select:
                        deep_select_topk(
                            logits,
                            topk_tokens,
                            end=row_ends,
                            output_idx=topk_indices[rows],
                            mask_out_of_range=True,
                        )
                    else:
                        _flan_topk_prefill_ext = None
                        if (
                            _use_flan_topk_prefill_sm120()
                            and topk_backend == "per_row"
                            and prefill_dcp_world_size == 1
                            and logits.dtype == torch.float32
                            and 1 <= topk_tokens <= 4096
                        ):
                            _cand_tk = _get_flan_topk_per_row_ext()
                            if _cand_tk is not None and hasattr(
                                _cand_tk, "top_k_per_row_prefill_sm120"
                            ):
                                _flan_topk_prefill_ext = _cand_tk
                        if _flan_topk_prefill_ext is not None:
                            _call_flan_topk_prefill_sm120(
                                _flan_topk_prefill_ext,
                                logits,
                                row_starts,
                                row_ends,
                                topk_indices[rows],
                                topk_tokens,
                            )
                        else:
                            get_indexer_topk(topk_backend).forward_prefill(
                                logits,
                                row_starts,
                                row_ends,
                                topk_indices[rows],
                                topk_tokens,
                            )""",
        marker="_flan_topk_prefill_ext = _cand_tk",
        desc="sparse_attn_indexer: wire SM120 prefill top_k_per_row_prefill_sm120",
    )

    apply_hunk(
        sai_py,
        old="""            if ranges:
                padded_q_scale, decode_weights = mqa_logits_mx_inputs(
                    padded_q_quant_cast,
                    padded_q_scale,
                    weights[:num_padded_tokens],
                    logits_dtype,
                )
                for start, end in ranges:
                    _varlen_decode_rows(
                        padded_q_quant_cast,
                        padded_q_scale,
                        decode_weights,
                        kv_cache,
                        decode_metadata,
                        max_model_len,
                        attn_metadata_narrowed.max_seq_len,
                        topk_backend,
                        topk_tokens,
                        topk_indices_buffer,
                        candidate_blocks,
                        candidate_block_size,
                        candidate_write,
                        logits_dtype,
                        start,
                        end,
                    )""",
        new="""            if ranges:
                _q_vl, _w_vl = _pad_indexer_q_weights_for_deepgemm(
                    padded_q_quant_cast, weights[:num_padded_tokens]
                )
                padded_q_scale, decode_weights = mqa_logits_mx_inputs(
                    _q_vl,
                    padded_q_scale,
                    _w_vl,
                    logits_dtype,
                )
                for start, end in ranges:
                    _varlen_decode_rows(
                        _q_vl,
                        padded_q_scale,
                        decode_weights,
                        kv_cache,
                        decode_metadata,
                        max_model_len,
                        attn_metadata_narrowed.max_seq_len,
                        topk_backend,
                        topk_tokens,
                        topk_indices_buffer,
                        candidate_blocks,
                        candidate_block_size,
                        candidate_write,
                        logits_dtype,
                        start,
                        end,
                    )""",
        marker="_q_vl, _w_vl = _pad_indexer_q_weights_for_deepgemm(",
        desc="sparse_attn_indexer: defense-in-depth 4->32 pad before _varlen_decode_rows",
    )

    apply_hunk(
        sai_py,
        old="""        else:
            padded_q_scale, decode_weights = mqa_logits_mx_inputs(
                padded_q_quant_cast,
                padded_q_scale,
                weights[:num_padded_tokens],
                logits_dtype,
            )
            logits = fp8_fp4_paged_mqa_logits(
                (padded_q_quant_cast, padded_q_scale),
                kv_cache,
                decode_weights,
                seq_lens,
                decode_metadata.block_table,
                decode_metadata.schedule_metadata,
                max_model_len=decode_width,
                logits_dtype=logits_dtype,
                indices=decode_metadata.indices,
            )
            # Keeping bf16 halves top-k/candidate reads. SM100 decode is varlen:
            # one context length per row.
            if dcp_world_size != 1 or not get_indexer_topk(
                topk_backend
            ).takes_bf16_logits(logits, topk_tokens, logits.shape[0]):
                logits = as_fp32_logits(logits, seq_lens.view(-1))""",
        new="""        else:
            _flan_4h_decode_ext = None
            if (
                os.environ.get("FLAN_ML5_INDEXER_4H_SM120", "1") == "1"
                and current_platform.is_cuda()
                and not use_fp4_cache
                and not mqa_logits_use_mx_scales()
                and logits_dtype == torch.float32
                and padded_q_quant_cast.shape[2] == 4
                and padded_q_quant_cast.shape[3] == 128
                and 1 <= next_n <= 4
                and not needs_padded_path
                and decode_metadata.indices is None
                and _is_valid_flan_4h_kv_cache(kv_cache)
            ):
                _cand_ext = _get_flan_fp8_mqa_4h_ext()
                if _cand_ext is not None and hasattr(
                    _cand_ext, "fp8_paged_mqa_logits_4h_sm120"
                ):
                    _flan_4h_decode_ext = _cand_ext
            if _flan_4h_decode_ext is not None:
                _logits_w = decode_width
                if (
                    candidate_blocks is None
                    and decode_metadata.global_seq_lens is None
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    _logits_w = min(
                        decode_width,
                        max(
                            64,
                            ((int(attn_metadata_narrowed.max_seq_len) + 127) // 64)
                            * 64,
                        ),
                    )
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
                )
            else:
                _q_dg, _w_dg = _pad_indexer_q_weights_for_deepgemm(
                    padded_q_quant_cast, weights[:num_padded_tokens]
                )
                padded_q_scale, decode_weights = mqa_logits_mx_inputs(
                    _q_dg,
                    padded_q_scale,
                    _w_dg,
                    logits_dtype,
                )
                logits = fp8_fp4_paged_mqa_logits(
                    (_q_dg, padded_q_scale),
                    kv_cache,
                    decode_weights,
                    seq_lens,
                    decode_metadata.block_table,
                    decode_metadata.schedule_metadata,
                    max_model_len=decode_width,
                    logits_dtype=logits_dtype,
                    indices=decode_metadata.indices,
                )
                # Keeping bf16 halves top-k/candidate reads. SM100 decode is varlen:
                # one context length per row.
                if dcp_world_size != 1 or not get_indexer_topk(
                    topk_backend
                ).takes_bf16_logits(logits, topk_tokens, logits.shape[0]):
                    logits = as_fp32_logits(logits, seq_lens.view(-1))""",
        marker="_flan_4h_decode_ext.fp8_paged_mqa_logits_4h_sm120(",
        desc="sparse_attn_indexer: wire SM120 4H decode MQA logits + 4->32 DeepGEMM fallback",
    )

    apply_hunk(
        sai_py,
        old="""        # The backend comes from the layer (config is only readable at model
        # construction); dispatchers are cached per backend.
        get_indexer_topk(topk_backend)(
            logits,
            seq_lens,
            next_n,
            topk_indices,
            topk_tokens,
            attn_metadata_narrowed.max_seq_len,
        )""",
        new="""        _flan_topk_decode_ext = None
        if (
            _use_flan_topk_decode_sm120()
            and topk_backend == "per_row"
            and dcp_world_size == 1
            and logits.dtype == torch.float32
            and 1 <= topk_tokens <= 4096
        ):
            _cand_tk = _get_flan_topk_per_row_ext()
            if _cand_tk is not None and hasattr(
                _cand_tk, "top_k_per_row_decode_sm120"
            ):
                _flan_topk_decode_ext = _cand_tk
        if _flan_topk_decode_ext is not None:
            _flan_topk_decode_ext.top_k_per_row_decode_sm120(
                logits,
                seq_lens.contiguous(),
                next_n,
                topk_indices,
                topk_tokens,
            )
        else:
            # The backend comes from the layer (config is only readable at model
            # construction); dispatchers are cached per backend.
            get_indexer_topk(topk_backend)(
                logits,
                seq_lens,
                next_n,
                topk_indices,
                topk_tokens,
                attn_metadata_narrowed.max_seq_len,
            )""",
        marker="top_k_per_row_decode_sm120",
        desc="sparse_attn_indexer: wire SM120 decode top_k_per_row_decode_sm120",
    )

    # =========================================================================
    # Patch 5a: models/mistral/mistral_large5/nvidia/model.py
    #   - Cache target prefill HBM embeddings for MTP cache-only prefill reuse
    # =========================================================================
    model_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/model.py"
    )
    touched.append(model_py)

    apply_hunk(
        model_py,
        old="""    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)""",
        new="""    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.embed_tokens(input_ids)
        try:
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                set_cached_target_prefill_embeds,
            )
            set_cached_target_prefill_embeds(self.embed_tokens, input_ids, out)
        except Exception:
            pass
        return out""",
        marker="set_cached_target_prefill_embeds(self.embed_tokens, input_ids, out)",
        desc="model.py: cache target prefill embeddings in MistralLarge5Model.embed_input_ids",
    )

    # =========================================================================
    # Patch 5b: v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py
    #   - Consume & clear target prefill HBM embeddings in eager cache-only MTP
    #     prefill, gathering ONLY exact boundary / short-request tokens
    # =========================================================================
    spec_py = _resolve_vllm_file(
        vllm_root,
        "v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py",
    )
    touched.append(spec_py)

    apply_hunk(
        spec_py,
        old="""from typing import Any

import torch""",
        new="""import os
from typing import Any

import torch


def _take_flan_target_prefill_embeds() -> (
    tuple[object, torch.Tensor, torch.Tensor] | None
):
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            take_cached_target_prefill_embeds,
        )
        return take_cached_target_prefill_embeds()
    except Exception:
        return None


def _clear_flan_target_prefill_embeds() -> None:
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            clear_cached_target_prefill_embeds,
        )
        clear_cached_target_prefill_embeds()
    except Exception:
        pass


def _is_text_only_mm_inputs(mm_inputs: Any) -> bool:
    \"\"\"Return True when the step has no multimodal embeddings (None or empty list
    on VISION=1 multimodal models processing text-only prompts).\"\"\"
    if mm_inputs is None:
        return True
    if isinstance(mm_inputs, tuple) and len(mm_inputs) >= 1:
        mm_embeds = mm_inputs[0]
        return mm_embeds is None or len(mm_embeds) == 0
    return False


def _compute_mtp_embed_override_positions(
    num_scheduled_tokens: Any,
    num_reqs: int,
    num_tokens: int,
    num_speculative_steps: int,
) -> list[int] | None:
    \"\"\"Return the exact token indices in `[0, num_tokens)` whose MTP prefill
    input_ids cannot be guaranteed equal to `target_input_ids[i + 1]`:
    - P1-C invariant: only decode/verify requests (`n <= 1 + num_speculative_steps`)
      can have draft/rejected tokens, and ALL `n` tokens of those requests are
      re-embedded; pure prefill requests (`n > 1 + num_speculative_steps`) never
      have draft/rejected tokens, so ONLY their final token `q_end - 1` needs
      re-embedding (100% bit-exact with zero GPU->CPU sync).
    Returns None if layout does not match `num_tokens` or reuse would not save
    >= 50% of embedding gathers.\"\"\"
    if num_reqs <= 0 or num_tokens <= 16 or num_scheduled_tokens is None:
        return None
    if len(num_scheduled_tokens) < num_reqs:
        return None
    short_thresh = 1 + max(0, int(num_speculative_steps))
    overrides: list[int] = []
    pos = 0
    for r in range(num_reqs):
        n = int(num_scheduled_tokens[r])
        if n <= 0:
            return None
        if n <= short_thresh:
            overrides.extend(range(pos, pos + n))
        else:
            overrides.append(pos + n - 1)
        pos += n
    if pos != num_tokens:
        return None
    if not overrides or len(overrides) * 2 >= num_tokens:
        return None
    return overrides


def _try_reuse_target_prefill_embeds(
    speculator: Any,
    reuse_ctx: tuple[
        tuple[object, torch.Tensor, torch.Tensor] | None, Any
    ] | None,
    num_reqs: int,
    num_tokens: int,
) -> torch.Tensor | None:
    if (
        reuse_ctx is None
        or os.environ.get("FLAN_ML5_MTP_PREFILL_REUSE_EMBED", "1") != "1"
        or num_tokens <= 16
    ):
        return None
    cached, input_batch = reuse_ctx
    if cached is None or input_batch is None:
        return None
    cached_embed_mod, cached_ids, cached_embeds = cached
    mtp_inner = getattr(speculator.model, "model", None)
    mtp_embed_mod = getattr(mtp_inner, "embed_tokens", None)
    if mtp_embed_mod is None or mtp_embed_mod is not cached_embed_mod:
        return None
    target_ids = getattr(input_batch, "input_ids", None)
    if (
        not isinstance(target_ids, torch.Tensor)
        or not isinstance(cached_ids, torch.Tensor)
        or not isinstance(cached_embeds, torch.Tensor)
    ):
        return None
    if (
        not target_ids.is_contiguous()
        or not cached_ids.is_contiguous()
        or not cached_embeds.is_contiguous()
        or target_ids.device != cached_ids.device
        or target_ids.data_ptr() != cached_ids.data_ptr()
        or cached_ids.shape[0] != num_tokens
        or cached_embeds.shape[0] != num_tokens
        or cached_embeds.dtype != speculator.dtype
        or cached_embeds.shape[1] != speculator.hidden_size
    ):
        return None
    overrides = _compute_mtp_embed_override_positions(
        getattr(input_batch, "num_scheduled_tokens", None),
        num_reqs,
        num_tokens,
        getattr(speculator, "num_speculative_steps", 0),
    )
    if overrides is None:
        return None
    if speculator.supports_mm_inputs and speculator.inputs_embeds is not None:
        dst = speculator.inputs_embeds[:num_tokens]
    else:
        dst = torch.empty(
            (num_tokens, cached_embeds.shape[1]),
            dtype=cached_embeds.dtype,
            device=cached_embeds.device,
        )
    dst[: num_tokens - 1].copy_(cached_embeds[1:num_tokens])
    idx_t = torch.tensor(overrides, dtype=torch.long, device=dst.device)
    boundary_ids = speculator.input_buffers.input_ids.index_select(0, idx_t)
    boundary_embeds = speculator.model.embed_input_ids(boundary_ids)
    dst.index_copy_(0, idx_t, boundary_embeds)
    return dst""",
        marker="def _try_reuse_target_prefill_embeds(",
        desc="speculator: add Target->MTP prefill HBM embedding reuse helpers",
    )

    apply_hunk(
        spec_py,
        old="""        self.on_prefill_begin(num_reqs)
        if prefill_batch_desc.cg_mode == CUDAGraphMode.FULL:
            # Replay the full graph for draft prefill.
            assert self.prefill_cudagraph_manager is not None
            self.prefill_cudagraph_manager.run_fullgraph(prefill_batch_desc)
        else:
            # The target model's attention metadata and slot mappings
            # can directly be used for draft prefill, because of the
            # identical batch shape and KV cache layout.
            self._prefill(
                num_reqs,
                prefill_batch_desc.num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=prefill_batch_desc.cg_mode,
                mm_inputs=mm_inputs,
                skip_sample=num_speculative_tokens == 0,
                dummy_run=dummy_run,
                is_profile=is_profile,
            )
        self.on_prefill_end(num_reqs)""",
        new="""        _target_embed_cache = _take_flan_target_prefill_embeds()
        try:
            self.on_prefill_begin(num_reqs)
            if prefill_batch_desc.cg_mode == CUDAGraphMode.FULL:
                # Replay the full graph for draft prefill.
                assert self.prefill_cudagraph_manager is not None
                self.prefill_cudagraph_manager.run_fullgraph(prefill_batch_desc)
            else:
                # The target model's attention metadata and slot mappings
                # can directly be used for draft prefill, because of the
                # identical batch shape and KV cache layout.
                self._prefill(
                    num_reqs,
                    prefill_batch_desc.num_tokens,
                    attn_metadata,
                    slot_mappings,
                    num_tokens_across_dp=num_tokens_across_dp,
                    cudagraph_runtime_mode=prefill_batch_desc.cg_mode,
                    mm_inputs=mm_inputs,
                    skip_sample=num_speculative_tokens == 0,
                    dummy_run=dummy_run,
                    is_profile=is_profile,
                    _reuse_target_embeds_ctx=(
                        (_target_embed_cache, input_batch)
                        if _target_embed_cache is not None
                        else None
                    ),
                )
            self.on_prefill_end(num_reqs)
        finally:
            _target_embed_cache = None
            _clear_flan_target_prefill_embeds()""",
        marker="_target_embed_cache = _take_flan_target_prefill_embeds()",
        desc="speculator: pop & clear target prefill embed cache in propose()",
    )

    apply_hunk(
        spec_py,
        old="""    def _prefill(
        self,
        num_reqs: int,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        skip_sample: bool = False,
        dummy_run: bool = False,
        is_profile: bool = False,
    ) -> None:""",
        new="""    def _prefill(
        self,
        num_reqs: int,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        skip_sample: bool = False,
        dummy_run: bool = False,
        is_profile: bool = False,
        _reuse_target_embeds_ctx: tuple[
            tuple[object, torch.Tensor, torch.Tensor] | None, Any
        ] | None = None,
    ) -> None:""",
        marker="_reuse_target_embeds_ctx: tuple[",
        desc="speculator: accept optional _reuse_target_embeds_ctx in _prefill()",
    )

    apply_hunk(
        spec_py,
        old="""                inputs_embeds = None
                if self.supports_mm_inputs:
                    if self.inputs_embeds is None:
                        raise RuntimeError(
                            "TargetDependentARSpeculator._prefill: missing inputs_embeds"
                        )
                    mm_embeds, is_mm_embed = mm_inputs or (None, None)
                    num_input_tokens = (
                        is_mm_embed.shape[0]
                        if is_mm_embed is not None
                        else num_tokens
                    )
                    self.inputs_embeds[:num_input_tokens] = (
                        self.model.embed_input_ids(
                            input_buffers.input_ids[:num_input_tokens],
                            multimodal_embeddings=mm_embeds,
                            is_multimodal=is_mm_embed,
                        )
                    )
                    inputs_embeds = self.inputs_embeds[:num_tokens]""",
        new="""                inputs_embeds = None
                if _is_text_only_mm_inputs(mm_inputs) and _reuse_target_embeds_ctx is not None:
                    inputs_embeds = _try_reuse_target_prefill_embeds(
                        self, _reuse_target_embeds_ctx, num_reqs, num_tokens
                    )
                if inputs_embeds is None and self.supports_mm_inputs:
                    if self.inputs_embeds is None:
                        raise RuntimeError(
                            "TargetDependentARSpeculator._prefill: missing inputs_embeds"
                        )
                    mm_embeds, is_mm_embed = mm_inputs or (None, None)
                    num_input_tokens = (
                        is_mm_embed.shape[0]
                        if is_mm_embed is not None
                        else num_tokens
                    )
                    self.inputs_embeds[:num_input_tokens] = (
                        self.model.embed_input_ids(
                            input_buffers.input_ids[:num_input_tokens],
                            multimodal_embeddings=mm_embeds,
                            is_multimodal=is_mm_embed,
                        )
                    )
                    inputs_embeds = self.inputs_embeds[:num_tokens]""",
        marker="inputs_embeds = _try_reuse_target_prefill_embeds(",
        desc="speculator: reuse target HBM embeds in eager cache-only MTP _prefill()",
    )

    # =========================================================================
    # Patch 5c: v1/worker/gpu/model_runner.py
    #   - Guarantee _TARGET_PREFILL_EMBED_CACHE is cleared on execute_model
    #     start/dummy_run/exception and on every sample_tokens exit/exception
    # =========================================================================
    mr_py = _resolve_vllm_file(
        vllm_root, "v1/worker/gpu/model_runner.py"
    )
    touched.append(mr_py)

    apply_hunk(
        mr_py,
        old="""    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
        context_len: int = 0,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors | None:""",
        new="""    @staticmethod
    def _clear_flan_target_prefill_embeds() -> None:
        try:
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                clear_cached_target_prefill_embeds,
            )
            clear_cached_target_prefill_embeds()
        except Exception:
            pass

    def _maybe_cache_flan_target_inputs_embeds(
        self,
        input_batch: InputBatch,
        inputs_embeds: torch.Tensor | None,
        scheduled_encoder_inputs: Any,
    ) -> None:
        if (
            inputs_embeds is None
            or bool(scheduled_encoder_inputs)
            or self.model_config.enable_prompt_embeds
        ):
            self._clear_flan_target_prefill_embeds()
            return
        nt = int(input_batch.num_tokens)
        if nt <= 16 or inputs_embeds.shape[0] < nt or input_batch.input_ids.shape[0] < nt:
            self._clear_flan_target_prefill_embeds()
            return
        lm = getattr(self.model, "language_model", self.model)
        embed_mod = getattr(getattr(lm, "model", None), "embed_tokens", None)
        if embed_mod is None:
            return
        try:
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                set_cached_target_prefill_embeds,
            )
            set_cached_target_prefill_embeds(
                embed_mod,
                input_batch.input_ids[:nt],
                inputs_embeds[:nt],
            )
        except Exception:
            pass

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
        context_len: int = 0,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors | None:
        self._clear_flan_target_prefill_embeds()
        try:
            res = self._execute_model_waveb7_impl(
                scheduler_output,
                intermediate_tensors=intermediate_tensors,
                dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                is_profile=is_profile,
                context_len=context_len,
                valid_dummy_state_slots=valid_dummy_state_slots,
                randomize_inputs=randomize_inputs,
            )
            if dummy_run:
                self._clear_flan_target_prefill_embeds()
            return res
        except BaseException:
            self._clear_flan_target_prefill_embeds()
            raise

    @torch.inference_mode()
    def _execute_model_waveb7_impl(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
        context_len: int = 0,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors | None:""",
        marker="def _execute_model_waveb7_impl(",
        desc="model_runner: clear target prefill embed cache on execute_model start/dummy/error",
    )

    apply_hunk(
        mr_py,
        old="""    @torch.inference_mode()
    @step_eplb_after()
    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> AsyncModelRunnerOutput | ModelRunnerOutput | None:""",
        new="""    @torch.inference_mode()
    @step_eplb_after()
    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> AsyncModelRunnerOutput | ModelRunnerOutput | None:
        try:
            return self._sample_tokens_waveb7_impl(grammar_output)
        finally:
            self._clear_flan_target_prefill_embeds()

    @torch.inference_mode()
    def _sample_tokens_waveb7_impl(
        self, grammar_output: GrammarOutput | None
    ) -> AsyncModelRunnerOutput | ModelRunnerOutput | None:""",
        marker="def _sample_tokens_waveb7_impl(",
        desc="model_runner: clear target prefill embed cache in sample_tokens finally:",
    )

    apply_hunk(
        mr_py,
        old="""                with self.ec_connector.maybe_get_output(
                    scheduler_output
                ) as ec_connector_output:
                    inputs_embeds = self.model_state.prepare_inputs_embeds(
                        scheduled_encoder_inputs, input_batch, self.req_states
                    )""",
        new="""                with self.ec_connector.maybe_get_output(
                    scheduler_output
                ) as ec_connector_output:
                    inputs_embeds = self.model_state.prepare_inputs_embeds(
                        scheduled_encoder_inputs, input_batch, self.req_states
                    )
                self._maybe_cache_flan_target_inputs_embeds(
                    input_batch, inputs_embeds, scheduled_encoder_inputs
                )""",
        marker="self._maybe_cache_flan_target_inputs_embeds(",
        desc="model_runner: cache VISION=1 text-only target inputs_embeds for MTP reuse",
    )

    return touched


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply Wave B7 patches to vLLM")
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
    print(f"All {len(touched)} Wave B7 target files compiled cleanly.")


if __name__ == "__main__":
    main()
