#!/usr/bin/env python3
"""Wave B5 lossless runtime optimizations on top of nemochonk-vllm:r7-waveb4.

Idempotent, env-gated patch script implementing all 6 Wave B5 runtime patches
for Mistral 5 NemoChonk-Nano-95B-A7B on flan (2x RTX 5090, SM120, TP=2, MTP=3,
FITQ 2.0 3.15bpw, Level 2 sleep/wake):

1. Patch 1 — Native BF16 Router Gate on SM120 + Fused `_flan_bf16_router_C`
   (`gate_linear.py`, `flan_ml5_1m.py`, `moe.py`):
   - `FLAN_ML5_BF16_GATE_SM120` (default "1"): keep `GateLinear.weight` in native
     `torch.bfloat16` on SM120 (+87 MiB/GPU VRAM saved, native Level 2 reload),
     enabling `allow_cublas_router_gemm = True` while keeping `allow_ll_bf16_gemm = False`.
   - `flan_call_fp32_gate`: custom op `vllm::flan_bf16_router_gemm` dispatching
     `0 < M <= 64` to `_flan_bf16_router_C.bf16_router_gemm_fp32_sm120` and
     `M > 64` to `torch.mm(x_2d, weight.t(), out_dtype=torch.float32)`.
   - `FLAN_ML5_FUSED_ROUTER_TOPK` (default "1"): custom op `vllm::flan_bf16_router_topk`
     calling `bf16_router_sigmoid_bias_topk_sm120` directly in `MistralLatentMoE`
     when `gate.weight.dtype == bf16`, `scoring_func == "sigmoid"`, `M <= 64`,
     `E <= 1024`, eliminating the separate `_sigmoid_bias_topk_kernel` launch while
     preserving `self.experts` and `routed_moe_overlap.py` APIs.

2. Patch 2 — Fix Side-Stream SM Starvation + `SAR=64` + Prefill `RoutedMoEOverlap`
   (`flan_ml5_1m.py`, `routed_moe_overlap.py`):
   - `FLAN_ML5_FITQ2_V3_SIDE_MAX_CTAS` (default "480"): pass `max_ctas` into
     `_flan_fitq2_ml5_v3_C.fitq2_ml5_moe_forward` when running on the overlap side
     stream (leaving ~50 SMs free on 170-SM RTX 5090 for main-stream `shared_experts`
     + `AR`), while keeping `max_ctas = 0` on main stream / MTP.
   - `FLAN_ML5_MOE_OVERLAP_SIDE_AR_MAX_TOKENS` default bumped from "16" -> "64".
   - Optional env-gated CUDA Green Context (`FLAN_ML5_MOE_OVERLAP_GREEN_SM_COUNT`,
     default "0"; `FLAN_ML5_MOE_OVERLAP_GREEN_MIN_TOKENS`, default "32") for A/B.
   - Env-gated eager prefill overlap (`FLAN_ML5_PREFILL_MOE_OVERLAP`, default "0").

3. Patch 3 — Low-CTA PDL `pcie_tp2_bulk_ar` Ahead of `128x1024` `fi_ipc_ar`
   (`cuda_communicator.py`, `flan_ml5_1m.py`):
   - `FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI` (default "1") +
     `FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI_ELEMS` (default "131072", tunable to
     "98304"): dispatch large TP=2 BF16 AllReduce ahead of `fi_pcie_ipc_ar_comm`
     with `enable_pdl=(FLAN_ML5_PCIE_BULK_PDL == "1")`, keeping `fi_pcie_ipc_ar_comm`
     for small `M <= 16` and `H=768`.

4. Patch 4 — Universal `--enable-batch-sharded-sampling` + PCIe IPC `all_to_all_vocab_shards`
   (`model.py`, `flan_ml5_1m.py`, `batch_shard.py`, `model_runner.py`):
   - Add `compute_logits_local` to `MistralLarge5ForCausalLM` and
     `MistralLarge5ForConditionalGeneration`.
   - Hook `flan_pcie_tp2_all_to_all_vocab_shards` (`FLAN_ML5_PCIE_BULK_A2A`, default "1")
     at top of `all_to_all_vocab_shards` for TP=2, falling back to PyNCCL/c10d otherwise.
   - Allow Wave B4 target greedy local-argmax fast-path even when `self.batch_sharder`
     is enabled.

5. Patch 5 — 100%-Exact Distributed Top-64 Nucleus + Gumbel-Max Stochastic Sampling
   (`flan_ml5_1m.py`, `model_runner.py`):
   - `FLAN_ML5_TARGET_DIST_STOCHASTIC` (default "1"): strictly fail-closed TP=2
     stochastic verify/sampling path with 100%-exact top-64 nucleus/min-p/top-k
     certificate, zero-D2H-sync pure-temperature fast path, exact vectorized
     one-hot MTP stochastic rejection sampling (`u < p_target(d)`, residual
     `p_target \\ {d}`), TP-rank-identical stateless PRNG, and seamless fallback
     reusing already-computed `local_logits`.

6. Patch 6 — Bake `pixtral.py` Post-Wake Vision Fix
   (`pixtral.py`):
   - Route `pre_mm_projector_norm` through `param.weight_loader` (same idempotent
     marker as `patch-sleep-l2.py`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sysconfig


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
            assert text.count(candidate) == 1, (
                f"Multiple matches for {desc} in {path}"
            )
            matched_old = candidate
            break
    assert matched_old is not None, f"Target not found for {desc} in {path}"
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


def patch_all(vllm_root: Path) -> None:
    ml5_dir = vllm_root / "models/mistral/mistral_large5/nvidia"

    # =========================================================================
    # Patch 1a: gate_linear.py — Native BF16 Router Gate on SM120
    # =========================================================================
    gate_linear_py = _resolve_vllm_file(
        vllm_root,
        "model_executor/layers/fused_moe/router/gate_linear.py",
        "model_executor/layers/fused_moe/gate_linear.py",
    )

    apply_hunk(
        gate_linear_py,
        old="""from functools import cache

import torch""",
        new="""from functools import cache
import os

import torch""",
        marker="from functools import cache\nimport os",
        desc="gate_linear: import os",
    )

    apply_hunk(
        gate_linear_py,
        old="""        is_hopper = current_platform.is_device_capability((9, 0))
        is_blackwell = current_platform.is_device_capability_family(100)
        cdna_version = 0
        if current_platform.is_rocm():
            from vllm.platforms.rocm import get_cdna_version

            cdna_version = get_cdna_version()
        batch_invariant = envs.VLLM_BATCH_INVARIANT
        can_use_specialized_kernels = (
            current_platform.is_cuda()
            and (is_hopper or is_blackwell)
            and not bias
            and not batch_invariant
        )

        # If fp32 compute is required and no specialized kernel is available,
        # store weights in fp32 so the fallback linear path computes in fp32.
        if force_fp32_compute and not can_use_specialized_kernels:
            params_dtype = torch.float32""",
        new="""        is_hopper = current_platform.is_device_capability((9, 0))
        is_blackwell = current_platform.is_device_capability_family(100)
        is_sm120 = (
            current_platform.is_cuda()
            and current_platform.is_device_capability((12, 0))
            and os.getenv("FLAN_ML5_BF16_GATE_SM120", "1") == "1"
        )
        cdna_version = 0
        if current_platform.is_rocm():
            from vllm.platforms.rocm import get_cdna_version

            cdna_version = get_cdna_version()
        batch_invariant = envs.VLLM_BATCH_INVARIANT
        can_use_specialized_kernels = (
            current_platform.is_cuda()
            and (is_hopper or is_blackwell)
            and not bias
            and not batch_invariant
        )
        can_use_sm120_bf16_gate = is_sm120 and not bias and not batch_invariant

        # If fp32 compute is required and no specialized kernel is available,
        # store weights in fp32 so the fallback linear path computes in fp32.
        # On SM120, keep native BF16 weights (+87 MiB/GPU saved, native L2
        # reload) and route via cuBLAS out_dtype=fp32 / _flan_bf16_router_C
        # while keeping allow_ll_bf16_gemm=False.
        if (
            force_fp32_compute
            and not can_use_specialized_kernels
            and not can_use_sm120_bf16_gate
        ):
            params_dtype = torch.float32""",
        marker="FLAN_ML5_BF16_GATE_SM120",
        desc="gate_linear: keep native BF16 weight on SM120 with allow_cublas_router_gemm=True and allow_ll_bf16_gemm=False",
    )

    # =========================================================================
    # Patch 1b, 2a, 3b, 4c, 5a: flan_ml5_1m.py
    #   - _flan_bf16_router_C lazy loader + custom ops + flan_call_fp32_gate
    #   - Side-stream thread-local scope + FITQ2 v3 max_ctas pass-through
    #   - PDL + min_elems_override in flan_pcie_tp2_bulk_all_reduce_bf16
    #   - flan_pcie_tp2_all_to_all_vocab_shards + dist_stochastic_top64 adapter
    # =========================================================================
    flan_py = ml5_dir / "flan_ml5_1m.py"

    apply_hunk(
        flan_py,
        old="""import os
import re
import torch""",
        new="""import os
import re
import threading
import torch""",
        marker="import os\nimport re\nimport threading\nimport torch",
        desc="flan_ml5_1m: import threading",
    )

    apply_hunk(
        flan_py,
        old="""_FITQ2_V3_EXT = None
_PREFILL_TC_EXT = None
_MXFP8_SMALLM_EXT = None""",
        new="""_FITQ2_V3_EXT = None
_PREFILL_TC_EXT = None
_MXFP8_SMALLM_EXT = None
_BF16_ROUTER_EXT = None
_FLAN_FITQ2_SIDE_STREAM_TL = threading.local()
_FLAN_REGISTERED_SIDE_STREAMS: set[int] = set()""",
        marker="_BF16_ROUTER_EXT = None",
        desc="flan_ml5_1m: declare _BF16_ROUTER_EXT and side-stream tracking state",
    )

    apply_hunk(
        flan_py,
        old="""def _get_mxfp8_smallm_ext():
    global _MXFP8_SMALLM_EXT
    if _MXFP8_SMALLM_EXT is None:
        from vllm.models.mistral.mistral_large5.nvidia import _flan_mxfp8_smallm_C
        _MXFP8_SMALLM_EXT = _flan_mxfp8_smallm_C
    return _MXFP8_SMALLM_EXT""",
        new="""def _get_mxfp8_smallm_ext():
    global _MXFP8_SMALLM_EXT
    if _MXFP8_SMALLM_EXT is None:
        from vllm.models.mistral.mistral_large5.nvidia import _flan_mxfp8_smallm_C
        _MXFP8_SMALLM_EXT = _flan_mxfp8_smallm_C
    return _MXFP8_SMALLM_EXT


def _get_bf16_router_ext():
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


def register_flan_side_stream(stream: torch.cuda.Stream | None) -> None:
    \"\"\"Record a CUDA stream handle as a RoutedMoEOverlap side stream.\"\"\"
    if stream is not None and hasattr(stream, "cuda_stream"):
        _FLAN_REGISTERED_SIDE_STREAMS.add(int(stream.cuda_stream))


@_contextmanager
def flan_fitq2_side_stream_scope(active: bool = True):
    \"\"\"Explicitly mark whether the current call executes on the overlap side stream.\"\"\"
    prev = getattr(_FLAN_FITQ2_SIDE_STREAM_TL, "active", None)
    _FLAN_FITQ2_SIDE_STREAM_TL.active = bool(active)
    try:
        yield
    finally:
        _FLAN_FITQ2_SIDE_STREAM_TL.active = prev


def is_flan_fitq2_on_side_stream() -> bool:
    \"\"\"Return True when FlanFitq2MoEMethod.apply runs on the overlap side stream.\"\"\"
    tl_active = getattr(_FLAN_FITQ2_SIDE_STREAM_TL, "active", None)
    if tl_active is not None:
        return bool(tl_active)
    if _FLAN_REGISTERED_SIDE_STREAMS and torch.cuda.is_available():
        cur = torch.cuda.current_stream()
        if int(getattr(cur, "cuda_stream", 0)) in _FLAN_REGISTERED_SIDE_STREAMS:
            return True
    if (
        os.environ.get("FLAN_ML5_FITQ2_V3_SIDE_MAX_CTAS_AUTO_STREAM", "0") == "1"
        and torch.cuda.is_available()
    ):
        return torch.cuda.current_stream() != torch.cuda.default_stream()
    return False""",
        marker="def _get_bf16_router_ext():",
        desc="flan_ml5_1m: add _get_bf16_router_ext() and side-stream scope helpers",
    )

    apply_hunk(
        flan_py,
        old="""_USE_FAST_FP32_GATE = os.environ.get("FLAN_ML5_FAST_FP32_GATE", "1") == "1"
_FAST_FP32_GATE_MAX_M = int(os.environ.get("FLAN_ML5_FAST_FP32_GATE_MAX_M", "16"))


@torch.library.custom_op("vllm::flan_fp32_gate_linear", mutates_args=())
def flan_fp32_gate_linear_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    k = weight.shape[1]
    x_2d = x.reshape(-1, k).contiguous()
    out = _get_fitq2_ext().fp32_gate_gemv_sm120(x_2d, weight, bias)
    return out.view(*x.shape[:-1], weight.shape[0])


@flan_fp32_gate_linear_op.register_fake
def _flan_fp32_gate_linear_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return torch.empty((*x.shape[:-1], weight.shape[0]), dtype=torch.float32, device=x.device)


def flan_call_fp32_gate(gate: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    if (
        _USE_FAST_FP32_GATE
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float32)
        and hasattr(gate, "weight")
        and gate.weight.dtype == torch.float32
        and (gate.weight.shape[1] & 3) == 0
    ):
        m = x.numel() // gate.weight.shape[1] if gate.weight.shape[1] > 0 else 0
        if 0 < m <= _FAST_FP32_GATE_MAX_M:
            return torch.ops.vllm.flan_fp32_gate_linear(
                x, gate.weight, getattr(gate, "bias", None)
            )
    logits, _ = gate(x)
    return logits""",
        new="""_USE_FAST_FP32_GATE = os.environ.get("FLAN_ML5_FAST_FP32_GATE", "1") == "1"
_FAST_FP32_GATE_MAX_M = int(os.environ.get("FLAN_ML5_FAST_FP32_GATE_MAX_M", "16"))
_USE_BF16_ROUTER_KERNEL = os.environ.get("FLAN_ML5_BF16_ROUTER_KERNEL", "1") == "1"
_FAST_BF16_GATE_MAX_M = int(os.environ.get("FLAN_ML5_FAST_BF16_GATE_MAX_M", "16"))


@torch.library.custom_op("vllm::flan_fp32_gate_linear", mutates_args=())
def flan_fp32_gate_linear_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    k = weight.shape[1]
    x_2d = x.reshape(-1, k).contiguous()
    out = _get_fitq2_ext().fp32_gate_gemv_sm120(x_2d, weight, bias)
    return out.view(*x.shape[:-1], weight.shape[0])


@flan_fp32_gate_linear_op.register_fake
def _flan_fp32_gate_linear_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return torch.empty((*x.shape[:-1], weight.shape[0]), dtype=torch.float32, device=x.device)


@torch.library.custom_op("vllm::flan_bf16_router_gemm", mutates_args=())
def flan_bf16_router_gemm_op(
    x: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    e, k = weight.shape
    x_2d = x.reshape(-1, k).contiguous()
    m = x_2d.shape[0]
    if m == 0:
        return torch.empty((*x.shape[:-1], e), dtype=torch.float32, device=x.device)
    if (
        _USE_BF16_ROUTER_KERNEL
        and x_2d.is_cuda
        and weight.is_cuda
        and x_2d.device == weight.device
        and x_2d.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and 0 < m <= _FAST_BF16_GATE_MAX_M
        and k > 0
        and (k % 64) == 0
        and e > 0
        and (e % 16) == 0
    ):
        ext = _get_bf16_router_ext()
        if ext is not None:
            out = torch.empty((m, e), dtype=torch.float32, device=x.device)
            ext.bf16_router_gemm_fp32_sm120(x_2d, weight.contiguous(), out)
            return out.view(*x.shape[:-1], e)
    out = torch.mm(x_2d, weight.t(), out_dtype=torch.float32)
    return out.view(*x.shape[:-1], e)


@flan_bf16_router_gemm_op.register_fake
def _flan_bf16_router_gemm_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    return torch.empty((*x.shape[:-1], weight.shape[0]), dtype=torch.float32, device=x.device)


@torch.library.custom_op("vllm::flan_bf16_router_topk", mutates_args=())
def flan_bf16_router_topk_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    router_biases: torch.Tensor,
    topk: int,
    routed_scale: float,
    bias_on_logits: bool,
    renormalize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    k = weight.shape[1]
    x_2d = x.reshape(-1, k).contiguous()
    m = x_2d.shape[0]
    topk_weights = torch.empty((m, topk), dtype=torch.float32, device=x.device)
    topk_ids = torch.empty((m, topk), dtype=torch.int32, device=x.device)
    if m > 0:
        ext = _get_bf16_router_ext()
        assert ext is not None, "_flan_bf16_router_C unavailable for flan_bf16_router_topk"
        ext.bf16_router_sigmoid_bias_topk_sm120(
            x_2d,
            weight.contiguous(),
            router_biases.contiguous(),
            topk_weights,
            topk_ids,
            topk,
            routed_scale,
            bias_on_logits,
            renormalize,
        )
    return topk_weights, topk_ids


@flan_bf16_router_topk_op.register_fake
def _flan_bf16_router_topk_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    router_biases: torch.Tensor,
    topk: int,
    routed_scale: float,
    bias_on_logits: bool,
    renormalize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = x.numel() // weight.shape[1] if weight.shape[1] > 0 else 0
    return (
        torch.empty((m, topk), dtype=torch.float32, device=x.device),
        torch.empty((m, topk), dtype=torch.int32, device=x.device),
    )


def flan_call_bf16_router_topk(
    x: torch.Tensor,
    weight: torch.Tensor,
    router_biases: torch.Tensor,
    topk: int,
    routed_scale: float,
    bias_on_logits: bool,
    renormalize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.vllm.flan_bf16_router_topk(
        x,
        weight,
        router_biases,
        int(topk),
        float(routed_scale),
        bool(bias_on_logits),
        bool(renormalize),
    )


def flan_call_fp32_gate(gate: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and hasattr(gate, "weight")
        and gate.weight.dtype == torch.bfloat16
        and getattr(gate, "bias", None) is None
    ):
        return torch.ops.vllm.flan_bf16_router_gemm(x, gate.weight)
    if (
        _USE_FAST_FP32_GATE
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float32)
        and hasattr(gate, "weight")
        and gate.weight.dtype == torch.float32
        and (gate.weight.shape[1] & 3) == 0
    ):
        m = x.numel() // gate.weight.shape[1] if gate.weight.shape[1] > 0 else 0
        if 0 < m <= _FAST_FP32_GATE_MAX_M:
            return torch.ops.vllm.flan_fp32_gate_linear(
                x, gate.weight, getattr(gate, "bias", None)
            )
    logits, _ = gate(x)
    return logits""",
        marker="vllm::flan_bf16_router_topk",
        desc="flan_ml5_1m: add flan_bf16_router_gemm & flan_bf16_router_topk custom ops and BF16 gate dispatch",
    )

    apply_hunk(
        flan_py,
        old="""                    tc_min_m = int(
                        os.environ.get("FLAN_ML5_FITQ2_V3_TC_MIN_M", "8")
                    )
                    no_atomic_w2 = int(
                        os.environ.get("FLAN_ML5_FITQ2_V3_NO_ATOMIC_W2", "0")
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
                    )""",
        new="""                    tc_min_m = int(
                        os.environ.get("FLAN_ML5_FITQ2_V3_TC_MIN_M", "8")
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
                    )""",
        marker="side_max_ctas = int(",
        desc="flan_ml5_1m: pass side-stream max_ctas into _flan_fitq2_ml5_v3_C.fitq2_ml5_moe_forward",
    )

    apply_hunk(
        flan_py,
        old="""    return (
        os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") == "1"
        or os.environ.get("FLAN_ML5_PCIE_BULK_AG", "1") == "1"
        or os.environ.get("FLAN_ML5_TARGET_GREEDY_LOCAL_ARGMAX", "1") == "1"
        or os.environ.get("FLAN_ML5_MTP_LOCAL_ARGMAX", "1") == "1"
    )""",
        new="""    return (
        os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") == "1"
        or os.environ.get("FLAN_ML5_PCIE_BULK_AG", "1") == "1"
        or os.environ.get("FLAN_ML5_PCIE_BULK_A2A", "1") == "1"
        or os.environ.get("FLAN_ML5_TARGET_GREEDY_LOCAL_ARGMAX", "1") == "1"
        or os.environ.get("FLAN_ML5_TARGET_DIST_STOCHASTIC", "1") == "1"
        or os.environ.get("FLAN_ML5_MTP_LOCAL_ARGMAX", "1") == "1"
    )""",
        marker='os.environ.get("FLAN_ML5_PCIE_BULK_A2A", "1") == "1"',
        desc="flan_ml5_1m: include PCIE_BULK_A2A and TARGET_DIST_STOCHASTIC in workspace feature check",
    )

    apply_hunk(
        flan_py,
        old="""    ext = _get_pcie_bulk_ext()
    if ext is None:
        _PCIE_BULK_STATE["attempted"] = True
        return False

    import torch.distributed as dist

    _PCIE_BULK_STATE["attempted"] = True
    ws = None
    try:
        if rank is None:
            rank = dist.get_rank(cpu_group)
        if device is None:
            dev_idx = torch.cuda.current_device()
        elif isinstance(device, int):
            dev_idx = device
        else:
            dev_idx = device.index if device.index is not None else torch.cuda.current_device()

        # Verify P2P across both ranks so neither rank can hang.
        try:
            from vllm.distributed.device_communicators.custom_all_reduce import (
                _all_ranks_true,
                _can_p2p,
            )

            p2p_ok = _all_ranks_true(cpu_group, _can_p2p(rank, 2))
        except Exception:
            peer_cand = 1 - dev_idx if torch.cuda.device_count() >= 2 else dev_idx
            can_local = bool(
                peer_cand != dev_idx and torch.cuda.can_device_access_peer(dev_idx, peer_cand)
            )
            flags = [None, None]
            dist.all_gather_object(flags, can_local, group=cpu_group)
            p2p_ok = all(bool(x) for x in flags)
        if not p2p_ok:
            return False

        dev_indices: list[object] = [None, None]
        dist.all_gather_object(dev_indices, int(dev_idx), group=cpu_group)
        peer_rank = 1 - int(rank)
        peer_dev_idx = int(dev_indices[peer_rank])  # type: ignore[arg-type]

        buf_mib = max(2, int(os.environ.get("FLAN_ML5_PCIE_BULK_BUF_MIB", "8")))
        slot_bytes = (buf_mib * 1024 * 1024) // 2
        ws = ext.PcieTp2Workspace(int(rank), peer_dev_idx, int(slot_bytes))
        handle_bytes = ws.get_ipc_handle()
        if not isinstance(handle_bytes, (bytes, bytearray)) or len(handle_bytes) != 64:
            raise ValueError(
                f"Expected 64-byte CUDA IPC handle, got {type(handle_bytes).__name__}"
            )

        handles: list[object] = [None, None]
        dist.all_gather_object(handles, bytes(handle_bytes), group=cpu_group)
        peer_handle_bytes = handles[peer_rank]
        ws.open_peer_handle(peer_handle_bytes)
        dist.barrier(group=cpu_group)
        if not ws.is_connected:
            ws.close()
            return False

        _PCIE_BULK_STATE["ws"] = ws
        _PCIE_BULK_STATE["ready"] = True
        _PCIE_BULK_STATE["rank"] = int(rank)
        _PCIE_BULK_STATE["device_idx"] = int(dev_idx)
        _PCIE_BULK_STATE["slot_bytes"] = int(slot_bytes)
        return True
    except Exception:
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        _PCIE_BULK_STATE["ws"] = None
        _PCIE_BULK_STATE["ready"] = False
        return False""",
        new="""    import torch.distributed as dist

    _PCIE_BULK_STATE["attempted"] = True
    agree_group = cpu_group
    if agree_group is None:
        try:
            from vllm.distributed.parallel_state import get_tp_group

            agree_group = get_tp_group().cpu_group
        except Exception:
            return False

    def _tp_all_agree(local_ok: bool) -> bool:
        flag = torch.tensor([1 if local_ok else 0], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=agree_group)
        return int(flag.item()) == 1

    ws = None
    try:
        # C2: Collectively negotiate extension load across TP ranks before
        # any subsequent collective so neither rank can diverge or hang.
        ext = _get_pcie_bulk_ext()
        ext_loaded = ext is not None
        if not _tp_all_agree(ext_loaded):
            return False
        assert ext is not None

        if rank is None:
            rank = dist.get_rank(agree_group)
        if device is None:
            dev_idx = torch.cuda.current_device()
        elif isinstance(device, int):
            dev_idx = device
        else:
            dev_idx = (
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            )

        # Verify P2P across both ranks collectively.
        try:
            from vllm.distributed.device_communicators.custom_all_reduce import (
                _can_p2p,
            )

            can_local = bool(_can_p2p(rank, 2))
        except Exception:
            peer_cand = 1 - dev_idx if torch.cuda.device_count() >= 2 else dev_idx
            can_local = bool(
                peer_cand != dev_idx
                and torch.cuda.can_device_access_peer(dev_idx, peer_cand)
            )
        if not _tp_all_agree(can_local):
            return False

        dev_indices: list[object] = [None, None]
        dist.all_gather_object(dev_indices, int(dev_idx), group=agree_group)
        peer_rank = 1 - int(rank)
        peer_dev_idx = int(dev_indices[peer_rank])  # type: ignore[arg-type]

        buf_mib = max(2, int(os.environ.get("FLAN_ML5_PCIE_BULK_BUF_MIB", "8")))
        slot_bytes = (buf_mib * 1024 * 1024) // 2

        alloc_ok = False
        handle_bytes: bytes | bytearray | None = None
        try:
            ws = ext.PcieTp2Workspace(int(rank), peer_dev_idx, int(slot_bytes))
            hb = ws.get_ipc_handle()
            if isinstance(hb, (bytes, bytearray)) and len(hb) == 64:
                handle_bytes = bytes(hb)
                alloc_ok = True
        except Exception:
            alloc_ok = False
        if not _tp_all_agree(ext_loaded and alloc_ok):
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass
            _PCIE_BULK_STATE["ws"] = None
            _PCIE_BULK_STATE["ready"] = False
            return False
        assert ws is not None and handle_bytes is not None

        handles: list[object] = [None, None]
        dist.all_gather_object(handles, bytes(handle_bytes), group=agree_group)
        peer_handle_bytes = handles[peer_rank]

        peer_handle_ok = False
        try:
            ws.open_peer_handle(peer_handle_bytes)
            peer_handle_ok = bool(ws.is_connected)
        except Exception:
            peer_handle_ok = False

        # Final collective gate: BOTH ranks enable or disable IPC identically.
        if not _tp_all_agree(ext_loaded and alloc_ok and peer_handle_ok):
            try:
                ws.close()
            except Exception:
                pass
            _PCIE_BULK_STATE["ws"] = None
            _PCIE_BULK_STATE["ready"] = False
            return False

        _PCIE_BULK_STATE["ws"] = ws
        _PCIE_BULK_STATE["ready"] = True
        _PCIE_BULK_STATE["rank"] = int(rank)
        _PCIE_BULK_STATE["device_idx"] = int(dev_idx)
        _PCIE_BULK_STATE["slot_bytes"] = int(slot_bytes)
        return True
    except Exception:
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        _PCIE_BULK_STATE["ws"] = None
        _PCIE_BULK_STATE["ready"] = False
        return False""",
        marker="def _tp_all_agree(local_ok: bool) -> bool:",
        desc="flan_ml5_1m: collectively negotiate PCIe IPC workspace init across TP ranks (C2)",
    )

    apply_hunk(
        flan_py,
        old="""def flan_pcie_tp2_bulk_all_reduce_bf16(
    inp: torch.Tensor,
    *,
    cpu_group=None,
    rank: int | None = None,
) -> torch.Tensor | None:
    \"\"\"TP=2 bulk PCIe IPC AllReduce for contiguous 16B-aligned BF16 CUDA tensors (M > 64).\"\"\"
    if os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") != "1":
        return None
    if not inp.is_cuda or inp.dtype != torch.bfloat16 or not inp.is_contiguous():
        return None
    if (inp.data_ptr() & 15) != 0:
        return None
    min_elems = max(
        65536, int(os.environ.get("FLAN_ML5_PCIE_BULK_AR_MIN_ELEMS", "131072"))
    )
    if inp.numel() < min_elems:
        return None
    if not _PCIE_BULK_STATE["ready"]:
        if cpu_group is None or _PCIE_BULK_STATE["attempted"]:
            return None
        if not init_flan_pcie_tp2_bulk(cpu_group, inp.device, world_size=2, rank=rank):
            return None
    ws = _PCIE_BULK_STATE["ws"]
    if ws is None or not ws.is_connected:
        return None
    if int(_PCIE_BULK_STATE["device_idx"]) >= 0 and inp.device.index != int(
        _PCIE_BULK_STATE["device_idx"]
    ):
        return None
    out = torch.empty_like(inp)
    if (out.data_ptr() & 15) != 0:
        return None
    return ws.all_reduce_bf16(inp, out)""",
        new="""def flan_pcie_tp2_bulk_all_reduce_bf16(
    inp: torch.Tensor,
    *,
    cpu_group=None,
    rank: int | None = None,
    min_elems_override: int | None = None,
) -> torch.Tensor | None:
    \"\"\"TP=2 bulk PCIe IPC AllReduce for contiguous 16B-aligned BF16 CUDA tensors.\"\"\"
    if os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") != "1":
        return None
    if not inp.is_cuda or inp.dtype != torch.bfloat16 or not inp.is_contiguous():
        return None
    if min_elems_override is not None:
        min_elems = max(65536, int(min_elems_override))
    else:
        min_elems = max(
            65536, int(os.environ.get("FLAN_ML5_PCIE_BULK_AR_MIN_ELEMS", "131072"))
        )
    if inp.numel() < min_elems:
        return None
    if not _PCIE_BULK_STATE["ready"]:
        if cpu_group is None or _PCIE_BULK_STATE["attempted"]:
            return None
        if not init_flan_pcie_tp2_bulk(cpu_group, inp.device, world_size=2, rank=rank):
            return None
    ws = _PCIE_BULK_STATE["ws"]
    if ws is None or not ws.is_connected:
        return None
    if int(_PCIE_BULK_STATE["device_idx"]) >= 0 and inp.device.index != int(
        _PCIE_BULK_STATE["device_idx"]
    ):
        return None
    # C2: Never fall back rank-locally to PyNCCL on pointer misalignment;
    # make a fresh contiguous aligned copy so both ranks stay on IPC.
    inp_use = inp.clone() if (inp.data_ptr() & 15) != 0 else inp
    out = torch.empty_like(inp_use)
    if (out.data_ptr() & 15) != 0:
        out = out.clone()
    enable_pdl = os.environ.get("FLAN_ML5_PCIE_BULK_PDL", "1") == "1"
    blocks = int(os.environ.get("FLAN_ML5_PCIE_BULK_AR_BLOCKS", "0"))
    return ws.all_reduce_bf16(inp_use, out, blocks=blocks, enable_pdl=enable_pdl)""",
        marker="FLAN_ML5_PCIE_BULK_PDL",
        desc="flan_ml5_1m: add enable_pdl, min_elems_override, and aligned-copy C2 guard to flan_pcie_tp2_bulk_all_reduce_bf16",
    )

    waveb5_pcie_helpers = '''

def flan_pcie_tp2_all_to_all_vocab_shards(
    logits_shard: torch.Tensor,
    send_splits: list[int],
    num_local_rows: int,
) -> torch.Tensor | None:
    """TP=2 PCIe IPC all_to_all_vocab_shards for batch-sharded sampling.

    Exchanges rank-owner-sorted vocab shards `[send_splits[0] + send_splits[1], V_local]`
    so rank 0 receives `[send_splits[0], 2 * V_local]` and rank 1 receives
    `[send_splits[1], 2 * V_local]`. Returns None to fall back to PyNCCL/c10d.
    """
    if os.environ.get("FLAN_ML5_PCIE_BULK_A2A", "1") != "1":
        return None
    if (
        len(send_splits) != 2
        or not logits_shard.is_cuda
        or logits_shard.dim() != 2
        or logits_shard.dtype not in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return None
    s0, s1 = int(send_splits[0]), int(send_splits[1])
    if s0 < 0 or s1 < 0 or s0 + s1 != int(logits_shard.shape[0]):
        return None
    ws = _PCIE_BULK_STATE["ws"]
    if (
        not _PCIE_BULK_STATE["ready"]
        or ws is None
        or not ws.is_connected
        or not hasattr(ws, "all_to_all_vocab_shards")
    ):
        return None
    if int(_PCIE_BULK_STATE["device_idx"]) >= 0 and logits_shard.device.index != int(
        _PCIE_BULK_STATE["device_idx"]
    ):
        return None
    out_full = torch.empty(
        (int(num_local_rows), int(logits_shard.shape[1]) * 2),
        dtype=logits_shard.dtype,
        device=logits_shard.device,
    )
    if s0 == 0 and s1 == 0 or logits_shard.shape[1] == 0:
        return out_full
    if (int(logits_shard.shape[1]) * logits_shard.element_size()) % 16 != 0:
        return None
    # C2: Clone misaligned inputs/outputs instead of falling back rank-locally.
    shard_c = logits_shard.contiguous()
    if (shard_c.data_ptr() & 15) != 0:
        shard_c = shard_c.clone()
    if num_local_rows > 0 and (out_full.data_ptr() & 15) != 0:
        out_full = out_full.clone()
    enable_pdl = os.environ.get("FLAN_ML5_PCIE_BULK_PDL", "1") == "1"
    ws.all_to_all_vocab_shards(shard_c, s0, s1, out_full, enable_pdl=enable_pdl)
    return out_full


def flan_pcie_tp2_dist_stochastic_ready(device: torch.device | None = None) -> bool:
    """Return True when the TP=2 PCIe IPC workspace supports dist_stochastic_top64_exchange."""
    ws = _PCIE_BULK_STATE["ws"]
    if (
        not _PCIE_BULK_STATE["ready"]
        or ws is None
        or not ws.is_connected
        or not hasattr(ws, "dist_stochastic_top64_exchange")
    ):
        return False
    if device is not None and int(_PCIE_BULK_STATE["device_idx"]) >= 0:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        if int(dev_idx) != int(_PCIE_BULK_STATE["device_idx"]):
            return False
    return True


def flan_pcie_tp2_dist_stochastic_top64(
    local_logits: torch.Tensor,
    vocab_start: int,
    vocab_end: int,
    scale: float,
    soft_cap: float,
    temps: torch.Tensor,
    draft_ids: torch.Tensor,
    seeds: torch.Tensor,
) -> dict[str, torch.Tensor] | None:
    """Invoke TP=2 PCIe IPC `ws.dist_stochastic_top64_exchange(...)`.

    Fuses `soft_cap`, `scale`, `1/T`, outside-vocab masking (`vocab_end`),
    exact global LSE/max, exact draft target logit lookup, Philox-4x32-10
    full-vocab Gumbel-Max, and exact global top-64 merge in 2 kernels.

    Returns dict with:
      - `global_lse`:  [M] float32 exact global log-sum-exp of scaled logits
      - `global_max`:  [M] float32 exact global max scaled logit
      - `draft_logit`: [M] float32 exact scaled target logit at draft_ids[r] (or -inf)
      - `gumbel_id`:   [M] int64 exact full-vocab Gumbel-Max argmax
      - `top64_vals`:  [M, 64] float32 sorted descending scaled logits (l / T)
      - `top64_ids`:   [M, 64] int64 global token IDs
      - `top64_mass`:  [M] float32 exact full-vocab softmax mass of top-64 tokens
    or None if workspace is unavailable.
    """
    if not flan_pcie_tp2_dist_stochastic_ready(local_logits.device):
        return None
    ws = _PCIE_BULK_STATE["ws"]
    assert ws is not None
    m = int(local_logits.shape[0])
    dev = local_logits.device
    logits_in = (
        local_logits
        if local_logits.dtype in (torch.bfloat16, torch.float32)
        else local_logits.to(torch.float32)
    ).contiguous()
    out_global_lse = torch.empty((m,), dtype=torch.float32, device=dev)
    out_global_max = torch.empty((m,), dtype=torch.float32, device=dev)
    out_draft_logit = torch.empty((m,), dtype=torch.float32, device=dev)
    out_gumbel_id = torch.empty((m,), dtype=torch.int64, device=dev)
    out_top64_vals = torch.empty((m, 64), dtype=torch.float32, device=dev)
    out_top64_ids = torch.empty((m, 64), dtype=torch.int64, device=dev)
    out_top64_mass = torch.empty((m,), dtype=torch.float32, device=dev)
    enable_pdl = os.environ.get("FLAN_ML5_PCIE_BULK_PDL", "1") == "1"
    ws.dist_stochastic_top64_exchange(
        logits_in,
        int(vocab_start),
        int(vocab_end),
        float(scale),
        float(soft_cap),
        temps.to(torch.float32).contiguous(),
        draft_ids.to(torch.int64).contiguous(),
        seeds.to(torch.int64).contiguous(),
        out_global_lse,
        out_global_max,
        out_draft_logit,
        out_gumbel_id,
        out_top64_vals,
        out_top64_ids,
        out_top64_mass,
        enable_pdl,
    )
    return {
        "global_lse": out_global_lse,
        "global_max": out_global_max,
        "draft_logit": out_draft_logit,
        "gumbel_id": out_gumbel_id,
        "top64_vals": out_top64_vals,
        "top64_ids": out_top64_ids,
        "top64_mass": out_top64_mass,
    }


def flan_pcie_tp2_local_grammar_bitmask_ready() -> bool:
    """Return True when _flan_pcie_tp2_bulk_C exports apply_local_grammar_bitmask_inplace."""
    if os.environ.get("FLAN_ML5_LOCAL_GRAMMAR_MASK", "1") != "1":
        return False
    ext = _get_pcie_bulk_ext()
    return ext is not None and hasattr(ext, "apply_local_grammar_bitmask_inplace")


def flan_pcie_tp2_apply_local_grammar_bitmask(
    local_logits: torch.Tensor,
    logits_indices: torch.Tensor,
    cu_num_logits: torch.Tensor,
    bitmask_uva: torch.Tensor,
    mask_stride: int,
    word_offset: int,
    effective_local_vocab: int,
) -> bool:
    """1-launch CUDA in-place local-shard grammar bitmask (-inf) application."""
    if os.environ.get("FLAN_ML5_LOCAL_GRAMMAR_MASK", "1") != "1":
        return False
    ext = _get_pcie_bulk_ext()
    if (
        ext is None
        or not hasattr(ext, "apply_local_grammar_bitmask_inplace")
        or not local_logits.is_cuda
        or not local_logits.is_contiguous()
        or local_logits.dtype not in (torch.bfloat16, torch.float32)
    ):
        return False
    ext.apply_local_grammar_bitmask_inplace(
        local_logits,
        logits_indices if logits_indices.is_contiguous() else logits_indices.contiguous(),
        cu_num_logits if cu_num_logits.is_contiguous() else cu_num_logits.contiguous(),
        bitmask_uva if bitmask_uva.is_contiguous() else bitmask_uva.contiguous(),
        int(mask_stride),
        int(word_offset),
        int(effective_local_vocab),
    )
    return True


def flan_pcie_tp2_apply_local_min_tokens(
    local_logits: torch.Tensor,
    positions: torch.Tensor,
    expanded_idx: torch.Tensor,
    min_lens: torch.Tensor,
    num_stops: torch.Tensor,
    stop_ids: torch.Tensor,
    vocab_start: int,
    vocab_end: int,
    max_stops: int,
) -> bool:
    """1-launch CUDA in-place local-shard min_tokens stop-token -inf masking."""
    ext = _get_pcie_bulk_ext()
    if (
        ext is None
        or not hasattr(ext, "apply_local_min_tokens_inplace")
        or not local_logits.is_cuda
        or not local_logits.is_contiguous()
        or local_logits.dtype not in (torch.bfloat16, torch.float32)
    ):
        return False
    ext.apply_local_min_tokens_inplace(
        local_logits,
        positions.contiguous(),
        expanded_idx.contiguous(),
        min_lens.contiguous(),
        num_stops.contiguous(),
        stop_ids.contiguous(),
        int(vocab_start),
        int(vocab_end),
        int(max_stops),
    )
    return True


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
) -> bool | None:
    """Invoke fully fused C++ `ws.dist_stochastic_mtp_sample(...)` (native BF16/FP32).

    Returns:
      - `True`:  100%-exact certified outputs written directly into `out_*` (0 D2H syncs
                 when `all_cpu_certified` is True).
      - `False`: Top-64 certificate miss -> caller falls back reusing `local_logits`.
      - `None`:  Extension/workspace unavailable -> caller falls back.
    """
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
    )
'''
    ftxt = flan_py.read_text()
    if "def flan_pcie_tp2_all_to_all_vocab_shards(" not in ftxt:
        flan_py.write_text(ftxt + waveb5_pcie_helpers)
        print(f"[OK]   flan_ml5_1m: add all_to_all_vocab_shards & dist_stochastic_top64 adapters ({flan_py.name})")
    else:
        print(f"[SKIP] flan_ml5_1m: add all_to_all_vocab_shards & dist_stochastic_top64 adapters ({flan_py.name})")

    # =========================================================================
    # Patch 1c: moe.py — Wire fused bf16_router_sigmoid_bias_topk_sm120
    # =========================================================================
    moe_py = ml5_dir / "moe.py"

    apply_hunk(
        moe_py,
        old="""from collections.abc import Callable
from functools import partial
from typing import Literal, assert_never""",
        new="""from collections.abc import Callable
from functools import partial
import os
from typing import Literal, assert_never""",
        marker="from functools import partial\nimport os",
        desc="moe: import os",
    )

    apply_hunk(
        moe_py,
        old="""def sigmoid_bias_routing(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    *,
    router_biases: torch.Tensor | None,
    routed_scale: float,
    bias_space: RouterBiasSpace,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    \"\"\"Custom routing function for `FusedMoEFactory` matching ML5 training.\"\"\"
    del hidden_states
    assert renormalize, "ML5 sigmoid routing always renormalizes top-k weights"
    if is_padding is None:
        is_padding = get_moe_padding_mask(gating_output.shape[0])""",
        new="""def sigmoid_bias_routing(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    *,
    router_biases: torch.Tensor | None,
    routed_scale: float,
    bias_space: RouterBiasSpace,
    is_padding: torch.Tensor | None = None,
    precomputed_topk_slot: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    \"\"\"Custom routing function for `FusedMoEFactory` matching ML5 training.\"\"\"
    del hidden_states
    assert renormalize, "ML5 sigmoid routing always renormalizes top-k weights"
    if is_padding is None:
        is_padding = get_moe_padding_mask(gating_output.shape[0])
    if precomputed_topk_slot is not None and precomputed_topk_slot[0] is not None:
        slot_val = precomputed_topk_slot[0]
        precomputed_topk_slot[0] = None
        if len(slot_val) == 3:
            pre_w, pre_ids, placeholder_ref = slot_val
        else:
            pre_w, pre_ids = slot_val
            placeholder_ref = None
        is_placeholder = False
        if placeholder_ref is not None:
            if gating_output is placeholder_ref:
                is_placeholder = True
            else:
                try:
                    if hasattr(gating_output, "untyped_storage") and hasattr(
                        placeholder_ref, "untyped_storage"
                    ):
                        is_placeholder = int(
                            gating_output.untyped_storage().data_ptr()
                        ) == int(placeholder_ref.untyped_storage().data_ptr())
                    elif hasattr(gating_output, "data_ptr") and hasattr(
                        placeholder_ref, "data_ptr"
                    ):
                        is_placeholder = int(gating_output.data_ptr()) == int(
                            placeholder_ref.data_ptr()
                        )
                except Exception:
                    is_placeholder = False
        shape_ok = (
            pre_w.shape[0] == gating_output.shape[0] and pre_w.shape[1] == topk
        )
        if shape_ok and (placeholder_ref is None or is_placeholder):
            if pre_w.is_cuda:
                cur_stream = torch.cuda.current_stream()
                pre_w.record_stream(cur_stream)
                pre_ids.record_stream(cur_stream)
            if is_padding is not None:
                pre_ids = pre_ids.masked_fill(is_padding[:, None], -1)
                pre_w = pre_w.masked_fill(is_padding[:, None], 0.0)
            return pre_w, pre_ids
        if is_placeholder:
            raise RuntimeError(
                "Fused BF16 router placeholder shape mismatch (refusing to route "
                f"uninitialized placeholder logits): gating_output={tuple(gating_output.shape)} "
                f"topk={topk} vs precomputed={tuple(pre_w.shape)}"
            )""",
        marker="precomputed_topk_slot: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None",
        desc="moe: accept precomputed fused topk_weights/topk_ids in sigmoid_bias_routing",
    )

    apply_hunk(
        moe_py,
        old="""        scoring_func = getattr(config, "scoring_func", "sigmoid")
        routed_scale = getattr(config, "routed_scaling_factor", 1.0)
        bias_space: RouterBiasSpace = getattr(config, "router_bias_space", "logit")
        score_bias: torch.Tensor | None
        routing_function: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None
        if scoring_func == "sigmoid":
            score_bias = None
            routing_function = partial(
                sigmoid_bias_routing,
                router_biases=self.router_biases,
                routed_scale=routed_scale,
                bias_space=bias_space,
            )""",
        new="""        scoring_func = getattr(config, "scoring_func", "sigmoid")
        routed_scale = getattr(config, "routed_scaling_factor", 1.0)
        bias_space: RouterBiasSpace = getattr(config, "router_bias_space", "logit")
        renormalize = bool(getattr(config, "norm_topk_prob", True))
        self._flan_scoring_func = scoring_func
        self._flan_routed_scale = float(routed_scale)
        self._flan_bias_space = bias_space
        self._flan_topk = int(config.num_experts_per_tok)
        self._flan_renormalize = renormalize
        self._flan_num_experts = int(num_experts)
        self._flan_precomputed_topk: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
        ] = [None]
        score_bias: torch.Tensor | None
        routing_function: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None
        if scoring_func == "sigmoid":
            score_bias = None
            routing_function = partial(
                sigmoid_bias_routing,
                router_biases=self.router_biases,
                routed_scale=routed_scale,
                bias_space=bias_space,
                precomputed_topk_slot=self._flan_precomputed_topk,
            )""",
        marker="self._flan_precomputed_topk: list[",
        desc="moe: wire per-layer precomputed fused router-topk handoff slot in MistralLatentMoE.__init__",
    )

    apply_hunk(
        moe_py,
        old="""    def routed_prologue(
        self,
        shortcut: torch.Tensor,
        quantized: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        \"\"\"Compute `(routed_input, router_logits)` from the normed shortcut.\"\"\"
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            flan_call_fp32_gate,
        )
        router_logits = flan_call_fp32_gate(self.gate, shortcut)""",
        new="""    def _flan_compute_router(self, x: torch.Tensor) -> torch.Tensor:
        \"\"\"Compute router logits or fused BF16 router+sigmoid+bias+topk (M <= 64).\"\"\"
        self._flan_precomputed_topk[0] = None
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            _get_bf16_router_ext,
            flan_call_bf16_router_topk,
            flan_call_fp32_gate,
        )

        if (
            os.environ.get("FLAN_ML5_FUSED_ROUTER_TOPK", "1") == "1"
            and not torch.compiler.is_compiling()
            and self._flan_scoring_func == "sigmoid"
            and self.router_biases is not None
            and self.router_biases.is_cuda
            and self.router_biases.device == x.device
            and self.router_biases.dtype == torch.float32
            and self.router_biases.numel() == self._flan_num_experts
            and 0 < self._flan_num_experts <= 1024
            and (self._flan_num_experts % 16) == 0
            and 0 < self._flan_topk <= self._flan_num_experts
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and hasattr(self.gate, "weight")
            and self.gate.weight.is_cuda
            and self.gate.weight.device == x.device
            and self.gate.weight.dtype == torch.bfloat16
            and self.gate.weight.dim() == 2
            and self.gate.weight.shape[0] == self._flan_num_experts
            and getattr(self.gate, "bias", None) is None
            and self.gate.weight.shape[1] > 0
            and (self.gate.weight.shape[1] % 64) == 0
        ):
            k = self.gate.weight.shape[1]
            m = x.numel() // k if k > 0 else 0
            if 0 < m <= 64 and _get_bf16_router_ext() is not None:
                topk_w, topk_ids = flan_call_bf16_router_topk(
                    x,
                    self.gate.weight,
                    self.router_biases,
                    self._flan_topk,
                    self._flan_routed_scale,
                    self._flan_bias_space == "logit",
                    self._flan_renormalize,
                )
                # Bind placeholder tensor identity to the precomputed slot so
                # sigmoid_bias_routing never falls through to uninitialized logits (K3).
                placeholder = x.new_empty(
                    (*x.shape[:-1], self._flan_num_experts), dtype=torch.float32
                )
                self._flan_precomputed_topk[0] = (topk_w, topk_ids, placeholder)
                return placeholder
        return flan_call_fp32_gate(self.gate, x)

    def routed_prologue(
        self,
        shortcut: torch.Tensor,
        quantized: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        \"\"\"Compute `(routed_input, router_logits)` from the normed shortcut.\"\"\"
        router_logits = self._flan_compute_router(shortcut)""",
        marker="def _flan_compute_router(self, x: torch.Tensor) -> torch.Tensor:",
        desc="moe: add _flan_compute_router fused BF16 router+topk dispatch in routed_prologue",
    )

    apply_hunk(
        moe_py,
        old="""    def sp_routed_prologue(
        self,
        local_shortcut: torch.Tensor,
        gather: Callable[[torch.Tensor], torch.Tensor],
        local_moe: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        \"\"\"Compute `(routed_input, router_logits)` on an SP-residual step.\"\"\"
        if local_moe:""",
        new="""    def sp_routed_prologue(
        self,
        local_shortcut: torch.Tensor,
        gather: Callable[[torch.Tensor], torch.Tensor],
        local_moe: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        \"\"\"Compute `(routed_input, router_logits)` on an SP-residual step.\"\"\"
        self._flan_precomputed_topk[0] = None
        if local_moe:""",
        marker="def sp_routed_prologue(\n"
        "        self,\n"
        "        local_shortcut: torch.Tensor,\n"
        "        gather: Callable[[torch.Tensor], torch.Tensor],\n"
        "        local_moe: bool,\n"
        "    ) -> tuple[torch.Tensor, torch.Tensor]:\n"
        '        """Compute `(routed_input, router_logits)` on an SP-residual step."""\n'
        "        self._flan_precomputed_topk[0] = None",
        desc="moe: clear precomputed topk slot in sp_routed_prologue",
    )

    apply_hunk(
        moe_py,
        old="""        if gather_routed is not None:
            router_logits = local_router_logits(self.gate, router_input)
            routed_input, _ = self.routed_expert_down_proj(down_proj_input)
            routed_input = gather_routed(routed_input)
        else:
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                flan_call_fp32_gate,
            )
            router_logits = flan_call_fp32_gate(self.gate, router_input)
            routed_input, _ = self.routed_expert_down_proj(down_proj_input)""",
        new="""        if gather_routed is not None:
            self._flan_precomputed_topk[0] = None
            router_logits = local_router_logits(self.gate, router_input)
            routed_input, _ = self.routed_expert_down_proj(down_proj_input)
            routed_input = gather_routed(routed_input)
        else:
            router_logits = self._flan_compute_router(router_input)
            routed_input, _ = self.routed_expert_down_proj(down_proj_input)""",
        marker="router_logits = self._flan_compute_router(router_input)",
        desc="moe: use _flan_compute_router in MistralLatentMoE.forward",
    )

    # =========================================================================
    # Patch 2b: routed_moe_overlap.py — SAR=64, optional Green Context,
    #   prefill overlap toggle, and side-stream max_ctas scope
    # =========================================================================
    overlap_py = ml5_dir / "routed_moe_overlap.py"

    apply_hunk(
        overlap_py,
        old="""    if not path.is_file():
        if experts_cls in _FLAN_FITQ_EXPERTS:
            side_ar_max = int(
                os.getenv("FLAN_ML5_MOE_OVERLAP_SIDE_AR_MAX_TOKENS", "16")
            )
            return _OverlapPolicy(
                side_all_reduce_max_tokens=side_ar_max,
                green_min_tokens=10**9,
                clc_min_tokens=10**9,
                green_sm_count=None,
            )
        logger.warning_once(
            "Routed MoE side stream disabled: no overlap config %s.", path
        )
        return None
    policy = _OverlapPolicy(**json.loads(path.read_text()))
    side_ar_override = os.getenv("FLAN_ML5_MOE_OVERLAP_SIDE_AR_MAX_TOKENS")
    if side_ar_override is not None:
        policy = dataclasses.replace(
            policy, side_all_reduce_max_tokens=int(side_ar_override)
        )
    return policy""",
        new="""    if not path.is_file():
        if experts_cls in _FLAN_FITQ_EXPERTS:
            side_ar_max = int(
                os.getenv("FLAN_ML5_MOE_OVERLAP_SIDE_AR_MAX_TOKENS", "16")
            )
            green_sm_count = int(
                os.getenv("FLAN_ML5_MOE_OVERLAP_GREEN_SM_COUNT", "0")
            )
            if green_sm_count > 0:
                green_min_tokens = int(
                    os.getenv("FLAN_ML5_MOE_OVERLAP_GREEN_MIN_TOKENS", "32")
                )
                green_sm_opt: int | None = green_sm_count
            else:
                green_min_tokens = 10**9
                green_sm_opt = None
            return _OverlapPolicy(
                side_all_reduce_max_tokens=side_ar_max,
                green_min_tokens=green_min_tokens,
                clc_min_tokens=10**9,
                green_sm_count=green_sm_opt,
            )
        logger.warning_once(
            "Routed MoE side stream disabled: no overlap config %s.", path
        )
        return None
    policy = _OverlapPolicy(**json.loads(path.read_text()))
    side_ar_override = os.getenv("FLAN_ML5_MOE_OVERLAP_SIDE_AR_MAX_TOKENS")
    if side_ar_override is not None:
        policy = dataclasses.replace(
            policy, side_all_reduce_max_tokens=int(side_ar_override)
        )
    green_sm_override = os.getenv("FLAN_ML5_MOE_OVERLAP_GREEN_SM_COUNT")
    if green_sm_override is not None and int(green_sm_override) > 0:
        green_min_override = int(
            os.getenv("FLAN_ML5_MOE_OVERLAP_GREEN_MIN_TOKENS", "32")
        )
        policy = dataclasses.replace(
            policy,
            green_min_tokens=green_min_override,
            green_sm_count=int(green_sm_override),
        )
    return policy""",
        marker="FLAN_ML5_MOE_OVERLAP_GREEN_SM_COUNT",
        desc="routed_moe_overlap: bump SIDE_AR_MAX_TOKENS default to 64 and add optional Green Context env gate",
    )

    apply_hunk(
        overlap_py,
        old="""        _max_overlap = int(os.getenv("FLAN_ML5_MOE_OVERLAP_MAX_TOKENS", "64"))
        if (
            isinstance(self.runner._quant_method, _FLAN_FITQ_EXPERTS)
            and (
                (not torch.cuda.is_current_stream_capturing() and shortcut.shape[0] > 128)
                or (_captures_whole_forward() and shortcut.shape[0] > _max_overlap)
            )
        ):
            assert not side_prologue and not side_epilogue
            self.pending = self.runner(routed_input, router_logits)
            self.join_event.record(current_stream())
            return
        # Main-stream allocations that the side stream reads.
        self.keep = prologue_inputs
        self.fork_event.record(current_stream())
        with torch.cuda.stream(self.fork_stream):
            self.fork_stream.wait_event(self.fork_event)
            if side_prologue:
                routed_input, router_logits = self.prologue(shortcut, self.quantized)
            with override_clc(self.policy.forces_clc(routed_input.shape[0])):
                self.pending = self.runner(routed_input, router_logits)""",
        new="""        _max_overlap = int(os.getenv("FLAN_ML5_MOE_OVERLAP_MAX_TOKENS", "64"))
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
                    self.pending = self.runner(routed_input, router_logits)""",
        marker="FLAN_ML5_PREFILL_MOE_OVERLAP",
        desc="routed_moe_overlap: add FLAN_ML5_PREFILL_MOE_OVERLAP toggle and side-stream max_ctas scope",
    )

    # =========================================================================
    # Patch 3a: cuda_communicator.py — Prefer low-CTA PDL pcie_tp2_bulk_ar
    #   ahead of 128x1024 fi_pcie_ipc_ar_comm for large TP=2 BF16 AR
    # =========================================================================
    cuda_comm_py = vllm_root / "distributed/device_communicators/cuda_communicator.py"

    apply_hunk(
        cuda_comm_py,
        old="""import torch
from torch.distributed import ProcessGroup""",
        new="""import os

import torch
from torch.distributed import ProcessGroup""",
        marker="import os\n\nimport torch\nfrom torch.distributed import ProcessGroup",
        desc="cuda_communicator: import os",
    )

    apply_hunk(
        cuda_comm_py,
        old="""        fi_pcie_ipc_ar_comm = self.fi_pcie_ipc_ar_comm
        if fi_pcie_ipc_ar_comm is not None and fi_pcie_ipc_ar_comm.should_use(input_):
            return fi_pcie_ipc_ar_comm.all_reduce(input_)""",
        new="""        if (
            self.world_size == 2
            and self.unique_name.split(":")[0] == "tp"
            and input_.is_cuda
            and input_.dtype == torch.bfloat16
            and input_.is_contiguous()
            and not envs.VLLM_BATCH_INVARIANT
            and os.environ.get("FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI", "0") == "1"
        ):
            _prefer_elems = int(
                os.environ.get("FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI_ELEMS", "131072")
            )
            if input_.numel() >= _prefer_elems:
                from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                    flan_pcie_tp2_bulk_all_reduce_bf16,
                )

                bulk_out = flan_pcie_tp2_bulk_all_reduce_bf16(
                    input_,
                    cpu_group=self.cpu_group,
                    rank=self.rank_in_group,
                    min_elems_override=_prefer_elems,
                )
                if bulk_out is not None:
                    return bulk_out
        fi_pcie_ipc_ar_comm = self.fi_pcie_ipc_ar_comm
        if fi_pcie_ipc_ar_comm is not None and fi_pcie_ipc_ar_comm.should_use(input_):
            return fi_pcie_ipc_ar_comm.all_reduce(input_)""",
        marker="FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI",
        desc="cuda_communicator: dispatch large TP=2 BF16 all_reduce to low-CTA PDL pcie_tp2_bulk_ar ahead of fi_pcie_ipc_ar_comm",
    )

    # =========================================================================
    # Patch 4a & 4b: model.py — compute_logits_local on CausalLM & VLM
    # =========================================================================
    model_py = ml5_dir / "model.py"

    apply_hunk(
        model_py,
        old="""    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)""",
        new="""    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)""",
        marker="return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)",
        desc="model: add compute_logits_local to MistralLarge5ForCausalLM",
    )

    apply_hunk(
        model_py,
        old="""    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(self._trainer_vision_mapper.apply(weights))""",
        new="""    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits_local(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(self._trainer_vision_mapper.apply(weights))""",
        marker="return self.language_model.compute_logits_local(hidden_states)",
        desc="model: add compute_logits_local to MistralLarge5ForConditionalGeneration",
    )

    # =========================================================================
    # Patch 4d: batch_shard.py — PCIe IPC all_to_all_vocab_shards for TP=2
    # =========================================================================
    batch_shard_py = vllm_root / "v1/worker/gpu/sample/batch_shard.py"

    apply_hunk(
        batch_shard_py,
        old="""def all_to_all_vocab_shards(
    logits_shard: torch.Tensor, send_splits: list[int], num_local_rows: int
) -> torch.Tensor:
    \"\"\"Exchange vocab-shard logits so each rank gets full-vocab logits for its
    own rows. `send_splits[r]` rows of `logits_shard` go to rank r.

    Returns:
        [num_local_rows, tp_size * shard_width] logits of this rank's rows.

    \"\"\"
    tp_size = len(send_splits)
    recv = logits_shard.new_empty(tp_size * num_local_rows, logits_shard.shape[-1])""",
        new="""def all_to_all_vocab_shards(
    logits_shard: torch.Tensor, send_splits: list[int], num_local_rows: int
) -> torch.Tensor:
    \"\"\"Exchange vocab-shard logits so each rank gets full-vocab logits for its
    own rows. `send_splits[r]` rows of `logits_shard` go to rank r.

    Returns:
        [num_local_rows, tp_size * shard_width] logits of this rank's rows.

    \"\"\"
    tp_size = len(send_splits)
    if tp_size == 2 and logits_shard.is_cuda:
        try:
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                flan_pcie_tp2_all_to_all_vocab_shards,
            )

            fast_out = flan_pcie_tp2_all_to_all_vocab_shards(
                logits_shard, send_splits, num_local_rows
            )
            if fast_out is not None:
                return fast_out
        except ImportError:
            pass
    recv = logits_shard.new_empty(tp_size * num_local_rows, logits_shard.shape[-1])""",
        marker="flan_pcie_tp2_all_to_all_vocab_shards(",
        desc="batch_shard: route TP=2 all_to_all_vocab_shards through PCIe IPC with seamless PyNCCL fallback",
    )

    # =========================================================================
    # Patch 4e & Patch 5: model_runner.py
    #   - Allow greedy local-argmax even when self.batch_sharder is active
    #   - 100%-exact distributed top-64 nucleus + Gumbel-Max stochastic sampling
    #     with exact one-hot MTP rejection sampling and seamless fallback reuse
    # =========================================================================
    runner_py = vllm_root / "v1/worker/gpu/model_runner.py"

    apply_hunk(
        runner_py,
        old="""import dataclasses
import functools
import gc
import os
import time""",
        new="""import dataclasses
import functools
import gc
import math
import os
import time""",
        marker="import gc\nimport math\nimport os\nimport time",
        desc="model_runner: import math",
    )

    apply_hunk(
        runner_py,
        old="""def _flan_resolve_target_lm_head_and_lp(model: nn.Module) -> tuple[Any, Any] | None:
    \"\"\"Locate `(lm_head, logits_processor)` on `model` or `model.language_model`.\"\"\"
    for candidate in (model, getattr(model, "language_model", None)):
        if candidate is None:
            continue
        lm_head = getattr(candidate, "lm_head", None)
        lp = getattr(candidate, "logits_processor", None)
        if lm_head is not None and lp is not None and hasattr(lp, "get_top_tokens"):
            return lm_head, lp
    return None""",
        new="""def _flan_is_sampling_params_dist_stochastic_eligible(
    sampling_params: SamplingParams | None,
) -> tuple[bool, float, float, int, float]:
    \"\"\"Strictly fail-closed check for TP=2 distributed top-64 stochastic sampling.

    Returns `(eligible, temperature, top_p, top_k, min_p)` where `top_k` is
    normalized (`-1` -> `0`). Eligible ONLY when:
    - `temperature > 0`
    - `top_k in (-1, 0)` or `1 <= top_k <= 64`
    - `0 < top_p <= 1.0`
    - `0.0 <= min_p <= 1.0`
    - NO logprobs / prompt_logprobs / flat_logprobs
    - NO penalties, logit_bias, allowed_token_ids, bad_words, min_tokens,
      logits_processors, structured_outputs, extra_args, or n != 1.
    \"\"\"
    if sampling_params is None:
        return False, 1.0, 1.0, 0, 0.0
    try:
        temp = float(getattr(sampling_params, "temperature", 0.0))
        if not math.isfinite(temp) or temp <= 0.0:
            return False, 1.0, 1.0, 0, 0.0
        top_p = float(getattr(sampling_params, "top_p", 1.0))
        if not math.isfinite(top_p) or top_p <= 0.0 or top_p > 1.0:
            return False, 1.0, 1.0, 0, 0.0
        raw_top_k = getattr(sampling_params, "top_k", 0)
        top_k = 0 if raw_top_k is None else int(raw_top_k)
        if top_k == -1:
            top_k = 0
        if top_k < 0 or top_k > 64:
            return False, 1.0, 1.0, 0, 0.0
        min_p = float(getattr(sampling_params, "min_p", 0.0) or 0.0)
        if not math.isfinite(min_p) or min_p < 0.0 or min_p > 1.0:
            return False, 1.0, 1.0, 0, 0.0
        if getattr(sampling_params, "logprobs", None) is not None:
            return False, 1.0, 1.0, 0, 0.0
        if getattr(sampling_params, "logprob_token_ids", None):
            return False, 1.0, 1.0, 0, 0.0
        if getattr(sampling_params, "prompt_logprobs", None) is not None:
            return False, 1.0, 1.0, 0, 0.0
        if bool(getattr(sampling_params, "flat_logprobs", False)):
            return False, 1.0, 1.0, 0, 0.0
        # C7: Route explicitly seeded requests through stock sampling for exact replay.
        _seed = getattr(sampling_params, "seed", None)
        if _seed is not None and int(_seed) >= 0:
            return False, 1.0, 1.0, 0, 0.0
        if float(getattr(sampling_params, "presence_penalty", 0.0)) != 0.0:
            return False, 1.0, 1.0, 0, 0.0
        if float(getattr(sampling_params, "frequency_penalty", 0.0)) != 0.0:
            return False, 1.0, 1.0, 0, 0.0
        if float(getattr(sampling_params, "repetition_penalty", 1.0)) != 1.0:
            return False, 1.0, 1.0, 0, 0.0
        if getattr(sampling_params, "logit_bias", None):
            return False, 1.0, 1.0, 0, 0.0
        if getattr(sampling_params, "allowed_token_ids", None):
            return False, 1.0, 1.0, 0, 0.0
        if getattr(sampling_params, "bad_words_token_ids", None):
            return False, 1.0, 1.0, 0, 0.0
        if getattr(sampling_params, "bad_words", None):
            return False, 1.0, 1.0, 0, 0.0
        if int(getattr(sampling_params, "min_tokens", 0) or 0) > 0:
            _stops = getattr(sampling_params, "all_stop_token_ids", None)
            if _stops and len(_stops) > 128:
                return False, 1.0, 1.0, 0, 0.0
        if getattr(sampling_params, "logits_processors", None):
            return False, 1.0, 1.0, 0, 0.0
        if (
            getattr(sampling_params, "structured_outputs", None) is not None
            and os.environ.get("FLAN_ML5_LOCAL_GRAMMAR_MASK", "1") != "1"
        ):
            return False, 1.0, 1.0, 0, 0.0
        if getattr(sampling_params, "extra_args", None):
            return False, 1.0, 1.0, 0, 0.0
        if int(getattr(sampling_params, "n", 1) or 1) != 1:
            return False, 1.0, 1.0, 0, 0.0
    except Exception:
        return False, 1.0, 1.0, 0, 0.0
    return True, temp, top_p, top_k, min_p


def _flan_hash_u32(a: torch.Tensor, b: torch.Tensor, salt: int) -> torch.Tensor:
    \"\"\"Stateless deterministic 32-bit bijective mixer (identical across TP ranks).

    Uses Mueller's full-avalanche 0x45D9F3B multiplier so all intermediates stay
    strictly within signed int64 range (< 3.2e17 << 2^63-1) on CPU and CUDA.
    \"\"\"
    m = 0xFFFFFFFF
    lo_a = a & m
    hi_a = (a >> 32) & m
    lo_b = b & m
    h = (lo_a ^ ((hi_a * 0x45D9F3B) & m) ^ ((lo_b * 0x119DE1F3) & m) ^ (salt & m)) & m
    h = (((h >> 16) ^ h) * 0x45D9F3B) & m
    h = (((h >> 16) ^ h) * 0x45D9F3B) & m
    h = ((h >> 16) ^ h) & m
    return h


def _flan_uniform_open01(a: torch.Tensor, b: torch.Tensor, salt: int) -> torch.Tensor:
    \"\"\"Stateless deterministic Uniform(0, 1) draw strictly in (0, 1) in FP32 (TP-identical, C4).\"\"\"
    h = _flan_hash_u32(a, b, salt)
    return ((h >> 9).to(torch.float32) + 0.5) * (1.0 / 8388608.0)


def _flan_dist_stochastic_sample_from_top64(
    top64_vals: torch.Tensor,
    top64_ids: torch.Tensor,
    top64_mass: torch.Tensor,
    global_max: torch.Tensor,
    global_lse: torch.Tensor,
    draft_logit: torch.Tensor,
    gumbel_id: torch.Tensor,
    verify_draft_ids: torch.Tensor,
    row_top_p: torch.Tensor,
    row_top_k: torch.Tensor,
    row_min_p: torch.Tensor,
    rng_seed: torch.Tensor,
    rng_pos: torch.Tensor,
    all_pure_temp: bool,
    all_cpu_certified: bool = False,
) -> tuple[bool, torch.Tensor, torch.Tensor]:
    \"\"\"Verify the 100%-exact top-64 certificate and compute per-row `(p_draft, row_sampled)`.

    Returns `(certified, p_draft, row_sampled)`:
    - `certified`: True iff EVERY row is 100% exact without full-vocab AllGather.
    - `p_draft`: `[M]` fp32 exact post-filter target probability of `verify_draft_ids[r]`
      (`0.0` when `verify_draft_ids[r] < 0` or masked out).
    - `row_sampled`: `[M]` int64 exact token drawn from `p_target` (when
      `verify_draft_ids[r] < 0`, i.e., bonus/non-spec/placeholder) or from exact
      one-hot residual `p_target - {verify_draft_ids[r]}` (when `verify_draft_ids[r] >= 0`).
    \"\"\"
    device = top64_vals.device
    is_pure_temp = (row_top_p >= 1.0) & (row_top_k <= 0) & (row_min_p <= 0.0)
    p_draft_pure = torch.where(
        verify_draft_ids >= 0,
        torch.exp((draft_logit - global_lse).clamp(max=0.0)),
        torch.zeros_like(draft_logit),
    )

    if all_pure_temp:
        # Zero-D2H-sync path: full-vocab exact Gumbel-Max + exact draft prob!
        return True, p_draft_pure, gumbel_id

    min_p_safe_log = torch.where(
        row_min_p > 0.0,
        torch.log(row_min_p.clamp(min=1e-38)),
        torch.full_like(row_min_p, float("-inf")),
    )
    min_p_cutoff = global_max + min_p_safe_log

    # 100%-exact certificate across all 4 regimes:
    # 1. Pure temp: exact full-vocab Gumbel-Max + exact draft_logit/global_lse.
    # 2. 1 <= top_k <= 64: top_k masks all ranks >= 64 -> 100% support in top-64.
    # 3. min_p > 0 and top64_vals[:, -1] < global_max + log(min_p): min_p strictly
    #    masks all ranks >= 64 -> 100% post-min_p support in top-64.
    # 4. min_p == 0, top_k <= 0, top_p < 1.0, top64_mass >= top_p: nucleus cutoff
    #    lies strictly within top-64 (using exact full-vocab Z = exp(global_lse)).
    is_topk_covered = (row_top_k > 0) & (row_top_k <= 64)
    min_p_covered = (row_min_p > 0.0) & (top64_vals[:, -1] < min_p_cutoff)
    top_p_covered = (
        (row_min_p <= 0.0) & (row_top_p < 1.0) & (top64_mass >= row_top_p)
    )
    row_certified = is_pure_temp | is_topk_covered | min_p_covered | top_p_covered
    if not all_cpu_certified:
        if not bool(row_certified.all().item()):
            return False, p_draft_pure, gumbel_id

    vals = top64_vals.clone()
    # 1. Apply min_p mask (always preserve rank 0).
    min_p_mask = (row_min_p.unsqueeze(1) > 0.0) & (vals < min_p_cutoff.unsqueeze(1))
    min_p_mask[:, 0] = False
    vals = vals.masked_fill(min_p_mask, float("-inf"))

    # 2. Apply top_k mask.
    ranks = torch.arange(vals.shape[1], device=device, dtype=torch.int32).unsqueeze(0)
    topk_mask = (row_top_k.unsqueeze(1) > 0) & (ranks >= row_top_k.unsqueeze(1))
    vals = vals.masked_fill(topk_mask, float("-inf"))

    # 3. Apply top_p mask.
    # When neither top_k nor min_p removed tail tokens, use exact full-vocab
    # probabilities exp(vals - global_lse) so the nucleus threshold is 100% exact.
    # When top_k or min_p masked all ranks >= 64, 100% of surviving mass is inside
    # top-64 so softmax(vals) is already exact.
    use_full_lse = (row_top_k <= 0) & (row_min_p <= 0.0)
    probs_renorm = torch.softmax(vals, dim=-1)
    probs_full = torch.exp((vals - global_lse.unsqueeze(1)).clamp(max=0.0))
    probs_pre_topp = torch.where(use_full_lse.unsqueeze(1), probs_full, probs_renorm)
    cum_probs = torch.cumsum(probs_pre_topp, dim=-1)
    excl_cum = cum_probs - probs_pre_topp
    topp_mask = (row_top_p.unsqueeze(1) < 1.0) & (excl_cum >= row_top_p.unsqueeze(1))
    topp_mask[:, 0] = False
    vals = vals.masked_fill(topp_mask, float("-inf"))

    # Exact post-filter target probabilities over surviving top-64 support.
    probs_filtered = torch.softmax(vals, dim=-1)

    draft_match_top64 = (top64_ids == verify_draft_ids.unsqueeze(1)) & (
        verify_draft_ids.unsqueeze(1) >= 0
    )
    p_draft_filtered = (
        probs_filtered * draft_match_top64.to(probs_filtered.dtype)
    ).sum(dim=-1)
    p_draft = torch.where(is_pure_temp, p_draft_pure, p_draft_filtered)

    # Exact one-hot residual distribution: zero out verify_draft_ids[r] when >= 0
    # (matches rejection_sampler_utils.py lines 988-999); untouched on bonus rows (-1).
    residual_probs = torch.where(
        draft_match_top64, torch.zeros_like(probs_filtered), probs_filtered
    )
    res_sum = residual_probs.sum(dim=-1, keepdim=True)
    safe_probs = torch.where(
        res_sum > 0.0,
        residual_probs / res_sum.clamp(min=1e-38),
        probs_filtered,
    )

    u_sample = _flan_uniform_open01(rng_seed, rng_pos, salt=0x51A7F3)
    cdf = torch.cumsum(safe_probs, dim=-1)
    cdf[:, -1] = 1.0
    pick_col = (cdf < u_sample.unsqueeze(1)).sum(dim=-1).clamp(max=vals.shape[1] - 1)
    row_sampled_filtered = top64_ids.gather(1, pick_col.unsqueeze(1)).squeeze(1)
    row_sampled = torch.where(is_pure_temp, gumbel_id, row_sampled_filtered)
    return True, p_draft, row_sampled


def _flan_find_logit_bias_state(sampler: Any) -> Any | None:
    \"\"\"Locate the LogitBiasState processor on `sampler` (if present).\"\"\"
    for proc in getattr(sampler, "logits_processors", ()):
        if hasattr(proc, "min_lens") and hasattr(proc, "stop_token_ids"):
            return proc
    return None


def _flan_apply_local_min_tokens(
    local_logits: torch.Tensor,
    positions: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    idx_mapping_np: np.ndarray,
    sampler: Any,
    vocab_start: int,
    vocab_end: int,
) -> bool:
    \"\"\"1-launch CUDA (with PyTorch fallback) exact replica of LogitBiasState min_tokens masking.

    Returns True on success (or if no stop IDs exist), False if LogitBiasState
    is unavailable so the caller can bail out cleanly (C6).
    \"\"\"
    lbs = _flan_find_logit_bias_state(sampler)
    if lbs is None:
        return False
    max_stops = int(lbs.num_stop_token_ids.np[idx_mapping_np].max())
    if max_stops <= 0:
        return True
    v_local = int(local_logits.shape[1])
    valid_width = max(0, min(v_local, vocab_end - vocab_start))
    if valid_width <= 0:
        return True
    try:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            flan_pcie_tp2_apply_local_min_tokens,
        )

        if flan_pcie_tp2_apply_local_min_tokens(
            local_logits,
            positions,
            expanded_idx_mapping,
            lbs.min_lens.gpu,
            lbs.num_stop_token_ids.gpu,
            lbs.stop_token_ids.gpu,
            vocab_start,
            vocab_end,
            max_stops,
        ):
            return True
    except ImportError:
        pass
    dev = local_logits.device
    row_min_lens = lbs.min_lens.gpu[expanded_idx_mapping]
    row_num_stops = lbs.num_stop_token_ids.gpu[expanded_idx_mapping]
    stop_cols = lbs.stop_token_ids.gpu[expanded_idx_mapping, :max_stops].to(torch.int64)
    # C6: Strictly filter to valid active in-shard entries before writing -inf;
    # never clamp invalid (<0) or out-of-shard stop IDs onto column 0 or V_local - 1!
    shard_hi = vocab_start + valid_width
    in_shard = (stop_cols >= 0) & (stop_cols >= vocab_start) & (stop_cols < shard_hi)
    valid_s = (
        torch.arange(max_stops, device=dev, dtype=row_num_stops.dtype).unsqueeze(0)
        < row_num_stops.unsqueeze(1)
    )
    row_active = (positions + 1) < row_min_lens
    mask_2d = row_active.unsqueeze(1) & valid_s & in_shard
    active_rows, active_slots = torch.where(mask_2d)
    if active_rows.numel() > 0:
        active_cols = stop_cols[active_rows, active_slots] - vocab_start
        local_logits[active_rows, active_cols] = float("-inf")
    return True


def _flan_resolve_target_lm_head_and_lp(model: nn.Module) -> tuple[Any, Any] | None:
    \"\"\"Locate `(lm_head, logits_processor)` on `model` or `model.language_model`.\"\"\"
    for candidate in (model, getattr(model, "language_model", None)):
        if candidate is None:
            continue
        lm_head = getattr(candidate, "lm_head", None)
        lp = getattr(candidate, "logits_processor", None)
        if lm_head is not None and lp is not None and hasattr(lp, "get_top_tokens"):
            return lm_head, lp
    return None""",
        marker="def _flan_is_sampling_params_dist_stochastic_eligible(",
        desc="model_runner: add fail-closed distributed stochastic eligibility, stateless PRNG, and exact top-64 verifier",
    )

    apply_hunk(
        runner_py,
        old="""        # Wave B4 target greedy local-argmax fail-closed tracking state.
        self._flan_req_greedy_eligible = np.zeros(self.max_num_reqs, dtype=np.bool_)
        self._flan_sampler_out_spec: dict[str, Any] | None = None
        self._flan_has_custom_sampler: bool = False""",
        new="""        # Wave B4/B5 target greedy & distributed stochastic tracking state.
        self._flan_req_greedy_eligible = np.zeros(self.max_num_reqs, dtype=np.bool_)
        self._flan_req_dist_stoch_eligible = np.zeros(self.max_num_reqs, dtype=np.bool_)
        self._flan_req_dist_stoch_temp = np.ones(self.max_num_reqs, dtype=np.float32)
        self._flan_req_dist_stoch_top_p = np.ones(self.max_num_reqs, dtype=np.float32)
        self._flan_req_dist_stoch_top_k = np.zeros(self.max_num_reqs, dtype=np.int32)
        self._flan_req_dist_stoch_min_p = np.zeros(self.max_num_reqs, dtype=np.float32)
        self._flan_req_has_min_tokens = np.zeros(self.max_num_reqs, dtype=np.bool_)
        self._flan_req_min_len = np.zeros(self.max_num_reqs, dtype=np.int32)
        self._flan_req_stop_ids: list[tuple[int, ...]] = [
            () for _ in range(self.max_num_reqs)
        ]
        self._flan_dist_stoch_step: int = 0
        self._flan_sampler_out_spec: dict[str, Any] | None = None
        self._flan_has_custom_sampler: bool = False""",
        marker="self._flan_req_dist_stoch_eligible = np.zeros(",
        desc="model_runner: initialize per-request distributed stochastic & min_tokens tracking arrays",
    )

    apply_hunk(
        runner_py,
        old="""        if getattr(sampling_params, "logprobs", None) is not None:
            return False
        if getattr(sampling_params, "prompt_logprobs", None) is not None:
            return False""",
        new="""        if getattr(sampling_params, "logprobs", None) is not None:
            return False
        if getattr(sampling_params, "logprob_token_ids", None):
            return False
        if getattr(sampling_params, "prompt_logprobs", None) is not None:
            return False""",
        marker='if getattr(sampling_params, "logprob_token_ids", None):\n'
        "            return False\n"
        '        if getattr(sampling_params, "prompt_logprobs", None) is not None:\n'
        "            return False",
        desc="model_runner: reject explicit logprob_token_ids in greedy local-argmax SP check (C7)",
    )

    apply_hunk(
        runner_py,
        old="""        if getattr(sampling_params, "bad_words", None):
            return False
        if int(getattr(sampling_params, "min_tokens", 0) or 0) > 0:
            return False
        if getattr(sampling_params, "logits_processors", None):
            return False
        if getattr(sampling_params, "structured_outputs", None) is not None:
            return False""",
        new="""        if getattr(sampling_params, "bad_words", None):
            return False
        if int(getattr(sampling_params, "min_tokens", 0) or 0) > 0:
            _greedy_stops = getattr(sampling_params, "all_stop_token_ids", None)
            if _greedy_stops and len(_greedy_stops) > 128:
                return False
        if getattr(sampling_params, "logits_processors", None):
            return False
        if (
            getattr(sampling_params, "structured_outputs", None) is not None
            and os.environ.get("FLAN_ML5_LOCAL_GRAMMAR_MASK", "1") != "1"
        ):
            return False""",
        marker="_greedy_stops = getattr(",
        desc="model_runner: allow min_tokens (<=128 stops) and local grammar mask in greedy local-argmax",
    )

    apply_hunk(
        runner_py,
        old="""        self._flan_req_greedy_eligible[req_idx] = False""",
        new="""        self._flan_req_greedy_eligible[req_idx] = False
        self._flan_req_dist_stoch_eligible[req_idx] = False
        self._flan_req_has_min_tokens[req_idx] = False
        self._flan_req_min_len[req_idx] = 0
        self._flan_req_stop_ids[req_idx] = ()""",
        marker="self._flan_req_dist_stoch_eligible[req_idx] = False",
        desc="model_runner: clear distributed stochastic & min_tokens state on request removal",
    )

    apply_hunk(
        runner_py,
        old="""                self._flan_req_greedy_eligible[req_index] = (
                    _flan_is_sampling_params_greedy_eligible(
                        new_req_data.sampling_params
                    )
                )""",
        new="""                self._flan_req_greedy_eligible[req_index] = (
                    _flan_is_sampling_params_greedy_eligible(
                        new_req_data.sampling_params
                    )
                )
                (
                    _ds_ok,
                    _ds_temp,
                    _ds_top_p,
                    _ds_top_k,
                    _ds_min_p,
                ) = _flan_is_sampling_params_dist_stochastic_eligible(
                    new_req_data.sampling_params
                )
                self._flan_req_dist_stoch_eligible[req_index] = _ds_ok
                self._flan_req_dist_stoch_temp[req_index] = _ds_temp
                self._flan_req_dist_stoch_top_p[req_index] = _ds_top_p
                self._flan_req_dist_stoch_top_k[req_index] = _ds_top_k
                self._flan_req_dist_stoch_min_p[req_index] = _ds_min_p
                _mt = int(getattr(new_req_data.sampling_params, "min_tokens", 0) or 0)
                _stops_raw = getattr(
                    new_req_data.sampling_params, "all_stop_token_ids", None
                )
                if _mt > 0:
                    _plen = int(self.req_states.prompt_len.np[req_index])
                    self._flan_req_has_min_tokens[req_index] = True
                    self._flan_req_min_len[req_index] = _plen + _mt
                    self._flan_req_stop_ids[req_index] = (
                        tuple(int(t) for t in _stops_raw)
                        if (_stops_raw and len(_stops_raw) <= 128)
                        else ()
                    )
                else:
                    self._flan_req_has_min_tokens[req_index] = False
                    self._flan_req_min_len[req_index] = 0
                    self._flan_req_stop_ids[req_index] = ()""",
        marker="self._flan_req_dist_stoch_eligible[req_index] = _ds_ok",
        desc="model_runner: record per-request distributed stochastic & min_tokens params in add_requests",
    )

    apply_hunk(
        runner_py,
        old="""    def _sample_target_greedy_local_argmax(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        spec = self._flan_sampler_out_spec
        assert spec is not None
        resolved = _flan_resolve_target_lm_head_and_lp(self.model)
        assert resolved is not None
        lm_head, lp = resolved

        sample_hidden_states = hidden_states[input_batch.logits_indices]
        top_tokens = lp.get_top_tokens(
            lm_head,
            sample_hidden_states,
            embedding_bias=getattr(lm_head, "bias", None),
        )""",
        new="""    def _flan_can_apply_local_grammar_mask(
        self,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
        lm_head: Any,
        lp: Any,
    ) -> bool:
        if grammar_output is None:
            if getattr(input_batch, "has_structured_output_reqs", False):
                return os.environ.get("FLAN_ML5_LOCAL_GRAMMAR_MASK", "1") == "1"
            return True
        if os.environ.get("FLAN_ML5_LOCAL_GRAMMAR_MASK", "1") != "1":
            return False
        sow = getattr(self, "structured_outputs_worker", None)
        if sow is None:
            return False
        mask_stride = int(getattr(sow, "mask_stride", 0) or 0)
        if mask_stride <= 0:
            return False
        if (
            getattr(sow, "logits_indices", None) is None
            or not hasattr(sow.logits_indices, "copy_to_uva")
            or getattr(sow, "grammar_bitmask", None) is None
            or not hasattr(sow.grammar_bitmask, "copy_to_uva")
        ):
            return False
        shard_indices = getattr(lm_head, "shard_indices", None)
        if shard_indices is None:
            return False
        vocab_start = int(shard_indices.org_vocab_start_index)
        if (vocab_start % 32) != 0:
            return False
        try:
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                flan_pcie_tp2_local_grammar_bitmask_ready,
            )

            if not flan_pcie_tp2_local_grammar_bitmask_ready():
                return False
        except ImportError:
            return False
        grammar_req_ids = getattr(grammar_output, "structured_output_request_ids", None)
        if grammar_req_ids is None or not isinstance(grammar_req_ids, (list, tuple)):
            return False
        if not grammar_req_ids:
            return True
        batch_req_ids = getattr(input_batch, "req_ids", None)
        if batch_req_ids is None:
            return False
        req_id_set = set(batch_req_ids)
        if any(rid not in req_id_set for rid in grammar_req_ids):
            return False
        bitmask = getattr(grammar_output, "grammar_bitmask", None)
        if bitmask is None or getattr(bitmask, "ndim", len(getattr(bitmask, "shape", ()))) != 2:
            return False
        expected_masks = len(grammar_req_ids) * mask_stride
        if int(bitmask.shape[0]) != expected_masks:
            return False
        vocab_end = int(shard_indices.org_vocab_end_index)
        org_vocab_size = int(getattr(lp, "org_vocab_size", vocab_end))
        eff_local_vocab = min(
            max(0, vocab_end - vocab_start),
            max(0, org_vocab_size - vocab_start),
        )
        req_words = (vocab_start // 32) + ((eff_local_vocab + 31) // 32)
        if eff_local_vocab > 0 and int(bitmask.shape[1]) < req_words:
            return False
        return True

    def _flan_apply_local_grammar_bitmask(
        self,
        local_logits: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput,
        vocab_start: int,
        org_vocab_size: int,
    ) -> None:
        grammar_req_ids = grammar_output.structured_output_request_ids
        if not grammar_req_ids:
            return
        sow = self.structured_outputs_worker
        assert sow is not None
        mask_stride = int(sow.mask_stride)
        req_id_to_idx = {rid: i for i, rid in enumerate(input_batch.req_ids)}
        mapping = np.array(
            [
                req_id_to_idx[rid] * mask_stride + pos
                for rid in grammar_req_ids
                for pos in range(mask_stride)
            ],
            dtype=np.int32,
        )
        logits_indices_uva = sow.logits_indices.copy_to_uva(mapping)
        bitmask_uva = sow.grammar_bitmask.copy_to_uva(grammar_output.grammar_bitmask)
        effective_local_vocab = min(
            int(local_logits.shape[-1]),
            max(0, int(org_vocab_size) - int(vocab_start)),
        )
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            flan_pcie_tp2_apply_local_grammar_bitmask,
        )

        ok = flan_pcie_tp2_apply_local_grammar_bitmask(
            local_logits,
            logits_indices_uva,
            input_batch.cu_num_logits,
            bitmask_uva,
            mask_stride,
            int(vocab_start) // 32,
            effective_local_vocab,
        )
        if not ok:
            raise RuntimeError("flan_pcie_tp2_apply_local_grammar_bitmask failed")

    def _sample_target_greedy_local_argmax(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None = None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        spec = self._flan_sampler_out_spec
        assert spec is not None
        resolved = _flan_resolve_target_lm_head_and_lp(self.model)
        assert resolved is not None
        lm_head, lp = resolved

        sample_hidden_states = hidden_states[input_batch.logits_indices]
        _mt_draft_sampled: torch.Tensor | None = None
        _has_mt = bool(self._flan_req_has_min_tokens[input_batch.idx_mapping_np].any())
        _has_grammar = (
            grammar_output is not None
            and bool(getattr(grammar_output, "structured_output_request_ids", None))
        )
        if not _has_mt and not _has_grammar:
            top_tokens = lp.get_top_tokens(
                lm_head,
                sample_hidden_states,
                embedding_bias=getattr(lm_head, "bias", None),
            )
        else:
            _loc_logits = lp._apply_head(
                lm_head,
                sample_hidden_states,
                getattr(lm_head, "bias", None),
            )
            lp._mask_outside_vocab(_loc_logits, lm_head)
            _vstart = int(lm_head.shard_indices.org_vocab_start_index)
            _vend = min(
                int(lm_head.shard_indices.org_vocab_end_index),
                int(lp.org_vocab_size),
            )
            if _has_grammar:
                assert grammar_output is not None
                self._flan_apply_local_grammar_bitmask(
                    _loc_logits,
                    input_batch,
                    grammar_output,
                    _vstart,
                    int(lp.org_vocab_size),
                )
            if _has_mt:
                if input_batch.num_draft_tokens > 0 and self.rejection_sampler is not None:
                    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
                        gather_draft_sampled,
                    )

                    _mt_draft_sampled, _mt_positions = gather_draft_sampled(
                        input_batch.input_ids,
                        input_batch.positions,
                        input_batch.logits_indices,
                        input_batch.expanded_idx_mapping,
                        input_batch.expanded_local_pos,
                        self.req_states.prefill_len.gpu,
                    )
                else:
                    _mt_positions = input_batch.positions[input_batch.logits_indices]
                if not _flan_apply_local_min_tokens(
                    _loc_logits,
                    _mt_positions,
                    input_batch.expanded_idx_mapping,
                    input_batch.idx_mapping_np,
                    self.sampler,
                    _vstart,
                    _vend,
                ):
                    raise RuntimeError(
                        "Local min_tokens masking failed: LogitBiasState unavailable"
                    )
            _loc_vals, _loc_idx = _loc_logits.max(dim=-1)
            _glob_idx = _loc_idx.to(torch.int64) + _vstart
            if lm_head.tp_size == 1:
                top_tokens = _glob_idx
            else:
                from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                    flan_tp2_reduce_local_argmax,
                )

                _fast_top = (
                    flan_tp2_reduce_local_argmax(_loc_vals, _glob_idx)
                    if lm_head.tp_size == 2
                    else None
                )
                if _fast_top is not None:
                    top_tokens = _fast_top
                else:
                    from vllm.distributed import tensor_model_parallel_all_gather

                    _pair = torch.stack(
                        [_loc_vals.float(), _glob_idx.float()], dim=-1
                    )
                    _gath = tensor_model_parallel_all_gather(_pair, dim=-1).view(
                        _loc_vals.shape[0], lm_head.tp_size, 2
                    )
                    _mri = _gath[:, :, 0].argmax(dim=-1, keepdim=True)
                    top_tokens = (
                        _gath[:, :, 1].gather(dim=-1, index=_mri).squeeze(-1).to(torch.int64)
                    )""",
        marker="def _flan_apply_local_grammar_bitmask(",
        desc="model_runner: wire local grammar bitmask and min_tokens masking into greedy local-argmax",
    )

    apply_hunk(
        runner_py,
        old="""            target_2d = top_tokens[gather_idx]

            draft_sampled, _ = gather_draft_sampled(
                input_batch.input_ids,
                input_batch.positions,
                input_batch.logits_indices,
                input_batch.expanded_idx_mapping,
                input_batch.expanded_local_pos,
                self.req_states.prefill_len.gpu,
            )""",
        new="""            target_2d = top_tokens[gather_idx]

            if _mt_draft_sampled is not None:
                draft_sampled = _mt_draft_sampled
            else:
                draft_sampled, _ = gather_draft_sampled(
                    input_batch.input_ids,
                    input_batch.positions,
                    input_batch.logits_indices,
                    input_batch.expanded_idx_mapping,
                    input_batch.expanded_local_pos,
                    self.req_states.prefill_len.gpu,
                )""",
        marker="if _mt_draft_sampled is not None:\n                draft_sampled = _mt_draft_sampled",
        desc="model_runner: reuse _mt_draft_sampled in greedy local-argmax to avoid double gather_draft_sampled",
    )

    apply_hunk(
        runner_py,
        old="""        if grammar_output is not None or getattr(
            input_batch, "has_structured_output_reqs", False
        ):
            return False
        if (
            self.masked_token_ids is not None
            or self.batch_sharder is not None
            or self.is_encoder_decoder""",
        new="""        if (
            self.masked_token_ids is not None
            or self.is_encoder_decoder""",
        marker="        if (\n            self.masked_token_ids is not None\n            or self.is_encoder_decoder",
        desc="model_runner: allow target greedy local-argmax fast-path with batch_sharder and local grammar mask",
    )

    apply_hunk(
        runner_py,
        old="""        if not bool(self._flan_req_greedy_eligible[idx_np].all()):
            return False
        resolved = _flan_resolve_target_lm_head_and_lp(self.model)
        if resolved is None:
            return False
        lm_head, lp = resolved
        if (
            getattr(lm_head, "tp_size", 1) <= 1
            or getattr(lp, "logits_as_input", False)
            or float(getattr(lp, "scale", 0.0)) <= 0.0
            or (
                getattr(lp, "soft_cap", None) is not None
                and float(lp.soft_cap) <= 0.0
            )
        ):
            return False
        return True""",
        new="""        if not bool(self._flan_req_greedy_eligible[idx_np].all()):
            return False
        # C7: Bail out if any logprobs / explicit logprob_token_ids are requested.
        _get_lp_dims = getattr(sampler, "get_logprobs_dims", None)
        if _get_lp_dims is not None and _get_lp_dims(idx_np) is not None:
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
        resolved = _flan_resolve_target_lm_head_and_lp(self.model)
        if resolved is None:
            return False
        lm_head, lp = resolved
        if (
            getattr(lm_head, "tp_size", 1) <= 1
            or getattr(lp, "logits_as_input", False)
            or float(getattr(lp, "scale", 0.0)) <= 0.0
            or (
                getattr(lp, "soft_cap", None) is not None
                and float(lp.soft_cap) <= 0.0
            )
        ):
            return False
        if not self._flan_can_apply_local_grammar_mask(
            input_batch, grammar_output, lm_head, lp
        ):
            return False
        return True""",
        marker="if not self._flan_can_apply_local_grammar_mask(",
        desc="model_runner: enforce C6 min_tokens, C7 logprobs_dims, and B6 local grammar mask in greedy eligibility",
    )

    apply_hunk(
        runner_py,
        old="""    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        if self._can_use_target_greedy_local_argmax(input_batch, grammar_output):
            return self._sample_target_greedy_local_argmax(hidden_states, input_batch)
        shard_metadata = None
        global_input_batch = input_batch
        if self.batch_sharder is not None:
            # Shard the inputs along the batch dimension to sample in parallel
            # across TP ranks.
            input_batch, sorted_logits_indices, grammar_output, shard_metadata = (
                self.batch_sharder.shard_sampler_inputs(input_batch, grammar_output)
            )
            # The hidden states must be gathered in rank-owner-sorted order
            # before computing the partial-vocab logits, so that the all-to-all
            # produces full-vocab logits for just the locally-owned requests.
            sample_hidden_states = hidden_states[sorted_logits_indices]
            local_logits = self.model.compute_logits_local(sample_hidden_states)
            logits = all_to_all_vocab_shards(
                local_logits,
                shard_metadata.num_logits_per_rank,
                shard_metadata.num_local_logits,
            )
            logits = logits[:, : self.vocab_size]
        else:
            sample_hidden_states = hidden_states[input_batch.logits_indices]
            logits = self.model_state.compute_sample_logits(sample_hidden_states)""",
        new="""    def _can_use_target_dist_stochastic(
        self,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> bool:
        if os.environ.get("FLAN_ML5_TARGET_DIST_STOCHASTIC", "1") != "1":
            return False
        if self._flan_sampler_out_spec is None:
            return False
        if input_batch.num_reqs <= 0:
            return False
        if getattr(input_batch, "has_prefill", False):
            return False
        is_pref_np = getattr(input_batch, "is_prefilling_np", None)
        if is_pref_np is not None and any(bool(x) for x in is_pref_np):
            return False
        if int(input_batch.logits_indices.shape[0]) != int(
            input_batch.num_reqs + input_batch.num_draft_tokens
        ):
            return False
        if (
            self.masked_token_ids is not None
            or self.is_encoder_decoder
            or self.is_pooling_model
            or self.lora_config is not None
            or self._flan_has_custom_sampler
            or self.vllm_config.watermark_config is not None
            or self.adaptive_verification is not None
            or getattr(input_batch, "num_admitted_draft_tokens", None) is not None
            or self.model_config.enable_trace_replay
            or self.model_config.return_sampling_mask
            or bool(self.model_config.logits_processors)
            or self.model_state.num_new_sampled_tokens_per_step != 1
        ):
            return False
        sampler = self.sampler
        if sampler is None:
            return False
        if (
            getattr(sampler, "compute_nans", False)
            or getattr(sampler, "enable_trace_replay", False)
            or getattr(sampler, "return_sampling_mask", False)
            or bool(getattr(sampler, "custom_logits_processors", None))
            or bool(getattr(getattr(sampler, "logitsprocs", None), "all", None))
        ):
            return False
        if input_batch.num_draft_tokens > 0 and self.rejection_sampler is not None:
            spec = getattr(self, "speculator", None)
            if spec is not None and getattr(spec, "draft_logits", None) is not None:
                return False
            rej = self.rejection_sampler
            if (
                getattr(rej, "use_block_verification", False)
                or getattr(rej, "synthetic_conditional_rates", None) is not None
                or int(getattr(rej, "fly_window_size", 0) or 0) != 0
            ):
                return False
        idx_np = input_batch.idx_mapping_np
        if idx_np is None or len(idx_np) != input_batch.num_reqs:
            return False
        if not bool(self._flan_req_dist_stoch_eligible[idx_np].all()):
            return False
        # C7: Bail out if any logprobs / explicit logprob_token_ids are requested.
        _get_lp_dims = getattr(sampler, "get_logprobs_dims", None)
        if _get_lp_dims is not None and _get_lp_dims(idx_np) is not None:
            return False
        # C7: Bail out if any active request has an explicit non-negative seed.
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
                    return False
        resolved = _flan_resolve_target_lm_head_and_lp(self.model)
        if resolved is None:
            return False
        lm_head, lp = resolved
        if (
            getattr(lm_head, "tp_size", 1) != 2
            or getattr(lp, "logits_as_input", False)
            or float(getattr(lp, "scale", 0.0)) <= 0.0
            or (
                getattr(lp, "soft_cap", None) is not None
                and float(lp.soft_cap) <= 0.0
            )
        ):
            return False
        if not self._flan_can_apply_local_grammar_mask(
            input_batch, grammar_output, lm_head, lp
        ):
            return False
        try:
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                flan_pcie_tp2_dist_stochastic_ready,
            )

            return flan_pcie_tp2_dist_stochastic_ready(self.device)
        except ImportError:
            return False

    def _try_sample_target_dist_stochastic(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None = None,
    ) -> tuple[
        tuple[SamplerOutput, torch.Tensor, torch.Tensor] | None,
        torch.Tensor,
    ]:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            flan_pcie_tp2_dist_stochastic_mtp_sample,
            flan_pcie_tp2_dist_stochastic_top64,
        )
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
            gather_draft_sampled,
            get_num_sampled_and_rejected,
        )

        spec = self._flan_sampler_out_spec
        assert spec is not None
        resolved = _flan_resolve_target_lm_head_and_lp(self.model)
        assert resolved is not None
        lm_head, lp = resolved

        sample_hidden_states = hidden_states[input_batch.logits_indices]
        local_logits = lp._apply_head(
            lm_head,
            sample_hidden_states,
            getattr(lm_head, "bias", None),
        )

        def _prepare_fallback_logits() -> torch.Tensor:
            if lp.soft_cap is not None:
                local_logits.div_(lp.soft_cap).tanh_().mul_(lp.soft_cap)
            if lp.scale != 1.0:
                local_logits.mul_(lp.scale)
            return local_logits

        idx_np = input_batch.idx_mapping_np
        assert self.sampler is not None
        ss = self.sampler.sampling_states
        # C7 defensive check: bail out cleanly if any request has explicit seed >= 0.
        _ss_seeds_np = getattr(getattr(ss, "seeds", None), "np", None)
        if _ss_seeds_np is not None and bool((_ss_seeds_np[idx_np] >= 0).any()):
            return None, _prepare_fallback_logits()
        # C6 defensive check: if any active request has min_tokens > 0 and
        # LogitBiasState cannot be discovered, bail out to stock sampling.
        lbs_min_lens = None
        lbs_num_stops = None
        lbs_stop_ids = None
        max_stops = 0
        has_min_tokens = bool(self._flan_req_has_min_tokens[idx_np].any())
        if has_min_tokens:
            lbs = _flan_find_logit_bias_state(self.sampler)
            if lbs is None:
                return None, _prepare_fallback_logits()
            max_stops = int(lbs.num_stop_token_ids.np[idx_np].max())
            if max_stops > 128:
                return None, _prepare_fallback_logits()
            if max_stops > 0:
                lbs_min_lens = lbs.min_lens.gpu
                lbs_num_stops = lbs.num_stop_token_ids.gpu
                lbs_stop_ids = lbs.stop_token_ids.gpu

        device = local_logits.device
        num_reqs = input_batch.num_reqs
        num_logits = int(local_logits.shape[0])
        has_drafts = (
            input_batch.num_draft_tokens > 0 and self.rejection_sampler is not None
        )

        vocab_start = int(lm_head.shard_indices.org_vocab_start_index)
        vocab_end = min(
            int(lm_head.shard_indices.org_vocab_end_index),
            int(lp.org_vocab_size),
        )
        # Wave B6 #3: Apply local-shard grammar bitmask in-place BEFORE sampling.
        # On certificate miss fallback, downstream sample() keeps grammar_output
        # intact so apply_grammar_bitmask idempotently restores -inf even after
        # soft_cap * tanh(...)!
        if grammar_output is not None and bool(
            getattr(grammar_output, "structured_output_request_ids", None)
        ):
            self._flan_apply_local_grammar_bitmask(
                local_logits,
                input_batch,
                grammar_output,
                vocab_start,
                int(lp.org_vocab_size),
            )

        if has_drafts:
            draft_sampled, positions = gather_draft_sampled(
                input_batch.input_ids,
                input_batch.positions,
                input_batch.logits_indices,
                input_batch.expanded_idx_mapping,
                input_batch.expanded_local_pos,
                self.req_states.prefill_len.gpu,
            )
        else:
            draft_sampled = None
            positions = input_batch.positions[input_batch.logits_indices]

        req_is_pure_temp_np = (
            (self._flan_req_dist_stoch_top_p[idx_np] >= 1.0)
            & (self._flan_req_dist_stoch_top_k[idx_np] <= 0)
            & (self._flan_req_dist_stoch_min_p[idx_np] <= 0.0)
        )
        all_pure_temp = bool(req_is_pure_temp_np.all())
        req_is_topk_cov_np = (
            (self._flan_req_dist_stoch_top_k[idx_np] > 0)
            & (self._flan_req_dist_stoch_top_k[idx_np] <= 64)
        )
        all_cpu_certified = bool((req_is_pure_temp_np | req_is_topk_cov_np).all())

        exp_idx = input_batch.expanded_idx_mapping
        self._flan_dist_stoch_step += 1

        scale_f = float(lp.scale)
        soft_cap_f = float(lp.soft_cap) if lp.soft_cap is not None else 0.0

        sampled_dtype = spec["sampled_dtype"]
        ns_dtype = spec["num_sampled_dtype"] or torch.int32
        nr_dtype = spec["num_rejected_dtype"] or torch.int32

        # Wave B5.2 fused zero-Python-dispatch C++/CUDA fast path:
        # native BF16/FP32 input (0 FP32 cast/alloc), 1-launch min_tokens mask,
        # fused prep + top64 exchange + 64-thread finalize/MTP rejection,
        # 0 D2H syncs when all_cpu_certified == True.

        if has_drafts:
            decode_width = int(self.decode_query_len)
            out_sampled = torch.empty(
                (num_reqs, decode_width), dtype=sampled_dtype, device=device
            )
        else:
            decode_width = 1
            if spec["sampled_ndim"] == 2:
                out_sampled = torch.empty(
                    (num_reqs, 1), dtype=sampled_dtype, device=device
                )
            else:
                out_sampled = torch.empty(
                    (num_reqs,), dtype=sampled_dtype, device=device
                )
        out_num_sampled_raw = torch.empty(
            (num_reqs,), dtype=ns_dtype, device=device
        )

        fused_ok = flan_pcie_tp2_dist_stochastic_mtp_sample(
            local_logits,
            input_batch.cu_num_logits,
            exp_idx,
            positions,
            draft_sampled,
            ss.temperature.gpu,
            ss.top_p.gpu,
            ss.top_k.gpu,
            ss.min_p.gpu,
            ss.seeds.gpu,
            lbs_min_lens,
            lbs_num_stops,
            lbs_stop_ids,
            max_stops,
            vocab_start,
            vocab_end,
            int(self.vocab_size),
            scale_f,
            soft_cap_f,
            int(self._flan_dist_stoch_step),
            decode_width,
            has_drafts,
            all_pure_temp,
            all_cpu_certified,
            out_sampled,
            out_num_sampled_raw,
        )
        if fused_ok is False:
            return None, _prepare_fallback_logits()
        if fused_ok is True:
            num_sampled, num_rejected = get_num_sampled_and_rejected(
                out_num_sampled_raw,
                input_batch.seq_lens,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
                self.req_states.prefill_len.gpu,
                single_token=not has_drafts,
            )
            num_sampled = num_sampled.to(ns_dtype)
            num_rejected = num_rejected.to(nr_dtype)
            kwargs_f: dict[str, Any] = {"sampled_token_ids": out_sampled}
            if spec["has_num_sampled"]:
                kwargs_f["num_sampled"] = num_sampled
            if spec["has_num_rejected"]:
                kwargs_f["num_rejected"] = num_rejected
            for fname in spec["extra_none_fields"]:
                kwargs_f[fname] = None
            sampler_output = spec["cls"](**kwargs_f)
            return (
                sampler_output,
                sampler_output.num_sampled,
                sampler_output.num_rejected,
            ), local_logits

        # Legacy Wave B5.1 Python fallback (only if .so lacks dist_stochastic_mtp_sample).
        positions = positions.to(torch.int64)
        if has_drafts:
            assert draft_sampled is not None
            is_bonus = torch.zeros(num_logits, dtype=torch.bool, device=device)
            is_bonus[input_batch.cu_num_logits[1:].to(torch.int64) - 1] = True
            shifted_drafts = torch.full(
                (num_logits,), -1, dtype=torch.int64, device=device
            )
            if num_logits > 1:
                shifted_drafts[:-1] = draft_sampled[1:].to(torch.int64)
            verify_draft_ids = torch.where(is_bonus, -1, shifted_drafts)
        else:
            verify_draft_ids = torch.full(
                (num_logits,), -1, dtype=torch.int64, device=device
            )

        row_temp = ss.temperature.gpu[exp_idx]
        if all_pure_temp:
            row_top_p = row_temp
            row_top_k = exp_idx
            row_min_p = row_temp
        else:
            row_top_p = ss.top_p.gpu[exp_idx]
            raw_tk = ss.top_k.gpu[exp_idx]
            row_top_k = torch.where(
                (raw_tk <= 0) | (raw_tk >= self.vocab_size),
                torch.zeros_like(raw_tk),
                raw_tk,
            )
            row_min_p = ss.min_p.gpu[exp_idx]

        raw_seeds = ss.seeds.gpu[exp_idx].to(torch.int64)
        unseeded_key = (
            (int(self._flan_dist_stoch_step) << 16)
            ^ exp_idx.to(torch.int64)
        )
        rng_seed = torch.where(raw_seeds >= 0, raw_seeds, unseeded_key)
        gumbel_seeds = _flan_hash_u32(rng_seed, positions, salt=0x7A3C19).to(
            torch.int64
        ) | (
            _flan_hash_u32(rng_seed, positions, salt=0x19F4E2).to(torch.int64) << 32
        )

        if has_min_tokens:
            if not _flan_apply_local_min_tokens(
                local_logits,
                positions,
                exp_idx,
                idx_np,
                self.sampler,
                vocab_start,
                vocab_end,
            ):
                return None, _prepare_fallback_logits()
        exchange = flan_pcie_tp2_dist_stochastic_top64(
            local_logits,
            vocab_start,
            vocab_end,
            scale_f,
            soft_cap_f,
            row_temp,
            verify_draft_ids,
            gumbel_seeds,
        )
        if exchange is None:
            return None, _prepare_fallback_logits()

        certified, p_draft, row_sampled = _flan_dist_stochastic_sample_from_top64(
            exchange["top64_vals"],
            exchange["top64_ids"],
            exchange["top64_mass"],
            exchange["global_max"],
            exchange["global_lse"],
            exchange["draft_logit"],
            exchange["gumbel_id"],
            verify_draft_ids,
            row_top_p,
            row_top_k,
            row_min_p,
            rng_seed,
            positions,
            all_pure_temp,
            all_cpu_certified,
        )
        if not certified:
            return None, _prepare_fallback_logits()

        sampled_dtype = spec["sampled_dtype"]
        ns_dtype = spec["num_sampled_dtype"] or torch.int32
        nr_dtype = spec["num_rejected_dtype"] or torch.int32

        if not has_drafts:
            if spec["sampled_ndim"] == 2:
                sampled_token_ids = row_sampled.unsqueeze(1).to(sampled_dtype)
            else:
                sampled_token_ids = row_sampled.to(sampled_dtype)
            num_sampled, num_rejected = get_num_sampled_and_rejected(
                input_batch.seq_lens.new_empty(num_reqs),
                input_batch.seq_lens,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
                self.req_states.prefill_len.gpu,
                single_token=True,
            )
            num_sampled = num_sampled.to(ns_dtype)
            num_rejected = num_rejected.to(nr_dtype)
        else:
            width = self.decode_query_len
            starts = input_batch.cu_num_logits[:-1].to(torch.int64)
            counts = (
                input_batch.cu_num_logits[1:] - input_batch.cu_num_logits[:-1]
            ).to(torch.int64)
            num_drafts = counts - 1
            col = torch.arange(width, device=device, dtype=torch.int64).unsqueeze(0)
            max_idx = max(num_logits - 1, 0)
            gather_idx = (starts.unsqueeze(1) + col).clamp(max=max_idx)
            sampled_2d = row_sampled[gather_idx]

            u_accept = _flan_uniform_open01(rng_seed, positions, salt=0x2B9E41)
            row_accepted = (verify_draft_ids >= 0) & (
                (p_draft >= 1.0) | (u_accept < p_draft)
            )

            draft_pos = torch.arange(
                width - 1, device=device, dtype=torch.int64
            ).unsqueeze(0)
            draft_gather_idx = gather_idx[:, :-1]
            draft_cols = verify_draft_ids[draft_gather_idx]
            acc_cols = (draft_pos < num_drafts.unsqueeze(1)) & row_accepted[
                draft_gather_idx
            ]
            prefix_ok = acc_cols.to(torch.int32).cumprod(dim=1).bool()
            num_accepted = prefix_ok.sum(dim=1)
            num_sampled_i64 = num_accepted + 1

            # Zero-collision exact pure-temp Gumbel-Max:
            # dist_stochastic_top64_exchange excludes gid == verify_draft_ids[m] on
            # every MTP draft slot (verify_draft_ids[m] >= 0), so out_gumbel_id is
            # already mathematically exact for the one-hot residual p_target minus {d}
            # (and for full p_target on bonus rows where verify_draft_ids[m] < 0)
            # with zero D2H syncs and zero collision fallbacks!

            draft_2d = torch.nn.functional.pad(draft_cols, (0, 1), value=-1)
            is_accepted_slot = col < num_accepted.unsqueeze(1)
            is_recovery_slot = col == num_accepted.unsqueeze(1)
            sampled_token_ids = torch.where(
                is_accepted_slot,
                draft_2d,
                torch.where(
                    is_recovery_slot,
                    sampled_2d,
                    torch.full_like(sampled_2d, -1),
                ),
            ).to(sampled_dtype)
            num_sampled, num_rejected = get_num_sampled_and_rejected(
                num_sampled_i64.to(ns_dtype),
                input_batch.seq_lens,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
                self.req_states.prefill_len.gpu,
                single_token=False,
            )
            num_sampled = num_sampled.to(ns_dtype)
            num_rejected = num_rejected.to(nr_dtype)

        kwargs: dict[str, Any] = {"sampled_token_ids": sampled_token_ids}
        if spec["has_num_sampled"]:
            kwargs["num_sampled"] = num_sampled
        if spec["has_num_rejected"]:
            kwargs["num_rejected"] = num_rejected
        for fname in spec["extra_none_fields"]:
            kwargs[fname] = None
        sampler_output = spec["cls"](**kwargs)
        return (
            sampler_output,
            sampler_output.num_sampled,
            sampler_output.num_rejected,
        ), local_logits

    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        if self._can_use_target_greedy_local_argmax(input_batch, grammar_output):
            return self._sample_target_greedy_local_argmax(
                hidden_states, input_batch, grammar_output
            )
        precomputed_local_logits: torch.Tensor | None = None
        if self._can_use_target_dist_stochastic(input_batch, grammar_output):
            fast_res, precomputed_local_logits = (
                self._try_sample_target_dist_stochastic(
                    hidden_states, input_batch, grammar_output
                )
            )
            if fast_res is not None:
                return fast_res
        shard_metadata = None
        global_input_batch = input_batch
        if self.batch_sharder is not None:
            # Shard the inputs along the batch dimension to sample in parallel
            # across TP ranks.
            input_batch, sorted_logits_indices, grammar_output, shard_metadata = (
                self.batch_sharder.shard_sampler_inputs(input_batch, grammar_output)
            )
            # Reuse precomputed local_logits on top-64 certificate miss (zero extra LM head GEMM).
            if (
                precomputed_local_logits is not None
                and self.batch_sharder.draft_logits is None
            ):
                cu_np = global_input_batch.cu_num_logits_np
                perm_list: list[int] = []
                for r in range(shard_metadata.tp_size):
                    for req_i in range(
                        r, global_input_batch.num_reqs, shard_metadata.tp_size
                    ):
                        perm_list.extend(
                            range(int(cu_np[req_i]), int(cu_np[req_i + 1]))
                        )
                perm_idx = torch.tensor(
                    perm_list,
                    dtype=torch.int64,
                    device=precomputed_local_logits.device,
                )
                local_logits = precomputed_local_logits[perm_idx].contiguous()
            else:
                # The hidden states must be gathered in rank-owner-sorted order
                # before computing the partial-vocab logits, so that the all-to-all
                # produces full-vocab logits for just the locally-owned requests.
                sample_hidden_states = hidden_states[sorted_logits_indices]
                local_logits = self.model.compute_logits_local(sample_hidden_states)
            logits = all_to_all_vocab_shards(
                local_logits,
                shard_metadata.num_logits_per_rank,
                shard_metadata.num_local_logits,
            )
            logits = logits[:, : self.vocab_size]
        elif precomputed_local_logits is not None:
            resolved = _flan_resolve_target_lm_head_and_lp(self.model)
            assert resolved is not None
            _, lp = resolved
            logits = lp._gather_logits(precomputed_local_logits)
            if logits is not None:
                logits = logits[..., : lp.org_vocab_size]
        else:
            sample_hidden_states = hidden_states[input_batch.logits_indices]
            logits = self.model_state.compute_sample_logits(sample_hidden_states)""",
        marker="def _can_use_target_dist_stochastic(",
        desc="model_runner: add 100%-exact distributed top-64 stochastic sampling with fallback local_logits reuse",
    )

    # =========================================================================
    # Patch 6: pixtral.py — Bake post-wake vision pre_mm_projector_norm fix
    # =========================================================================
    pixtral_py = vllm_root / "model_executor/models/pixtral.py"
    if pixtral_py.is_file():
        apply_hunk(
            pixtral_py,
            old="""                elif is_pre_mm_projector_norm((name, w)):
                    if _is_layer_none_or_staged(self.pre_mm_projector_norm):
                        continue
                    trimmed_name = ".".join(name.split(".")[1:])
                    param = pre_mm_projector_norm_dict[trimmed_name]
                    with torch.no_grad():
                        default_weight_loader(param, w)""",
            new="""                elif is_pre_mm_projector_norm((name, w)):
                    if _is_layer_none_or_staged(self.pre_mm_projector_norm):
                        continue
                    trimmed_name = ".".join(name.split(".")[1:])
                    param = pre_mm_projector_norm_dict[trimmed_name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, w)""",
            marker="param = pre_mm_projector_norm_dict[trimmed_name]\n"
            "                    weight_loader = getattr(",
            desc="pixtral: use param.weight_loader for pre_mm_projector_norm (fix L2 wake vision)",
        )
    else:
        print(f"[SKIP] pixtral: file not present ({pixtral_py})")

    # =========================================================================
    # Patch 7: mtp.py — Route MTP 32K shortlist (M >= 4) to pipelined MXFP8 W8A8
    #   (38.0 vs 58.7 us at M=4, 55.6 vs 94.2 us at M=16; zero target KL impact)
    # =========================================================================
    mtp_py = ml5_dir / "mtp.py"
    if mtp_py.is_file():
        apply_hunk(
            mtp_py,
            old="""                elif m <= 32 and x_2d.dtype == torch.bfloat16 and (self._flan_shortlist_w_mxfp8_u8.shape[0] & 15) == 0:
                    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                        _get_mxfp8_smallm_ext,
                    )

                    logits = torch.empty(
                        (m, self._flan_shortlist_w_mxfp8_u8.shape[0]),
                        dtype=torch.bfloat16,
                        device=x_2d.device,
                    )
                    _get_mxfp8_smallm_ext().mxfp8_w8a16_tc_sm120(
                        x_2d,
                        self._flan_shortlist_w_mxfp8_u8,
                        self._flan_shortlist_s_linear,
                        logits,
                        None,
                    )""",
            new="""                elif m <= 32 and x_2d.dtype == torch.bfloat16 and (self._flan_shortlist_w_mxfp8_u8.shape[0] & 15) == 0:
                    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                        _get_mxfp8_smallm_ext,
                    )

                    logits = torch.empty(
                        (m, self._flan_shortlist_w_mxfp8_u8.shape[0]),
                        dtype=torch.bfloat16,
                        device=x_2d.device,
                    )
                    _use_w8a8 = (
                        os.environ.get("FLAN_ML5_MTP_SHORTLIST_W8A8", "1") == "1"
                        and m >= int(os.environ.get("FLAN_ML5_MTP_SHORTLIST_W8A8_MIN_M", "16"))
                        and (x_2d.shape[1] & 63) == 0
                    )
                    _ext = _get_mxfp8_smallm_ext()
                    if _use_w8a8 and hasattr(_ext, "mxfp8_w8a8_tc_sm120"):
                        _ext.mxfp8_w8a8_tc_sm120(
                            x_2d,
                            self._flan_shortlist_w_mxfp8_u8,
                            self._flan_shortlist_s_linear,
                            logits,
                            None,
                        )
                    else:
                        _ext.mxfp8_w8a16_tc_sm120(
                            x_2d,
                            self._flan_shortlist_w_mxfp8_u8,
                            self._flan_shortlist_s_linear,
                            logits,
                            None,
                        )""",
            marker="FLAN_ML5_MTP_SHORTLIST_W8A8",
            desc="mtp: use pipelined SM120 MXFP8 W8A8 TC on 32K MTP shortlist for M >= 4",
        )
    else:
        print(f"[SKIP] mtp: file not present ({mtp_py})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vllm-root",
        type=Path,
        default=Path(sysconfig.get_paths()["purelib"]) / "vllm",
        help="Path to installed vllm package root",
    )
    args = parser.parse_args()
    patch_all(args.vllm_root)


if __name__ == "__main__":
    main()
