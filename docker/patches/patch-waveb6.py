#!/usr/bin/env python3
"""Wave B6.1 (`r12-waveb6`) Astra-hardened lossless runtime optimizations on top of nemochonk-vllm:r11-waveb5.

Idempotent, Level-2 sleep/wake safe, CUDA-graph safe, env-gated patch script
for Mistral 5 NemoChonk-Nano-95B-A7B on flan (2x RTX 5090, SM120, TP=2, MTP=3,
FITQ 2.0 3.15bpw, NVFP4 KV cache):

1. Patch 1 — MXFP8 W8A16 Wave B6 (`kSafeScale` + `M=1` GEMV, Astra P1-1 & P1-4)
   (`flan_ml5_1m.py`, `flashinfer.py`, `mtp.py`):
   - `FLAN_ML5_MXFP8_SAFE_SCALES` (default "1"): certify every UE8M0 linear
     scale tensor in [10, 142] AND zero E4M3 NaN weights (`0x7f`/`0xff`) via
     `_flan_mxfp8_smallm_C.check_mxfp8_weights_and_scales_safe` (falling back
     to `check_mxfp8_scales_safe` only when `weight_u8 is None` or older ext)
     on BOTH cold load AND Level 2 wake reload (in `FlashInferCutlassMxfp8LinearKernel`,
     `FlanOnlineMxfp8LinearMethod`, and `MistralLarge5MTP` shortlist).
   - Fail-closed Level-2 wake (`P1-1`): if an in-place reload downgrades a
     previously certified safe layer/shortlist from `True` to `False`, raise
     `RuntimeError` rather than replaying captured `kSafeScale=true` CUDA graphs.
   - Route `m >= 1` in `w8a16` mode (keeping `m >= 2` for `w8a8`) to
     `mxfp8_w8a16_tc_sm120(..., safe_scales=...)`, unlocking the 2-warp M=1 GEMV
     kernel and `kSafeScale` fast path with backward-compatible 5-arg fallback.

2. Patch 2 — Astra #5 (SM120 PTX `cvt.rn.f16x2.e2m1x2`) + Pro H5 (Compacted
   Unique-Row BF16 Prefill Gather >32K, Astra P1-7 & P1-8 & P2)
   (`flan_ml5_1m.py`, `sparse_mqa.py`):
   - `FLAN_ML5_NVFP4_PTX_DEQUANT` (default "1"): hardware SM120 inline PTX
     `_e2m1x2_dequant_ptx` inside `_compute_nvfp4_tile` and
     `_gather_mqa_nvfp4_rows_kernel` (clean software fallback when =0 or <SM120).
   - `FLAN_ML5_NVFP4_PREFILL_COMPACT` (default "1"),
     `FLAN_ML5_NVFP4_PREFILL_COMPACT_MIN_TOKENS` (default "128"),
     `FLAN_ML5_NVFP4_PREFILL_COMPACT_MIN_SUBCHUNK` (default "256"):
     ephemeral atomic int32 bitmap + `valid_counts`-masked mark/remap/sanitize
     kernels + deterministic `output.zero_()` on `u_cnt == 0` + iterative
     worklist unique-row compaction into the existing 32K-row BF16 prefill
     workspace on scheduler-derived prefill spans of BOTH `prefill is None` and
     `fp8.stop` branches of `SparseMQAImpl.forward()` (zero persistent VRAM,
     bypassed during decode and CUDA graph capture).

3. Patch 3 — Astra #4 (MTP `L40` Cache-Only Prefill, Astra P1-9 & P1-10 & P2)
   (`indexer.py`, `sparse_mqa.py`, `mtp.py`, `speculator.py`):
   - `FLAN_ML5_MTP_CACHE_ONLY_PREFILL` (default "1"): when
     `TargetDependentARSpeculator._prefill` runs with `skip_sample=True`,
     `dummy_run=False`, `is_profile=False`, non-capturing eager mode, valid MM
     coverage (`P1-10`), and atomic `can_run_cache_only_prefill_for_step(...)`
     pre-validation of BOTH attention KV and indexer K-cache metadata/mappings/
     storage (`P1-9`), run only embedding/eagle_linear/input_layernorm/qkv_proj
     + KV cache write + indexer `wk_weights_proj`/`k_norm`/K-cache write,
     skipping attention, `o_proj`, MoE/shared MLP, and final norm.

4. Patch 4 — Wave B6 PCIe Bulk AR (Pipelined BF16 + Decode `PREFER_OVER_FI` +
   Opt-In KL-Gated `INT8_PREFILL`, Astra P0-1, P0-5, P1-6 & P2)
   (`cuda_communicator.py`, `flan_ml5_1m.py`):
   - Default `FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI=1` and
     `FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI_ELEMS=147456` (`48 * 3072`).
   - Exchange and validate `slot_bytes` alongside IPC `handle_bytes` in
     `init_flan_pcie_tp2_bulk`, passing `(peer_handle_bytes, peer_slot_bytes)`
     to `ws.open_peer_handle` with 1-arg backward-compat fallback (`P0-5`).
   - Rank-invariant INT8-vs-BF16 protocol decision (pointer alignment normalized
     AFTER protocol selection, `P0-1`), forced `symmetric=True` in serving
     (`P1-6`), and `blocks=0` delegation so C++ `choose_ar_blocks` resolves all
     env var precedence uniformly (`P2`).
   - Keep `FLAN_ML5_PCIE_BULK_AR_INT8_PREFILL=0` OFF by default (strictly opt-in).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import py_compile
import sysconfig

EXPECTED_TARGET_COUNT = 7
EXPECTED_HUNK_COUNT = 33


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
    ml5_dir = vllm_root / "models/mistral/mistral_large5/nvidia"
    touched: list[Path] = []

    # =========================================================================
    # Patch 1 & 2 & 4a: flan_ml5_1m.py
    #   - MXFP8 Wave B6 kSafeScale certification + M=1 W8A16 GEMV dispatch
    #   - Astra #5 SM120 PTX cvt.rn.f16x2.e2m1x2
    #   - Pro H5 compacted unique-row BF16 prefill gather (>32K)
    #   - PCIe Bulk AR opt-in KL-gated INT8 prefill + shape-aware blocks=0
    # =========================================================================
    flan_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/flan_ml5_1m.py"
    )
    touched.append(flan_py)

    apply_hunk(
        flan_py,
        old="""_USE_MXFP8_TC = os.environ.get("FLAN_ML5_MXFP8_TC", "1") == "1"
_MXFP8_TC_MODE = os.environ.get("FLAN_ML5_MXFP8_TC_MODE", "w8a16").strip().lower()""",
        new="""_USE_MXFP8_TC = os.environ.get("FLAN_ML5_MXFP8_TC", "1") == "1"
_MXFP8_TC_MODE = os.environ.get("FLAN_ML5_MXFP8_TC_MODE", "w8a16").strip().lower()
_USE_MXFP8_SAFE_SCALES = os.environ.get("FLAN_ML5_MXFP8_SAFE_SCALES", "1") == "1"
_MXFP8_SMALLM_SAFE_EXT_ID: int | None = None
_MXFP8_SMALLM_SAFE_SUPPORTED: bool = False


def _mxfp8_smallm_supports_safe_scales(tc_ext) -> bool:
    global _MXFP8_SMALLM_SAFE_EXT_ID, _MXFP8_SMALLM_SAFE_SUPPORTED
    if tc_ext is None:
        return False
    ext_id = id(tc_ext)
    if _MXFP8_SMALLM_SAFE_EXT_ID != ext_id:
        _MXFP8_SMALLM_SAFE_EXT_ID = ext_id
        _MXFP8_SMALLM_SAFE_SUPPORTED = hasattr(
            tc_ext, "check_mxfp8_weights_and_scales_safe"
        ) or hasattr(tc_ext, "check_mxfp8_scales_safe")
    return _MXFP8_SMALLM_SAFE_SUPPORTED


def _certify_mxfp8_scales_safe(
    scale_linear: torch.Tensor | None,
    weight_u8: torch.Tensor | None = None,
) -> bool:
    if (
        not _USE_MXFP8_SAFE_SCALES
        or os.environ.get("FLAN_ML5_MXFP8_SAFE_SCALES", "1") != "1"
        or scale_linear is None
        or not scale_linear.is_cuda
    ):
        return False
    if (
        hasattr(torch, "cuda")
        and hasattr(torch.cuda, "is_current_stream_capturing")
        and torch.cuda.is_current_stream_capturing()
    ):
        return False
    try:
        tc_ext = _get_mxfp8_smallm_ext()
    except Exception:
        return False
    if not _mxfp8_smallm_supports_safe_scales(tc_ext):
        return False
    if weight_u8 is not None:
        if not weight_u8.is_cuda:
            return False
        if hasattr(tc_ext, "check_mxfp8_weights_and_scales_safe"):
            return bool(
                tc_ext.check_mxfp8_weights_and_scales_safe(weight_u8, scale_linear)
            )
    if hasattr(tc_ext, "check_mxfp8_scales_safe"):
        return bool(tc_ext.check_mxfp8_scales_safe(scale_linear))
    return False""",
        marker="def _certify_mxfp8_scales_safe(",
        desc="flan_ml5_1m: add _USE_MXFP8_SAFE_SCALES and _certify_mxfp8_scales_safe helper (scales + E4M3 NaN weights)",
    )

    apply_hunk(
        flan_py,
        old="""@torch.library.custom_op("vllm::flan_mxfp8_linear", mutates_args=())
def flan_mxfp8_linear_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_swizzled: torch.Tensor,
    weight_scale_linear: torch.Tensor,
    bias: torch.Tensor | None,
    n_out: int,
) -> torch.Tensor:
    padded_n, k = weight.shape
    x_2d = x.reshape(-1, k)
    m = x_2d.shape[0]
    if (
        _USE_FAST_MXFP8_GEMV
        and x.dtype == torch.bfloat16
        and 0 < m <= _FAST_MXFP8_MAX_M
        and (m <= 32 or (padded_n * k) <= _FAST_MXFP8_LARGE_M_MAX_ELEMS)
        and (k & 31) == 0
    ):
        b_arg = bias if (bias is not None and padded_n == n_out) else None
        if _USE_MXFP8_TC and m >= 2 and (padded_n & 15) == 0:
            tc_ext = _get_mxfp8_smallm_ext()
            out = torch.empty((m, padded_n), dtype=torch.bfloat16, device=x.device)
            if _MXFP8_TC_MODE == "w8a8":
                tc_ext.mxfp8_w8a8_tc_sm120(
                    x_2d.contiguous(), weight.view(torch.uint8), weight_scale_linear, out, b_arg
                )
            else:
                tc_ext.mxfp8_w8a16_tc_sm120(
                    x_2d.contiguous(), weight.view(torch.uint8), weight_scale_linear, out, b_arg
                )
        elif m <= 16:
            ext = _get_fitq_ext()
            out = ext.mxfp8_gemv_sm120(
                x_2d.contiguous(),
                weight.view(torch.uint8),
                weight_scale_linear,
                b_arg,
            )
        else:
            out = None
        if out is not None:
            if padded_n != n_out:
                out = out[:, :n_out].contiguous()
                if bias is not None:
                    out = out + bias
            return out.view(*x.shape[:-1], n_out)
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
    from vllm.utils import flashinfer as vllm_flashinfer
    input_mxfp8, input_scale = mxfp8_e4m3_quantize(x_2d, is_sf_swizzled_layout=True)
    out = vllm_flashinfer.mm_mxfp8(
        input_mxfp8,
        weight.t(),
        input_scale,
        weight_scale_swizzled,
        out_dtype=x.dtype,
        backend="cutlass",
    )
    if padded_n != n_out:
        out = out[:, :n_out].contiguous()
    if bias is not None:
        out = out + bias
    return out.view(*x.shape[:-1], n_out)


@flan_mxfp8_linear_op.register_fake
def _flan_mxfp8_linear_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_swizzled: torch.Tensor,
    weight_scale_linear: torch.Tensor,
    bias: torch.Tensor | None,
    n_out: int,
) -> torch.Tensor:
    return torch.empty((*x.shape[:-1], n_out), dtype=x.dtype, device=x.device)""",
        new="""def _apply_mxfp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_swizzled: torch.Tensor,
    weight_scale_linear: torch.Tensor,
    bias: torch.Tensor | None,
    n_out: int,
    safe_scales: bool = False,
) -> torch.Tensor:
    padded_n, k = weight.shape
    x_2d = x.reshape(-1, k)
    m = x_2d.shape[0]
    if (
        _USE_FAST_MXFP8_GEMV
        and x.dtype == torch.bfloat16
        and 0 < m <= _FAST_MXFP8_MAX_M
        and (m <= 32 or (padded_n * k) <= _FAST_MXFP8_LARGE_M_MAX_ELEMS)
        and (k & 31) == 0
    ):
        b_arg = bias if (bias is not None and padded_n == n_out) else None
        use_tc_m = m >= 2 if _MXFP8_TC_MODE == "w8a8" else m >= 1
        if _USE_MXFP8_TC and use_tc_m and (padded_n & 15) == 0:
            tc_ext = _get_mxfp8_smallm_ext()
            out = torch.empty((m, padded_n), dtype=torch.bfloat16, device=x.device)
            if _MXFP8_TC_MODE == "w8a8":
                tc_ext.mxfp8_w8a8_tc_sm120(
                    x_2d.contiguous(),
                    weight.view(torch.uint8),
                    weight_scale_linear,
                    out,
                    b_arg,
                )
            elif _mxfp8_smallm_supports_safe_scales(tc_ext):
                tc_ext.mxfp8_w8a16_tc_sm120(
                    x_2d.contiguous(),
                    weight.view(torch.uint8),
                    weight_scale_linear,
                    out,
                    b_arg,
                    bool(
                        safe_scales
                        and _USE_MXFP8_SAFE_SCALES
                        and os.environ.get("FLAN_ML5_MXFP8_SAFE_SCALES", "1") == "1"
                    ),
                )
            else:
                tc_ext.mxfp8_w8a16_tc_sm120(
                    x_2d.contiguous(),
                    weight.view(torch.uint8),
                    weight_scale_linear,
                    out,
                    b_arg,
                )
        elif m <= 16:
            ext = _get_fitq_ext()
            out = ext.mxfp8_gemv_sm120(
                x_2d.contiguous(),
                weight.view(torch.uint8),
                weight_scale_linear,
                b_arg,
            )
        else:
            out = None
        if out is not None:
            if padded_n != n_out:
                out = out[:, :n_out].contiguous()
                if bias is not None:
                    out = out + bias
            return out.view(*x.shape[:-1], n_out)
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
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
    )
    if padded_n != n_out:
        out = out[:, :n_out].contiguous()
    if bias is not None:
        out = out + bias
    return out.view(*x.shape[:-1], n_out)


@torch.library.custom_op("vllm::flan_mxfp8_linear", mutates_args=())
def flan_mxfp8_linear_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_swizzled: torch.Tensor,
    weight_scale_linear: torch.Tensor,
    bias: torch.Tensor | None,
    n_out: int,
    safe_scales: bool = False,
) -> torch.Tensor:
    return _apply_mxfp8_linear(
        x,
        weight,
        weight_scale_swizzled,
        weight_scale_linear,
        bias,
        n_out,
        safe_scales=safe_scales,
    )


@flan_mxfp8_linear_op.register_fake
def _flan_mxfp8_linear_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_swizzled: torch.Tensor,
    weight_scale_linear: torch.Tensor,
    bias: torch.Tensor | None,
    n_out: int,
    safe_scales: bool = False,
) -> torch.Tensor:
    del weight_scale_swizzled, weight_scale_linear, bias, safe_scales
    return torch.empty((*x.shape[:-1], n_out), dtype=x.dtype, device=x.device)""",
        marker="def _apply_mxfp8_linear(",
        desc="flan_ml5_1m: Wave B6 _apply_mxfp8_linear (M>=1 w8a16 GEMV + safe_scales kwarg + backward compat)",
    )

    apply_hunk(
        flan_py,
        old="""        if self.kernel is None:
            self.kernel = init_mxfp8_linear_kernel(
                weight_shape=(w_q.shape[0], w_q.shape[1]),
                activation_quant_key=kMxfp8Dynamic,
            )
        self.kernel.process_weights_after_loading(layer)
        from vllm.model_executor.layers.fusion.quant_activation import (
            expose_input_quant_key,
        )
        expose_input_quant_key(layer, self.kernel)""",
        new="""        _is_reload = self.kernel is not None or hasattr(layer, "_flan_ws_linear")
        _prev_safe = bool(getattr(layer, "_flan_scales_safe", False))
        if self.kernel is None:
            self.kernel = init_mxfp8_linear_kernel(
                weight_shape=(w_q.shape[0], w_q.shape[1]),
                activation_quant_key=kMxfp8Dynamic,
            )
        layer._flan_scales_certified_by_kernel = False
        self.kernel.process_weights_after_loading(layer)
        if not getattr(layer, "_flan_scales_certified_by_kernel", False):
            _ws_lin = getattr(
                layer,
                "_flan_ws_linear",
                getattr(layer, "weight_scale_linear", None),
            )
            _w_cur = getattr(layer, "weight", None)
            _w_u8 = (
                _w_cur.data.view(torch.uint8)
                if _w_cur is not None and hasattr(_w_cur, "data")
                else (_w_cur.view(torch.uint8) if _w_cur is not None else None)
            )
            _new_safe = _certify_mxfp8_scales_safe(_ws_lin, _w_u8)
            if _is_reload and _prev_safe and not _new_safe:
                layer._flan_scales_safe = False
                raise RuntimeError(
                    "In-place reload downgraded certified MXFP8 weights/scales from safe to unsafe; "
                    "captured CUDA graphs cannot safely replay"
                )
            layer._flan_scales_safe = _new_safe
        else:
            layer._flan_scales_certified_by_kernel = False
            if _is_reload and _prev_safe and not bool(getattr(layer, "_flan_scales_safe", False)):
                raise RuntimeError(
                    "In-place reload downgraded certified MXFP8 weights/scales from safe to unsafe; "
                    "captured CUDA graphs cannot safely replay"
                )
        from vllm.model_executor.layers.fusion.quant_activation import (
            expose_input_quant_key,
        )
        expose_input_quant_key(layer, self.kernel)""",
        marker="layer._flan_scales_certified_by_kernel = False",
        desc="flan_ml5_1m: certify weights/scales + fail-closed L2 wake downgrade in FlanOnlineMxfp8LinearMethod",
    )

    apply_hunk(
        flan_py,
        old="""@triton.jit
def _e2m1_dequant(nibble: tl.tensor) -> tl.tensor:
    n = nibble.to(tl.int32)
    m = n & 7
    mag = tl.where(m <= 1, m * 0x3F000000, (m + 252) << 22)
    bits = mag | ((n & 8) << 28)
    return bits.to(tl.float32, bitcast=True)""",
        new="""@triton.jit
def _e2m1_dequant(nibble: tl.tensor) -> tl.tensor:
    n = nibble.to(tl.int32)
    m = n & 7
    mag = tl.where(m <= 1, m * 0x3F000000, (m + 252) << 22)
    bits = mag | ((n & 8) << 28)
    return bits.to(tl.float32, bitcast=True)


def _is_sm120_or_newer() -> bool:
    try:
        from vllm.platforms import current_platform

        if not current_platform.is_cuda():
            return False
        cap = current_platform.get_device_capability()
        if cap is not None:
            major = cap.major if hasattr(cap, "major") else cap[0]
            return int(major) >= 12
    except Exception:
        pass
    try:
        if torch.cuda.is_initialized():
            major, _ = torch.cuda.get_device_capability()
            return int(major) >= 12
    except Exception:
        pass
    return False


def use_nvfp4_ptx_dequant() -> bool:
    if os.environ.get("FLAN_ML5_NVFP4_PTX_DEQUANT", "1") != "1":
        return False
    return _is_sm120_or_newer()


_USE_NVFP4_PTX_DEQUANT = use_nvfp4_ptx_dequant()


@triton.jit
def _e2m1x2_dequant_sw(packed_u8: tl.tensor) -> tuple[tl.tensor, tl.tensor]:
    return _e2m1_dequant(packed_u8 & 0xF), _e2m1_dequant(packed_u8 >> 4)


@triton.jit
def _e2m1x2_dequant_ptx(packed_u8: tl.tensor) -> tuple[tl.tensor, tl.tensor]:
    p16 = packed_u8.to(tl.uint16)
    h2 = tl.inline_asm_elementwise(
        asm="{ .reg .b8 b0, b1; mov.b16 {b0, b1}, $1; cvt.rn.f16x2.e2m1x2 $0, b0; }",
        constraints="=r,h",
        args=[p16],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    lo = (h2 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    hi = (h2 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    return lo, hi


_e2m1x2_dequant_pair = (
    _e2m1x2_dequant_ptx if _USE_NVFP4_PTX_DEQUANT else _e2m1x2_dequant_sw
)""",
        marker="def _e2m1x2_dequant_ptx(",
        desc="flan_ml5_1m: Astra #5 SM120 PTX cvt.rn.f16x2.e2m1x2 helper and toggle",
    )

    apply_hunk(
        flan_py,
        old="""            v_lo = _e2m1_dequant(packed & 0xF) * s_lo
            v_hi = _e2m1_dequant(packed >> 4) * s_hi""",
        new="""            q_lo, q_hi = _e2m1x2_dequant_pair(packed)
            v_lo = q_lo * s_lo
            v_hi = q_hi * s_hi""",
        marker="q_lo, q_hi = _e2m1x2_dequant_pair(packed)",
        desc="flan_ml5_1m: use _e2m1x2_dequant_pair in _gather_mqa_nvfp4_rows_kernel",
    )

    apply_hunk(
        flan_py,
        old="""        k0_lo = (_e2m1_dequant(pk0 & 0xF) * sk0_lo).to(q_dtype)
        k0_hi = (_e2m1_dequant(pk0 >> 4) * sk0_hi).to(q_dtype)

        # K1 (128..255)
        pk1 = tl.load(
            kv_u8_ptr + row_offs[None, :] + (64 + offs64)[:, None],
            mask=mask_kv[None, :],
            other=0,
        )
        sk1_lo = tl.load(
            scales_base_fp8 + row_offs[None, :] + 256 + 8 + blk_idx[:, None],
            mask=mask_kv[None, :],
            other=0.0,
        ).to(tl.float32)
        sk1_hi = tl.load(
            scales_base_fp8 + row_offs[None, :] + 256 + 12 + blk_idx[:, None],
            mask=mask_kv[None, :],
            other=0.0,
        ).to(tl.float32)
        k1_lo = (_e2m1_dequant(pk1 & 0xF) * sk1_lo).to(q_dtype)
        k1_hi = (_e2m1_dequant(pk1 >> 4) * sk1_hi).to(q_dtype)

        qk = (
            tl.dot(q0_lo, k0_lo)
            + tl.dot(q0_hi, k0_hi)
            + tl.dot(q1_lo, k1_lo)
            + tl.dot(q1_hi, k1_hi)
        ) * sm_scale_log2
        p, re_scale, e_max, e_sum = _nvfp4_online_softmax_update(
            qk, mask_h, mask_kv, e_max, e_sum
        )
        p_q = p.to(q_dtype)

        # V0 (0..127)
        pv0 = tl.load(
            kv_u8_ptr + row_offs[:, None] + (128 + offs64)[None, :],
            mask=mask_kv[:, None],
            other=0,
        )
        sv0_lo = tl.load(
            scales_base_fp8 + row_offs[:, None] + 272 + blk_idx[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        ).to(tl.float32)
        sv0_hi = tl.load(
            scales_base_fp8 + row_offs[:, None] + 272 + 4 + blk_idx[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        ).to(tl.float32)
        v0_lo = (_e2m1_dequant(pv0 & 0xF) * sv0_lo).to(q_dtype)
        v0_hi = (_e2m1_dequant(pv0 >> 4) * sv0_hi).to(q_dtype)

        # V1 (128..255)
        pv1 = tl.load(
            kv_u8_ptr + row_offs[:, None] + (192 + offs64)[None, :],
            mask=mask_kv[:, None],
            other=0,
        )
        sv1_lo = tl.load(
            scales_base_fp8 + row_offs[:, None] + 272 + 8 + blk_idx[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        ).to(tl.float32)
        sv1_hi = tl.load(
            scales_base_fp8 + row_offs[:, None] + 272 + 12 + blk_idx[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        ).to(tl.float32)
        v1_lo = (_e2m1_dequant(pv1 & 0xF) * sv1_lo).to(q_dtype)
        v1_hi = (_e2m1_dequant(pv1 >> 4) * sv1_hi).to(q_dtype)""",
        new="""        dq_k0_lo, dq_k0_hi = _e2m1x2_dequant_pair(pk0)
        k0_lo = (dq_k0_lo * sk0_lo).to(q_dtype)
        k0_hi = (dq_k0_hi * sk0_hi).to(q_dtype)

        # K1 (128..255)
        pk1 = tl.load(
            kv_u8_ptr + row_offs[None, :] + (64 + offs64)[:, None],
            mask=mask_kv[None, :],
            other=0,
        )
        sk1_lo = tl.load(
            scales_base_fp8 + row_offs[None, :] + 256 + 8 + blk_idx[:, None],
            mask=mask_kv[None, :],
            other=0.0,
        ).to(tl.float32)
        sk1_hi = tl.load(
            scales_base_fp8 + row_offs[None, :] + 256 + 12 + blk_idx[:, None],
            mask=mask_kv[None, :],
            other=0.0,
        ).to(tl.float32)
        dq_k1_lo, dq_k1_hi = _e2m1x2_dequant_pair(pk1)
        k1_lo = (dq_k1_lo * sk1_lo).to(q_dtype)
        k1_hi = (dq_k1_hi * sk1_hi).to(q_dtype)

        qk = (
            tl.dot(q0_lo, k0_lo)
            + tl.dot(q0_hi, k0_hi)
            + tl.dot(q1_lo, k1_lo)
            + tl.dot(q1_hi, k1_hi)
        ) * sm_scale_log2
        p, re_scale, e_max, e_sum = _nvfp4_online_softmax_update(
            qk, mask_h, mask_kv, e_max, e_sum
        )
        p_q = p.to(q_dtype)

        # V0 (0..127)
        pv0 = tl.load(
            kv_u8_ptr + row_offs[:, None] + (128 + offs64)[None, :],
            mask=mask_kv[:, None],
            other=0,
        )
        sv0_lo = tl.load(
            scales_base_fp8 + row_offs[:, None] + 272 + blk_idx[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        ).to(tl.float32)
        sv0_hi = tl.load(
            scales_base_fp8 + row_offs[:, None] + 272 + 4 + blk_idx[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        ).to(tl.float32)
        dq_v0_lo, dq_v0_hi = _e2m1x2_dequant_pair(pv0)
        v0_lo = (dq_v0_lo * sv0_lo).to(q_dtype)
        v0_hi = (dq_v0_hi * sv0_hi).to(q_dtype)

        # V1 (128..255)
        pv1 = tl.load(
            kv_u8_ptr + row_offs[:, None] + (192 + offs64)[None, :],
            mask=mask_kv[:, None],
            other=0,
        )
        sv1_lo = tl.load(
            scales_base_fp8 + row_offs[:, None] + 272 + 8 + blk_idx[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        ).to(tl.float32)
        sv1_hi = tl.load(
            scales_base_fp8 + row_offs[:, None] + 272 + 12 + blk_idx[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        ).to(tl.float32)
        dq_v1_lo, dq_v1_hi = _e2m1x2_dequant_pair(pv1)
        v1_lo = (dq_v1_lo * sv1_lo).to(q_dtype)
        v1_hi = (dq_v1_hi * sv1_hi).to(q_dtype)""",
        marker="dq_k0_lo, dq_k0_hi = _e2m1x2_dequant_pair(pk0)",
        desc="flan_ml5_1m: use _e2m1x2_dequant_pair in _compute_nvfp4_tile",
    )

    apply_hunk(
        flan_py,
        old="""    acc0 = tl.reshape(tl.permute(tl.join(acc0_lo, acc0_hi), (0, 2, 1)), (BLOCK_H, 128))
    acc1 = tl.reshape(tl.permute(tl.join(acc1_lo, acc1_hi), (0, 2, 1)), (BLOCK_H, 128))
    return acc0, acc1, e_max, e_sum


# ---------------------------------------------------------------------------
# 4. Deterministic Tekken / prefix / file draft vocab shortlist builder (Wave B2)""",
        new="""    acc0 = tl.reshape(tl.permute(tl.join(acc0_lo, acc0_hi), (0, 2, 1)), (BLOCK_H, 128))
    acc1 = tl.reshape(tl.permute(tl.join(acc1_lo, acc1_hi), (0, 2, 1)), (BLOCK_H, 128))
    return acc0, acc1, e_max, e_sum


def use_nvfp4_prefill_compact() -> bool:
    return os.environ.get("FLAN_ML5_NVFP4_PREFILL_COMPACT", "1") == "1"


def nvfp4_prefill_compact_min_tokens() -> int:
    return max(
        1, int(os.environ.get("FLAN_ML5_NVFP4_PREFILL_COMPACT_MIN_TOKENS", "128"))
    )


def nvfp4_prefill_compact_min_subchunk() -> int:
    return max(
        1, int(os.environ.get("FLAN_ML5_NVFP4_PREFILL_COMPACT_MIN_SUBCHUNK", "256"))
    )


@triton.jit
def _nvfp4_mark_collect_rows_kernel(
    idx_ptr,
    valid_counts_ptr,
    n_elems,
    topk,
    num_q,
    max_row,
    ws_rows,
    bitmap_ptr,
    u_cnt_ptr,
    uniq_out_ptr,
    pos_map_ptr,
    HAS_VALID_COUNTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n_elems
    v = tl.load(idx_ptr + offs, mask=mask, other=-1).to(tl.int64)
    if HAS_VALID_COUNTS:
        q_idx = offs // topk
        k_idx = offs - q_idx * topk
        vc = tl.load(
            valid_counts_ptr + q_idx,
            mask=mask & (q_idx < num_q),
            other=0,
        ).to(tl.int64)
        valid = mask & (k_idx < vc) & (v >= 0) & (v < max_row)
    else:
        valid = mask & (v >= 0) & (v < max_row)
    safe_v = tl.where(valid, v, 0)
    word = safe_v >> 5
    bit_u32 = tl.full([BLOCK], 1, dtype=tl.uint32) << (safe_v.to(tl.uint32) & 31)
    bit_i32 = bit_u32.to(tl.int32)
    prev = tl.atomic_or(bitmap_ptr + word, bit_i32, mask=valid)
    is_new = valid & ((prev & bit_i32) == 0)
    is_new_i32 = is_new.to(tl.int32)
    cta_new = tl.sum(is_new_i32, axis=0)
    if cta_new > 0:
        local_off = tl.cumsum(is_new_i32, axis=0) - 1
        base = tl.atomic_add(u_cnt_ptr, cta_new)
        pos = base + local_off
        store_ok = is_new & (pos < ws_rows)
        safe_pos = tl.where(store_ok, pos, 0)
        tl.store(uniq_out_ptr + safe_pos, v.to(tl.int32), mask=store_ok)
        tl.store(pos_map_ptr + safe_v, pos, mask=store_ok)


@triton.jit
def _nvfp4_remap_rows_kernel(
    idx_ptr,
    valid_counts_ptr,
    n_elems,
    topk,
    num_q,
    max_row,
    map_ptr,
    out_ptr,
    HAS_VALID_COUNTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n_elems
    v = tl.load(idx_ptr + offs, mask=mask, other=-1).to(tl.int64)
    if HAS_VALID_COUNTS:
        q_idx = offs // topk
        k_idx = offs - q_idx * topk
        vc = tl.load(
            valid_counts_ptr + q_idx,
            mask=mask & (q_idx < num_q),
            other=0,
        ).to(tl.int64)
        valid = mask & (k_idx < vc) & (v >= 0) & (v < max_row)
    else:
        valid = mask & (v >= 0) & (v < max_row)
    safe_v = tl.where(valid, v, 0)
    mapped = tl.load(map_ptr + safe_v, mask=valid, other=-1)
    tl.store(out_ptr + offs, tl.where(valid, mapped, -1), mask=mask)


@triton.jit
def _nvfp4_sanitize_rows_kernel(
    idx_ptr,
    valid_counts_ptr,
    n_elems,
    topk,
    num_q,
    max_row,
    out_ptr,
    HAS_VALID_COUNTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n_elems
    v = tl.load(idx_ptr + offs, mask=mask, other=-1).to(tl.int64)
    if HAS_VALID_COUNTS:
        q_idx = offs // topk
        k_idx = offs - q_idx * topk
        vc = tl.load(
            valid_counts_ptr + q_idx,
            mask=mask & (q_idx < num_q),
            other=0,
        ).to(tl.int64)
        valid = mask & (k_idx < vc) & (v >= 0) & (v < max_row)
    else:
        valid = mask & (v >= 0) & (v < max_row)
    tl.store(out_ptr + offs, tl.where(valid, v.to(tl.int32), -1), mask=mask)


def _launch_nvfp4_mark_collect_rows(
    flat_idx: torch.Tensor,
    valid_counts: torch.Tensor | None,
    topk: int,
    num_q: int,
    max_row: int,
    ws_rows: int,
    bitmap: torch.Tensor,
    u_cnt_t: torch.Tensor,
    uniq_buf: torch.Tensor,
    pos_map: torch.Tensor,
) -> int:
    n_elems = int(flat_idx.numel())
    if n_elems == 0 or topk <= 0 or num_q <= 0:
        return 0
    if flat_idx.is_cuda:
        has_vc = valid_counts is not None
        vc_ptr = valid_counts.contiguous() if has_vc else flat_idx
        _nvfp4_mark_collect_rows_kernel[(triton.cdiv(n_elems, 1024),)](
            flat_idx,
            vc_ptr,
            n_elems,
            topk,
            num_q,
            max_row,
            ws_rows,
            bitmap,
            u_cnt_t,
            uniq_buf,
            pos_map,
            HAS_VALID_COUNTS=has_vc,
            BLOCK=1024,
            num_warps=4,
        )
        return int(u_cnt_t.item())
    idx_2d = flat_idx.reshape(num_q, topk)
    valid = (idx_2d >= 0) & (idx_2d < max_row)
    if valid_counts is not None:
        k_cols = torch.arange(topk, device=flat_idx.device).unsqueeze(0)
        valid = valid & (k_cols < valid_counts.unsqueeze(1))
    if not valid.any():
        return 0
    uniq_vals = torch.unique(idx_2d[valid].to(torch.int64))
    u_cnt = int(uniq_vals.numel())
    if 0 < u_cnt <= ws_rows:
        uniq_buf[:u_cnt].copy_(uniq_vals.to(torch.int32))
        pos_map[uniq_vals] = torch.arange(u_cnt, dtype=torch.int32, device=flat_idx.device)
    return u_cnt


def _launch_nvfp4_remap_rows(
    flat_idx: torch.Tensor,
    valid_counts: torch.Tensor | None,
    topk: int,
    num_q: int,
    max_row: int,
    pos_map: torch.Tensor,
    out_flat: torch.Tensor,
) -> None:
    n_elems = int(flat_idx.numel())
    if n_elems == 0 or topk <= 0 or num_q <= 0:
        return
    if flat_idx.is_cuda:
        has_vc = valid_counts is not None
        vc_ptr = valid_counts.contiguous() if has_vc else flat_idx
        _nvfp4_remap_rows_kernel[(triton.cdiv(n_elems, 1024),)](
            flat_idx,
            vc_ptr,
            n_elems,
            topk,
            num_q,
            max_row,
            pos_map,
            out_flat,
            HAS_VALID_COUNTS=has_vc,
            BLOCK=1024,
            num_warps=4,
        )
    else:
        idx_2d = flat_idx.reshape(num_q, topk)
        valid = (idx_2d >= 0) & (idx_2d < max_row)
        if valid_counts is not None:
            k_cols = torch.arange(topk, device=flat_idx.device).unsqueeze(0)
            valid = valid & (k_cols < valid_counts.unsqueeze(1))
        out_2d = out_flat.view(num_q, topk)
        out_2d.fill_(-1)
        if valid.any():
            out_2d[valid] = pos_map[idx_2d[valid].to(torch.int64)]


def _launch_nvfp4_sanitize_rows(
    flat_idx: torch.Tensor,
    valid_counts: torch.Tensor | None,
    topk: int,
    num_q: int,
    max_row: int,
    out_flat: torch.Tensor,
) -> None:
    n_elems = int(flat_idx.numel())
    if n_elems == 0 or topk <= 0 or num_q <= 0:
        return
    if flat_idx.is_cuda:
        has_vc = valid_counts is not None
        vc_ptr = valid_counts.contiguous() if has_vc else flat_idx
        _nvfp4_sanitize_rows_kernel[(triton.cdiv(n_elems, 1024),)](
            flat_idx,
            vc_ptr,
            n_elems,
            topk,
            num_q,
            max_row,
            out_flat,
            HAS_VALID_COUNTS=has_vc,
            BLOCK=1024,
            num_warps=4,
        )
    else:
        idx_2d = flat_idx.reshape(num_q, topk)
        valid = (idx_2d >= 0) & (idx_2d < max_row)
        if valid_counts is not None:
            k_cols = torch.arange(topk, device=flat_idx.device).unsqueeze(0)
            valid = valid & (k_cols < valid_counts.unsqueeze(1))
        out_2d = out_flat.view(num_q, topk)
        out_2d.fill_(-1)
        if valid.any():
            out_2d[valid] = idx_2d[valid].to(torch.int32)


def forward_nvfp4_compacted_prefill(
    query: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    valid_counts: torch.Tensor | None,
    output: torch.Tensor,
    workspace: torch.Tensor,
    scale: float,
    dequantize_rows,
    prefill_kernel,
    fallback_kernel,
    min_subchunk: int = 256,
) -> torch.Tensor:
    \"\"\"Pro H5: compact unique NVFP4 KV rows accessed by a prefill chunk into
    the BF16 prefill workspace and run the BF16 sparse-MQA kernel, bisecting
    iteratively when unique rows exceed workspace capacity.

    Uses only ephemeral caching-allocator scratch (bit-packed atomic int32 bitmap, zero
    persistent VRAM during decode or Level 2 sleep/wake), enforces `valid_counts`
    and `[0, max_kv_rows)` masking consistently across compacted, zero-row, and
    oversized-leaf fallback branches, and falls back immediately under CUDA
    graph capture or degenerate dimensions.
    \"\"\"
    num_q = int(query.shape[0])
    if num_q == 0:
        return output
    if (
        len(indices.shape) != 3
        or int(indices.shape[0]) != num_q
        or int(indices.shape[1]) != 1
    ):
        raise ValueError(
            f"forward_nvfp4_compacted_prefill expected indices shape "
            f"({num_q}, 1, K), got {tuple(indices.shape)}"
        )
    if valid_counts is not None and (
        len(valid_counts.shape) != 1 or int(valid_counts.shape[0]) != num_q
    ):
        raise ValueError(
            f"forward_nvfp4_compacted_prefill expected valid_counts shape "
            f"({num_q},), got {tuple(valid_counts.shape)}"
        )
    topk = int(indices.shape[2])
    max_kv_rows = int(kv.shape[0])
    ws_rows = int(workspace.shape[0])
    is_capturing = (
        query.is_cuda
        and torch.cuda.is_available()
        and torch.cuda.is_current_stream_capturing()
    )
    if is_capturing or max_kv_rows <= 0 or ws_rows <= 0 or topk <= 0:
        fallback_kernel(query, kv, indices, scale, None, valid_counts, output)
        return output

    min_sub = max(1, int(min_subchunk))
    dev = query.device
    # Bit-packed 32-rows/word atomic bitmap (~214 KiB for 1.76M KV pool vs 7.0 MiB int32):
    # fits entirely in L2 cache and eliminates full-pool torch.nonzero scans!
    n_words = (max_kv_rows + 31) // 32
    bitmap = torch.zeros(n_words, dtype=torch.int32, device=dev)
    u_cnt_t = torch.zeros(1, dtype=torch.int32, device=dev)
    uniq_buf = torch.empty(ws_rows, dtype=torch.int32, device=dev)
    pos_map = torch.empty(max_kv_rows, dtype=torch.int32, device=dev)
    remapped_buf = torch.empty(indices.shape, dtype=torch.int32, device=dev)

    stack: list[tuple[int, int]] = [(0, num_q)]
    first_iter = True
    while stack:
        q0, q1 = stack.pop()
        sub_num_q = q1 - q0
        sub_idx = indices[q0:q1]
        vc_slice = None if valid_counts is None else valid_counts[q0:q1]
        flat = sub_idx.reshape(-1)
        if not flat.is_contiguous():
            flat = flat.contiguous()
        if not first_iter:
            bitmap.zero_()
            u_cnt_t.zero_()
        first_iter = False

        u_cnt = _launch_nvfp4_mark_collect_rows(
            flat,
            vc_slice,
            topk,
            sub_num_q,
            max_kv_rows,
            ws_rows,
            bitmap,
            u_cnt_t,
            uniq_buf,
            pos_map,
        )

        if u_cnt == 0:
            output[q0:q1].zero_()
        elif u_cnt <= ws_rows:
            sub_remapped = remapped_buf[q0:q1]
            _launch_nvfp4_remap_rows(
                flat,
                vc_slice,
                topk,
                sub_num_q,
                max_kv_rows,
                pos_map,
                sub_remapped.view(-1),
            )
            chunk_kv = dequantize_rows(
                kv, uniq_buf[:u_cnt], workspace[:u_cnt]
            )
            prefill_kernel(
                query[q0:q1],
                chunk_kv,
                sub_remapped,
                scale,
                None,
                vc_slice,
                output[q0:q1],
            )
        elif sub_num_q >= 2 * min_sub:
            mid = q0 + (sub_num_q // 2)
            stack.append((mid, q1))
            stack.append((q0, mid))
        else:
            sub_remapped = remapped_buf[q0:q1]
            _launch_nvfp4_sanitize_rows(
                flat,
                vc_slice,
                topk,
                sub_num_q,
                max_kv_rows,
                sub_remapped.view(-1),
            )
            fallback_kernel(
                query[q0:q1],
                kv,
                sub_remapped,
                scale,
                None,
                vc_slice,
                output[q0:q1],
            )
    return output


# ---------------------------------------------------------------------------
# 4. Deterministic Tekken / prefix / file draft vocab shortlist builder (Wave B2)""",
        marker="def forward_nvfp4_compacted_prefill(",
        desc="flan_ml5_1m: Pro H5 compacted unique-row BF16 prefill gather kernels & driver (valid_counts + atomic bitmap)",
    )

    apply_hunk(
        flan_py,
        old="""        handles: list[object] = [None, None]
        dist.all_gather_object(handles, bytes(handle_bytes), group=agree_group)
        peer_handle_bytes = handles[peer_rank]

        peer_handle_ok = False
        try:
            ws.open_peer_handle(peer_handle_bytes)
            peer_handle_ok = bool(ws.is_connected)
        except Exception:
            peer_handle_ok = False""",
        new="""        peer_payloads: list[object] = [None, None]
        dist.all_gather_object(
            peer_payloads,
            (bytes(handle_bytes), int(slot_bytes)),
            group=agree_group,
        )
        peer_entry = peer_payloads[peer_rank]

        peer_handle_ok = False
        if (
            isinstance(peer_entry, tuple)
            and len(peer_entry) == 2
            and isinstance(peer_entry[0], (bytes, bytearray))
        ):
            peer_handle_bytes = bytes(peer_entry[0])
            peer_slot_bytes = int(peer_entry[1])
            if peer_slot_bytes == int(slot_bytes):
                try:
                    try:
                        ws.open_peer_handle(peer_handle_bytes, peer_slot_bytes)
                    except TypeError:
                        ws.open_peer_handle(peer_handle_bytes)
                    peer_handle_ok = bool(ws.is_connected)
                except Exception:
                    peer_handle_ok = False""",
        marker="ws.open_peer_handle(peer_handle_bytes, peer_slot_bytes)",
        desc="flan_ml5_1m: exchange and validate peer slot_bytes in init_flan_pcie_tp2_bulk (P0-5)",
    )

    apply_hunk(
        flan_py,
        old="""    # C2: Never fall back rank-locally to PyNCCL on pointer misalignment;
    # make a fresh contiguous aligned copy so both ranks stay on IPC.
    inp_use = inp.clone() if (inp.data_ptr() & 15) != 0 else inp
    out = torch.empty_like(inp_use)
    if (out.data_ptr() & 15) != 0:
        out = out.clone()
    enable_pdl = os.environ.get("FLAN_ML5_PCIE_BULK_PDL", "1") == "1"
    blocks = int(os.environ.get("FLAN_ML5_PCIE_BULK_AR_BLOCKS", "0"))
    return ws.all_reduce_bf16(inp_use, out, blocks=blocks, enable_pdl=enable_pdl)""",
        new="""    enable_pdl = os.environ.get("FLAN_ML5_PCIE_BULK_PDL", "1") == "1"

    # P0-1 + P1-6: Select INT8 vs BF16 wire protocol using ONLY rank-invariant
    # properties (never pointer alignment of inp or out), then normalize
    # alignment afterwards so both TP ranks always run the exact same collective.
    # Opt-in KL-gated per-row INT8 compressed prefill AllReduce (OFF by default).
    int8_prefill_enabled = (
        os.environ.get("FLAN_ML5_PCIE_BULK_AR_INT8_PREFILL", "0") == "1"
    )
    int8_min_elems = int(
        os.environ.get("FLAN_ML5_PCIE_BULK_AR_INT8_MIN_ELEMS", "786432")
    )
    use_int8 = (
        int8_prefill_enabled
        and inp.dtype == torch.bfloat16
        and inp.ndim >= 2
        and inp.shape[-1] > 0
        and (inp.shape[-1] % 16) == 0
        and inp.numel() >= int8_min_elems
        and not torch.cuda.is_current_stream_capturing()
        and hasattr(ws, "all_reduce_int8")
    )

    # C2 / P0-1: Normalize alignment AFTER choosing the collective protocol.
    inp_use = inp if inp.is_contiguous() else inp.contiguous()
    if (inp_use.data_ptr() & 15) != 0:
        inp_use = inp_use.clone()
    out = torch.empty_like(inp_use)
    if (out.data_ptr() & 15) != 0:
        out = out.clone()

    # P2: Always pass blocks=0 so C++ choose_ar_blocks resolves all env var
    # precedence (DECODE_BLOCKS > BLOCKS for <=128 KiB, PREFILL_BLOCKS > BLOCKS
    # for >128 KiB) uniformly.
    if use_int8:
        if (inp_use.data_ptr() & 15) != 0 or (out.data_ptr() & 15) != 0:
            raise RuntimeError(
                "flan_pcie_tp2_bulk_all_reduce_bf16: failed to obtain 16B-aligned "
                "buffers for rank-invariant INT8 AllReduce"
            )
        # P1-6: Always force symmetric=True in serving dispatch so TP ranks
        # never produce divergent hidden states.
        return ws.all_reduce_int8(
            inp_use,
            out,
            blocks=0,
            threads=256,
            enable_pdl=enable_pdl,
            symmetric=True,
        )

    return ws.all_reduce_bf16(inp_use, out, blocks=0, enable_pdl=enable_pdl)""",
        marker="FLAN_ML5_PCIE_BULK_AR_INT8_PREFILL",
        desc="flan_ml5_1m: Wave B6.1 PCIe bulk AR (rank-invariant INT8, forced symmetric=True, blocks=0)",
    )

    # =========================================================================
    # Patch 1b: model_executor/kernels/linear/mxfp8/flashinfer.py
    #   - Certify layer._flan_scales_safe on BOTH cold load and L2 wake reload
    #   - Pass safe_scales into torch.ops.vllm.flan_mxfp8_linear
    # =========================================================================
    fi_mxfp8_py = _resolve_vllm_file(
        vllm_root, "model_executor/kernels/linear/mxfp8/flashinfer.py"
    )
    touched.append(fi_mxfp8_py)

    if "if not _skip_flan_ws_linear:" in fi_mxfp8_py.read_text():
        apply_hunk(
            fi_mxfp8_py,
            old="""            else:
                layer._flan_ws_linear = _ws_linear.clone()
            import vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m  # noqa: F401
        replace_parameter(layer, "weight", weight.contiguous())""",
            new="""            else:
                layer._flan_ws_linear = _ws_linear.clone()
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                _certify_mxfp8_scales_safe,
            )
            _prev_safe = bool(getattr(layer, "_flan_scales_safe", False))
            _new_safe = _certify_mxfp8_scales_safe(
                layer._flan_ws_linear, weight.contiguous().view(torch.uint8)
            )
            if _existing_ws is not None and _prev_safe and not _new_safe:
                layer._flan_scales_safe = False
                raise RuntimeError(
                    "In-place reload downgraded certified MXFP8 weights/scales from safe to unsafe; "
                    "captured CUDA graphs cannot safely replay"
                )
            layer._flan_scales_safe = _new_safe
            layer._flan_scales_certified_by_kernel = True
        else:
            layer._flan_scales_safe = False
            layer._flan_scales_certified_by_kernel = True
        replace_parameter(layer, "weight", weight.contiguous())""",
            marker="_new_safe = _certify_mxfp8_scales_safe(",
            desc="flashinfer: certify weights/scales + fail-closed L2 wake downgrade (skip-vision)",
        )
    else:
        apply_hunk(
            fi_mxfp8_py,
            old="""        else:
            layer._flan_ws_linear = _ws_linear.clone()
        import vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m  # noqa: F401
        replace_parameter(layer, "weight", weight.contiguous())""",
            new="""        else:
            layer._flan_ws_linear = _ws_linear.clone()
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            _certify_mxfp8_scales_safe,
        )
        _prev_safe = bool(getattr(layer, "_flan_scales_safe", False))
        _new_safe = _certify_mxfp8_scales_safe(
            layer._flan_ws_linear, weight.contiguous().view(torch.uint8)
        )
        if _existing_ws is not None and _prev_safe and not _new_safe:
            layer._flan_scales_safe = False
            raise RuntimeError(
                "In-place reload downgraded certified MXFP8 weights/scales from safe to unsafe; "
                "captured CUDA graphs cannot safely replay"
            )
        layer._flan_scales_safe = _new_safe
        layer._flan_scales_certified_by_kernel = True
        replace_parameter(layer, "weight", weight.contiguous())""",
            marker="_new_safe = _certify_mxfp8_scales_safe(",
            desc="flashinfer: certify weights/scales + fail-closed L2 wake downgrade",
        )

    apply_hunk(
        fi_mxfp8_py,
        old="""        if qa is None and isinstance(x, torch.Tensor) and hasattr(layer, "_flan_ws_linear"):
            return torch.ops.vllm.flan_mxfp8_linear(
                x, weight, weight_scale, layer._flan_ws_linear, bias, N
            )""",
        new="""        if qa is None and isinstance(x, torch.Tensor) and hasattr(layer, "_flan_ws_linear"):
            return torch.ops.vllm.flan_mxfp8_linear(
                x,
                weight,
                weight_scale,
                layer._flan_ws_linear,
                bias,
                N,
                bool(getattr(layer, "_flan_scales_safe", False)),
            )""",
        marker='''                layer._flan_ws_linear,
                bias,
                N,
                bool(getattr(layer, "_flan_scales_safe", False)),''',
        desc="flashinfer: pass certified safe_scales into torch.ops.vllm.flan_mxfp8_linear",
    )

    # =========================================================================
    # Patch 1c & 3c: mtp.py
    #   - Certify _flan_shortlist_scales_safe on post_share_weights & L2 wake
    #   - Route m >= 1 W8A16 shortlist GEMM/GEMV with safe_scales
    #   - Astra #4 cache-only prefill on DecoderLayer / MTPModel / MTP
    # =========================================================================
    mtp_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/mtp.py"
    )
    touched.append(mtp_py)

    apply_hunk(
        mtp_py,
        old="""        else:
            ffn_out = self.mlp(normed_ffn)
        return ffn_out, residual


@support_torch_compile(""",
        new="""        else:
            ffn_out = self.mlp(normed_ffn)
        return ffn_out, residual

    def can_run_cache_only_prefill(self) -> bool:
        return self.self_attn.can_run_cache_only_prefill()

    def can_run_cache_only_prefill_for_step(
        self,
        attn_metadata,
        slot_mappings,
    ) -> bool:
        return self.self_attn.can_run_cache_only_prefill_for_step(
            attn_metadata, slot_mappings
        )

    def forward_cache_only(self, hidden_states: torch.Tensor) -> None:
        normed_attn = self.input_layernorm(hidden_states)
        self.self_attn.forward_cache_only(normed_attn)


@support_torch_compile(""",
        marker="    def forward_cache_only(self, hidden_states: torch.Tensor) -> None:",
        desc="mtp: add cache-only prefill helpers to MistralLarge5MTPDecoderLayer",
    )

    apply_hunk(
        mtp_py,
        old="""        if residual is not None:
            x, _ = self.norm(x, residual)
        else:
            x = self.norm(x)
        return x


class MistralLarge5MTP(""",
        new="""        if residual is not None:
            x, _ = self.norm(x, residual)
        else:
            x = self.norm(x)
        return x

    def can_run_cache_only_prefill(self) -> bool:
        if self.config.num_hidden_layers != 1:
            return False
        layer_key = str(self.layer_offset)
        if layer_key not in self.layers:
            return False
        return self.layers[layer_key].can_run_cache_only_prefill()

    def can_run_cache_only_prefill_for_step(
        self,
        attn_metadata,
        slot_mappings,
    ) -> bool:
        if self.config.num_hidden_layers != 1:
            return False
        layer_key = str(self.layer_offset)
        if layer_key not in self.layers:
            return False
        return self.layers[layer_key].can_run_cache_only_prefill_for_step(
            attn_metadata, slot_mappings
        )

    def forward_cache_only(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> None:
        del positions
        if self.config.num_hidden_layers != 1:
            raise RuntimeError(
                "MistralLarge5MTPModel.forward_cache_only requires num_hidden_layers == 1"
            )
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        if self.norm_e is not None:
            if self.norm_h is None:
                raise RuntimeError(
                    "MistralLarge5MTPModel.forward_cache_only missing norm_h"
                )
            inputs_embeds = self.norm_e(inputs_embeds)
            hidden_states = self.norm_h(hidden_states)
        x = self.eagle_linear(inputs_embeds, hidden_states)
        layer = self.layers[str(self.layer_offset)]
        layer.forward_cache_only(x)


class MistralLarge5MTP(""",
        marker="        layer = self.layers[str(self.layer_offset)]\n        layer.forward_cache_only(x)",
        desc="mtp: add cache-only prefill helpers to MistralLarge5MTPModel",
    )

    apply_hunk(
        mtp_py,
        old="""        self._flan_shortlist_ids_all_cpu: torch.Tensor | None = None
        self._flan_loaded_in_reload: bool = False
        self._flan_shortlist_refreshed: bool = False""",
        new="""        self._flan_shortlist_ids_all_cpu: torch.Tensor | None = None
        self._flan_loaded_in_reload: bool = False
        self._flan_shortlist_refreshed: bool = False
        self._flan_shortlist_scales_safe: bool = False""",
        marker="self._flan_shortlist_scales_safe: bool = False",
        desc="mtp: initialize _flan_shortlist_scales_safe flag",
    )

    apply_hunk(
        mtp_py,
        old="""    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, hidden_states, inputs_embeds)""",
        new="""    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, hidden_states, inputs_embeds)

    def can_run_cache_only_prefill(self) -> bool:
        if os.getenv("FLAN_ML5_MTP_CACHE_ONLY_PREFILL", "1") != "1":
            return False
        return self.model.can_run_cache_only_prefill()

    def can_run_cache_only_prefill_for_step(
        self,
        attn_metadata,
        slot_mappings,
    ) -> bool:
        if os.getenv("FLAN_ML5_MTP_CACHE_ONLY_PREFILL", "1") != "1":
            return False
        return self.model.can_run_cache_only_prefill_for_step(
            attn_metadata, slot_mappings
        )

    def forward_cache_only(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> None:
        self.model.forward_cache_only(
            input_ids, positions, hidden_states, inputs_embeds
        )""",
        marker='os.getenv("FLAN_ML5_MTP_CACHE_ONLY_PREFILL", "1") != "1"',
        desc="mtp: add can_run_cache_only_prefill/_for_step & forward_cache_only to MistralLarge5MTP",
    )

    apply_hunk(
        mtp_py,
        old="""        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            build_draft_shortlist_ids,
        )""",
        new="""        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            _certify_mxfp8_scales_safe,
            build_draft_shortlist_ids,
        )""",
        marker="_certify_mxfp8_scales_safe,\n            build_draft_shortlist_ids,",
        desc="mtp: import _certify_mxfp8_scales_safe in post_share_weights",
    )

    apply_hunk(
        mtp_py,
        old="""            self._flan_shortlist_s_linear = s_pad_u8.contiguous()
            self._flan_shortlist_s_swizzled = s_swizzled.contiguous()
            self._flan_shortlist_weight = None
            torch.cuda.empty_cache()""",
        new="""            self._flan_shortlist_s_linear = s_pad_u8.contiguous()
            self._flan_shortlist_s_swizzled = s_swizzled.contiguous()
            _prev_shortlist_safe = bool(getattr(self, "_flan_shortlist_scales_safe", False))
            _new_shortlist_safe = _certify_mxfp8_scales_safe(
                self._flan_shortlist_s_linear,
                self._flan_shortlist_w_mxfp8_u8,
            )
            if _prev_shortlist_safe and not _new_shortlist_safe:
                self._flan_shortlist_scales_safe = False
                raise RuntimeError(
                    "In-place reload downgraded certified MXFP8 weights/scales from safe to unsafe; "
                    "captured CUDA graphs cannot safely replay"
                )
            self._flan_shortlist_scales_safe = _new_shortlist_safe
            self._flan_shortlist_weight = None
            torch.cuda.empty_cache()""",
        marker="self._flan_shortlist_s_linear = s_pad_u8.contiguous()\n            self._flan_shortlist_s_swizzled = s_swizzled.contiguous()\n            _prev_shortlist_safe = bool(getattr(self, \"_flan_shortlist_scales_safe\", False))",
        desc="mtp: certify shortlist weights & scales in MXFP8-direct post_share_weights",
    )

    apply_hunk(
        mtp_py,
        old="""            self._flan_shortlist_s_linear = s_linear.view(torch.uint8).contiguous()
            self._flan_shortlist_s_swizzled = s_swizzled.contiguous()
            self._flan_shortlist_weight = None""",
        new="""            self._flan_shortlist_s_linear = s_linear.view(torch.uint8).contiguous()
            self._flan_shortlist_s_swizzled = s_swizzled.contiguous()
            _prev_shortlist_safe = bool(getattr(self, "_flan_shortlist_scales_safe", False))
            _new_shortlist_safe = _certify_mxfp8_scales_safe(
                self._flan_shortlist_s_linear,
                self._flan_shortlist_w_mxfp8_u8,
            )
            if _prev_shortlist_safe and not _new_shortlist_safe:
                self._flan_shortlist_scales_safe = False
                raise RuntimeError(
                    "In-place reload downgraded certified MXFP8 weights/scales from safe to unsafe; "
                    "captured CUDA graphs cannot safely replay"
                )
            self._flan_shortlist_scales_safe = _new_shortlist_safe
            self._flan_shortlist_weight = None""",
        marker="self._flan_shortlist_s_linear = s_linear.view(torch.uint8).contiguous()\n            self._flan_shortlist_s_swizzled = s_swizzled.contiguous()\n            _prev_shortlist_safe = bool(getattr(self, \"_flan_shortlist_scales_safe\", False))",
        desc="mtp: certify shortlist weights & scales in MXFP8 post_share_weights",
    )

    apply_hunk(
        mtp_py,
        old="""        else:
            local_weight = self._gather_shortlist_local_weight(ids_all)
            self._flan_shortlist_weight = local_weight.contiguous()
            self._flan_shortlist_w_mxfp8 = None""",
        new="""        else:
            local_weight = self._gather_shortlist_local_weight(ids_all)
            self._flan_shortlist_weight = local_weight.contiguous()
            self._flan_shortlist_w_mxfp8 = None
            self._flan_shortlist_scales_safe = False""",
        marker="self._flan_shortlist_w_mxfp8 = None\n            self._flan_shortlist_scales_safe = False",
        desc="mtp: reset _flan_shortlist_scales_safe=False for BF16 shortlist",
    )

    apply_hunk(
        mtp_py,
        old="""        if self._flan_shortlist_ids is None:
            self._flan_shortlist_refreshed = True
            return
        # W1: Never mark refreshed before verifying sources and completing in-place copies!
        self._flan_shortlist_refreshed = False""",
        new="""        if self._flan_shortlist_ids is None:
            self._flan_shortlist_scales_safe = False
            self._flan_shortlist_refreshed = True
            return
        # W1 / P1-1: Record prior certification state before clearing flags so
        # an in-place downgrade from safe -> unsafe fails closed.
        _prev_shortlist_safe = bool(getattr(self, "_flan_shortlist_scales_safe", False))
        self._flan_shortlist_scales_safe = False
        self._flan_shortlist_refreshed = False""",
        marker="_prev_shortlist_safe = bool(getattr(self, \"_flan_shortlist_scales_safe\", False))\n        self._flan_shortlist_scales_safe = False\n        self._flan_shortlist_refreshed = False",
        desc="mtp: preserve _prev_shortlist_safe and reset flags at start of refresh_derived_weights",
    )

    apply_hunk(
        mtp_py,
        old="""            self._flan_shortlist_w_mxfp8.view(torch.uint8).copy_(w_pad_u8)
            self._flan_shortlist_s_linear.copy_(s_pad_u8)
            self._flan_shortlist_s_swizzled.copy_(s_swizzled)
            self._flan_shortlist_refreshed = True
            return""",
        new="""            self._flan_shortlist_w_mxfp8.view(torch.uint8).copy_(w_pad_u8)
            self._flan_shortlist_s_linear.copy_(s_pad_u8)
            self._flan_shortlist_s_swizzled.copy_(s_swizzled)
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                _certify_mxfp8_scales_safe,
            )
            _new_shortlist_safe = _certify_mxfp8_scales_safe(
                self._flan_shortlist_s_linear,
                self._flan_shortlist_w_mxfp8.view(torch.uint8),
            )
            if _prev_shortlist_safe and not _new_shortlist_safe:
                self._flan_shortlist_scales_safe = False
                raise RuntimeError(
                    "In-place reload downgraded certified MXFP8 weights/scales from safe to unsafe; "
                    "captured CUDA graphs cannot safely replay"
                )
            self._flan_shortlist_scales_safe = _new_shortlist_safe
            self._flan_shortlist_refreshed = True
            return""",
        marker="self._flan_shortlist_s_linear.copy_(s_pad_u8)\n            self._flan_shortlist_s_swizzled.copy_(s_swizzled)\n            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (",
        desc="mtp: re-certify shortlist weights/scales + fail-closed L2 wake in MXFP8-direct refresh_derived_weights",
    )

    apply_hunk(
        mtp_py,
        old="""            self._flan_shortlist_w_mxfp8.copy_(w_q)
            self._flan_shortlist_s_linear.copy_(s_linear.view(torch.uint8))
            self._flan_shortlist_s_swizzled.copy_(s_swizzled)
        elif self._flan_shortlist_weight is not None:""",
        new="""            self._flan_shortlist_w_mxfp8.copy_(w_q)
            self._flan_shortlist_s_linear.copy_(s_linear.view(torch.uint8))
            self._flan_shortlist_s_swizzled.copy_(s_swizzled)
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                _certify_mxfp8_scales_safe,
            )
            _new_shortlist_safe = _certify_mxfp8_scales_safe(
                self._flan_shortlist_s_linear,
                self._flan_shortlist_w_mxfp8.view(torch.uint8),
            )
            if _prev_shortlist_safe and not _new_shortlist_safe:
                self._flan_shortlist_scales_safe = False
                raise RuntimeError(
                    "In-place reload downgraded certified MXFP8 weights/scales from safe to unsafe; "
                    "captured CUDA graphs cannot safely replay"
                )
            self._flan_shortlist_scales_safe = _new_shortlist_safe
        elif self._flan_shortlist_weight is not None:""",
        marker="self._flan_shortlist_s_linear.copy_(s_linear.view(torch.uint8))\n            self._flan_shortlist_s_swizzled.copy_(s_swizzled)\n            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (",
        desc="mtp: re-certify shortlist weights/scales + fail-closed L2 wake in MXFP8 refresh_derived_weights",
    )

    apply_hunk(
        mtp_py,
        old="""                if m == 1 and x_2d.dtype == torch.bfloat16:
                    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                        _get_fitq_ext,
                    )

                    logits = _get_fitq_ext().mxfp8_gemv_sm120(
                        x_2d,
                        self._flan_shortlist_w_mxfp8_u8,
                        self._flan_shortlist_s_linear,
                        None,
                    )
                elif m <= 32 and x_2d.dtype == torch.bfloat16 and (self._flan_shortlist_w_mxfp8_u8.shape[0] & 15) == 0:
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
        new="""                if (
                    1 <= m <= 32
                    and x_2d.dtype == torch.bfloat16
                    and (self._flan_shortlist_w_mxfp8_u8.shape[0] & 15) == 0
                ):
                    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                        _USE_MXFP8_SAFE_SCALES,
                        _get_mxfp8_smallm_ext,
                        _mxfp8_smallm_supports_safe_scales,
                    )

                    logits = torch.empty(
                        (m, self._flan_shortlist_w_mxfp8_u8.shape[0]),
                        dtype=torch.bfloat16,
                        device=x_2d.device,
                    )
                    _use_w8a8 = (
                        m >= 2
                        and os.environ.get("FLAN_ML5_MTP_SHORTLIST_W8A8", "1") == "1"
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
                    elif _mxfp8_smallm_supports_safe_scales(_ext):
                        _ext.mxfp8_w8a16_tc_sm120(
                            x_2d,
                            self._flan_shortlist_w_mxfp8_u8,
                            self._flan_shortlist_s_linear,
                            logits,
                            None,
                            bool(
                                getattr(self, "_flan_shortlist_scales_safe", False)
                                and _USE_MXFP8_SAFE_SCALES
                                and os.environ.get("FLAN_ML5_MXFP8_SAFE_SCALES", "1") == "1"
                            ),
                        )
                    else:
                        _ext.mxfp8_w8a16_tc_sm120(
                            x_2d,
                            self._flan_shortlist_w_mxfp8_u8,
                            self._flan_shortlist_s_linear,
                            logits,
                            None,
                        )
                elif m == 1 and x_2d.dtype == torch.bfloat16:
                    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                        _get_fitq_ext,
                    )

                    logits = _get_fitq_ext().mxfp8_gemv_sm120(
                        x_2d,
                        self._flan_shortlist_w_mxfp8_u8,
                        self._flan_shortlist_s_linear,
                        None,
                    )""",
        marker="_mxfp8_smallm_supports_safe_scales(_ext)",
        desc="mtp: route m>=1 W8A16 shortlist through mxfp8_w8a16_tc_sm120 with certified safe_scales",
    )

    # =========================================================================
    # Patch 3a: indexer.py — Astra #4 MistralLarge5Indexer.forward_cache_only
    # =========================================================================
    indexer_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/indexer.py"
    )
    touched.append(indexer_py)

    apply_hunk(
        indexer_py,
        old="""        q_fp8 = q_fp8.view(-1, self.n_heads_padded, self.head_dim)
        q_scale = q_scale.view(-1, self.n_heads_padded)
        weights = weights * q_scale * self.weights_scale
        return self.indexer_op(hidden_states, q_fp8, k, weights)""",
        new="""        q_fp8 = q_fp8.view(-1, self.n_heads_padded, self.head_dim)
        q_scale = q_scale.view(-1, self.n_heads_padded)
        weights = weights * q_scale * self.weights_scale
        return self.indexer_op(hidden_states, q_fp8, k, weights)

    def forward_cache_only(self, hidden_states: torch.Tensor) -> None:
        if not self.use_fused_fp8:
            raise RuntimeError(
                "MistralLarge5Indexer.forward_cache_only requires use_fused_fp8=True"
            )
        if self.k_norm.weight is None or self.k_norm.bias is None:
            raise RuntimeError(
                "MistralLarge5Indexer.forward_cache_only requires affine k_norm weight and bias"
            )
        kw, _ = self.wk_weights_proj(hidden_states)
        k, _ = kw.split([self.head_dim, self.n_heads], dim=-1)
        torch.ops.vllm.mistral_large5_indexer_k_norm_cache_write(
            k,
            self.k_norm.weight,
            self.k_norm.bias,
            float(self.k_norm.eps),
            self.k_cache.kv_cache,
            _encode_layer_name(self.k_cache.prefix),
            self.k_amax_floor,
        )""",
        marker="def forward_cache_only(self, hidden_states: torch.Tensor) -> None:",
        desc="indexer: add Astra #4 MistralLarge5Indexer.forward_cache_only",
    )

    # =========================================================================
    # Patch 2b & 3b: sparse_mqa.py
    #   - Scheduler-derived num_decode_tokens on SparseMQAMetadata (P1-7)
    #   - Pro H5 compacted unique-row BF16 prefill gather in BOTH prefill==None
    #     and fp8.stop branches of SparseMQAImpl.forward (P1-7 & P1-8)
    #   - Astra #4 MistralSparseMQAAttention.can_run_cache_only_prefill,
    #     can_run_cache_only_prefill_for_step (atomic P1-9), & forward_cache_only
    # =========================================================================
    sparse_mqa_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/sparse_mqa.py"
    )
    touched.append(sparse_mqa_py)

    apply_hunk(
        sparse_mqa_py,
        old="""from vllm.models.mistral.mistral_large5.nvidia.indexer import MistralLarge5Indexer""",
        new="""from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
    forward_nvfp4_compacted_prefill,
    nvfp4_prefill_compact_min_subchunk,
    nvfp4_prefill_compact_min_tokens,
    use_nvfp4_kv,
    use_nvfp4_prefill_compact,
)
from vllm.models.mistral.mistral_large5.nvidia.indexer import MistralLarge5Indexer""",
        marker="forward_nvfp4_compacted_prefill,",
        desc="sparse_mqa: import Pro H5 compacted prefill helpers from flan_ml5_1m",
    )

    apply_hunk(
        sparse_mqa_py,
        old="""    num_fp8_tokens: int = 0
    prefill: SparseMQAPrefill | None = None
    query_start_loc: torch.Tensor | None = None""",
        new="""    num_fp8_tokens: int = 0
    prefill: SparseMQAPrefill | None = None
    query_start_loc: torch.Tensor | None = None
    num_decode_tokens: int | None = None""",
        marker="num_decode_tokens: int | None = None",
        desc="sparse_mqa: add scheduler-derived num_decode_tokens field to SparseMQAMetadata (P1-7)",
    )

    apply_hunk(
        sparse_mqa_py,
        old="""        num_decodes, num_prefills, _, _ = split_decodes_and_prefills(
            common_attn_metadata, decode_threshold=self.reorder_batch_threshold
        )
        query_start_loc = common_attn_metadata.query_start_loc_cpu.numpy()
        if num_prefills:""",
        new="""        num_decodes, num_prefills, _, _ = split_decodes_and_prefills(
            common_attn_metadata, decode_threshold=self.reorder_batch_threshold
        )
        query_start_loc = common_attn_metadata.query_start_loc_cpu.numpy()
        num_decode_tokens = int(query_start_loc[num_decodes])
        if num_prefills:""",
        marker="num_decode_tokens = int(query_start_loc[num_decodes])",
        desc="sparse_mqa: record scheduler-derived num_decode_tokens in SparseMQAMetadataBuilder.build (P1-7)",
    )

    apply_hunk(
        sparse_mqa_py,
        old="""        # Requests [0, num_decodes) now run on the FP8 kernel.
        num_fp8_tokens = int(query_start_loc[num_decodes])
        return replace(
            metadata,
            num_fp8_tokens=num_fp8_tokens,
            prefill=self._build_prefill(
                common_attn_metadata, num_decodes, num_prefills, num_fp8_tokens
            )
            if num_prefills
            else None,
        )""",
        new="""        # Requests [0, num_decodes) now run on the FP8 kernel.
        num_fp8_tokens = int(query_start_loc[num_decodes])
        return replace(
            metadata,
            num_fp8_tokens=num_fp8_tokens,
            prefill=self._build_prefill(
                common_attn_metadata, num_decodes, num_prefills, num_fp8_tokens
            )
            if num_prefills
            else None,
            num_decode_tokens=num_decode_tokens,
        )""",
        marker="num_decode_tokens=num_decode_tokens,",
        desc="sparse_mqa: attach num_decode_tokens to SparseMQAMetadata in build() (P1-7)",
    )

    apply_hunk(
        sparse_mqa_py,
        old="""        if prefill is None:
            # The kernel pads small head counts itself and splits the top-k of
            # small batches across CTAs.
            self.kernel(query, kv, indices, self.scale, None, valid_counts, output)
            return output
        fp8 = slice(attn_metadata.num_fp8_tokens)
        if fp8.stop:
            self.kernel(
                query[fp8],
                kv,
                indices[fp8],
                self.scale,
                None,
                valid_counts[fp8],
                output[fp8],
            )
        (workspace,) = current_workspace_manager().get_simultaneous(self.workspace_spec)""",
        new="""        if prefill is None:
            _raw_dec = getattr(attn_metadata, "num_decode_tokens", None)
            # Fail closed when num_decode_tokens is absent: treat batch as decode/FP8 direct.
            _dec_end = (
                num_tokens if _raw_dec is None else max(0, min(int(_raw_dec), num_tokens))
            )
            _pf_n = num_tokens - _dec_end
            if (
                self.is_fp8
                and use_nvfp4_kv()
                and use_nvfp4_prefill_compact()
                and valid_counts is not None
                and _pf_n >= nvfp4_prefill_compact_min_tokens()
                and not torch.cuda.is_current_stream_capturing()
            ):
                (workspace,) = current_workspace_manager().get_simultaneous(
                    self.workspace_spec
                )
                if workspace.shape[0] > 1:
                    if _dec_end > 0:
                        _dec = slice(0, _dec_end)
                        self.kernel(
                            query[_dec],
                            kv,
                            indices[_dec],
                            self.scale,
                            None,
                            valid_counts[_dec],
                            output[_dec],
                        )
                    _pf = slice(_dec_end, num_tokens)
                    forward_nvfp4_compacted_prefill(
                        query[_pf],
                        kv,
                        indices[_pf],
                        valid_counts[_pf],
                        output[_pf],
                        workspace,
                        self.scale,
                        self.dequantize_rows,
                        self.prefill_kernel,
                        self.kernel,
                        min_subchunk=nvfp4_prefill_compact_min_subchunk(),
                    )
                    return output
            # The kernel pads small head counts itself and splits the top-k of
            # small batches across CTAs.
            self.kernel(query, kv, indices, self.scale, None, valid_counts, output)
            return output
        (workspace,) = current_workspace_manager().get_simultaneous(self.workspace_spec)
        fp8 = slice(attn_metadata.num_fp8_tokens)
        if fp8.stop:
            _raw_dec = getattr(attn_metadata, "num_decode_tokens", None)
            # Fail closed when num_decode_tokens is absent: treat fp8 slice as decode/FP8 direct.
            _dec_end = (
                fp8.stop if _raw_dec is None else max(0, min(int(_raw_dec), fp8.stop))
            )
            _pf_n = fp8.stop - _dec_end
            if (
                self.is_fp8
                and use_nvfp4_kv()
                and use_nvfp4_prefill_compact()
                and valid_counts is not None
                and _pf_n >= nvfp4_prefill_compact_min_tokens()
                and workspace.shape[0] > 1
                and not torch.cuda.is_current_stream_capturing()
            ):
                if _dec_end > 0:
                    _dec = slice(0, _dec_end)
                    self.kernel(
                        query[_dec],
                        kv,
                        indices[_dec],
                        self.scale,
                        None,
                        valid_counts[_dec],
                        output[_dec],
                    )
                _pf = slice(_dec_end, fp8.stop)
                forward_nvfp4_compacted_prefill(
                    query[_pf],
                    kv,
                    indices[_pf],
                    valid_counts[_pf],
                    output[_pf],
                    workspace,
                    self.scale,
                    self.dequantize_rows,
                    self.prefill_kernel,
                    self.kernel,
                    min_subchunk=nvfp4_prefill_compact_min_subchunk(),
                )
            else:
                self.kernel(
                    query[fp8],
                    kv,
                    indices[fp8],
                    self.scale,
                    None,
                    valid_counts[fp8],
                    output[fp8],
                )""",
        marker="forward_nvfp4_compacted_prefill(",
        desc="sparse_mqa: wire Pro H5 compacted prefill into prefill==None and fp8.stop (P1-7 prefill span + valid_counts)",
    )

    apply_hunk(
        sparse_mqa_py,
        old="""        attn_output = self.attn(query, key, value)
        output, _ = call_row_parallel(self.o_proj, attn_output)
        return output""",
        new="""        attn_output = self.attn(query, key, value)
        output, _ = call_row_parallel(self.o_proj, attn_output)
        return output

    def can_run_cache_only_prefill(self) -> bool:
        from vllm.distributed.kv_transfer import has_kv_transfer_group

        if has_kv_transfer_group():
            return False
        attn_backend = getattr(self.attn, "attn_backend", None)
        if getattr(attn_backend, "forward_includes_kv_cache_update", True):
            return False
        impl = self.attn.impl
        if getattr(impl, "dcp_world_size", 1) != 1:
            return False
        if (
            getattr(self.attn, "kv_sharing_target_layer_name", None) is not None
            or getattr(impl, "kv_sharing_target_layer_name", None) is not None
        ):
            return False
        if self.indexer is not None and not (
            self.indexer.use_fused_fp8
            and self.indexer.k_norm.weight is not None
            and self.indexer.k_norm.bias is not None
        ):
            return False
        return True

    def can_run_cache_only_prefill_for_step(
        self,
        attn_metadata,
        slot_mappings,
    ) -> bool:
        if not self.can_run_cache_only_prefill():
            return False
        if not isinstance(attn_metadata, dict) or not attn_metadata:
            return False
        if attn_metadata.get(self.attn.layer_name) is None:
            return False
        if slot_mappings is None:
            return False
        layer_slot_mapping = (
            slot_mappings.get(self.attn.layer_name)
            if isinstance(slot_mappings, dict)
            else slot_mappings
        )
        if layer_slot_mapping is None:
            return False
        kv_cache = getattr(self.attn, "kv_cache", None)
        if isinstance(kv_cache, (list, tuple)):
            if not kv_cache or any(c is None or c.numel() <= 0 for c in kv_cache):
                return False
        elif kv_cache is None or kv_cache.numel() <= 0:
            return False
        if self.indexer is not None:
            k_cache = getattr(self.indexer, "k_cache", None)
            if k_cache is None:
                return False
            k_kv = getattr(k_cache, "kv_cache", None)
            if k_kv is None or k_kv.numel() <= 0:
                return False
            k_prefix = getattr(k_cache, "prefix", None)
            if not k_prefix:
                return False
            k_slot_mapping = (
                slot_mappings.get(k_prefix)
                if isinstance(slot_mappings, dict)
                else slot_mappings
            )
            if k_slot_mapping is None:
                return False
            k_meta = attn_metadata.get(k_prefix)
            if k_meta is None or getattr(k_meta, "slot_mapping", None) is None:
                return False
        return True

    def forward_cache_only(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
        normed_hidden_states: torch.Tensor | None = None,
    ) -> None:
        from vllm.forward_context import get_forward_context

        forward_context = get_forward_context()
        kv_cache = self.attn.kv_cache
        if isinstance(kv_cache, (list, tuple)):
            kv_cache = kv_cache[forward_context.virtual_engine]
        slot_mapping_raw = forward_context.slot_mapping
        layer_slot_mapping = (
            slot_mapping_raw.get(self.attn.layer_name)
            if isinstance(slot_mapping_raw, dict)
            else slot_mapping_raw
        )
        if (
            not isinstance(forward_context.attn_metadata, dict)
            or forward_context.attn_metadata.get(self.attn.layer_name) is None
            or layer_slot_mapping is None
            or kv_cache is None
            or kv_cache.numel() <= 0
        ):
            raise RuntimeError(
                f"MistralSparseMQAAttention.forward_cache_only({self.attn.layer_name}): "
                "requires validated attn_metadata, slot_mapping, and non-empty kv_cache"
            )
        if self.indexer is not None:
            k_cache = getattr(self.indexer, "k_cache", None)
            k_kv = getattr(k_cache, "kv_cache", None) if k_cache is not None else None
            k_prefix = getattr(k_cache, "prefix", None) if k_cache is not None else None
            k_slot_mapping = (
                slot_mapping_raw.get(k_prefix)
                if isinstance(slot_mapping_raw, dict) and k_prefix is not None
                else slot_mapping_raw
            )
            k_meta = (
                forward_context.attn_metadata.get(k_prefix)
                if k_prefix is not None
                else None
            )
            if (
                k_kv is None
                or k_kv.numel() <= 0
                or k_slot_mapping is None
                or k_meta is None
                or getattr(k_meta, "slot_mapping", None) is None
            ):
                raise RuntimeError(
                    f"MistralSparseMQAAttention.forward_cache_only({self.attn.layer_name}): "
                    "requires validated indexer metadata, slot_mapping, and non-empty k_cache"
                )

        qkv, _ = self.qkv_proj(hidden_states)
        _, key, value = qkv.split([self.q_size, self.kv_size, self.v_size], dim=-1)
        key = key.view(-1, self.num_kv_heads, self.head_dim)
        value = value.view(-1, self.num_kv_heads, self.v_head_dim)

        self.attn.impl.do_kv_cache_update(
            self.attn, key, value, kv_cache, layer_slot_mapping
        )

        if self.indexer is not None:
            indexer_input = (
                normed_hidden_states
                if normed_hidden_states is not None
                else hidden_states
            )
            if not isinstance(indexer_input, torch.Tensor):
                raise RuntimeError(
                    "MistralSparseMQAAttention.forward_cache_only requires Tensor indexer_input"
                )
            self.indexer.forward_cache_only(indexer_input)""",
        marker="def can_run_cache_only_prefill_for_step(",
        desc="sparse_mqa: add Astra #4 MistralSparseMQAAttention atomic cache-only prefill (P1-9)",
    )

    # =========================================================================
    # Patch 3d: speculator.py — Astra #4 TargetDependentARSpeculator.propose & _prefill
    # =========================================================================
    speculator_py = _resolve_vllm_file(
        vllm_root, "v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py"
    )
    touched.append(speculator_py)

    apply_hunk(
        speculator_py,
        old="""            self._prefill(
                num_reqs,
                prefill_batch_desc.num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=prefill_batch_desc.cg_mode,
                mm_inputs=mm_inputs,
                skip_sample=num_speculative_tokens == 0,
            )""",
        new="""            self._prefill(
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
            )""",
        marker="skip_sample=num_speculative_tokens == 0,\n                dummy_run=dummy_run,\n                is_profile=is_profile,",
        desc="speculator: pass dummy_run and is_profile into _prefill (P1-9)",
    )

    apply_hunk(
        speculator_py,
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
    ) -> None:
        last_token_indices = self.last_token_indices[:num_reqs]""",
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
    ) -> None:
        _is_capturing = (
            hasattr(torch, "cuda")
            and hasattr(torch.cuda, "is_current_stream_capturing")
            and torch.cuda.is_current_stream_capturing()
        )
        _mm_cache_only_ok = True
        if self.supports_mm_inputs:
            if (
                self.inputs_embeds is None
                or len(getattr(self.inputs_embeds, "shape", ())) < 1
                or int(self.inputs_embeds.shape[0]) < int(num_tokens)
            ):
                _mm_cache_only_ok = False
            elif mm_inputs is not None:
                _mm_embeds, _is_mm_embed = mm_inputs
                _mm_cache_only_ok = (
                    _is_mm_embed is not None
                    and len(getattr(_is_mm_embed, "shape", ())) >= 1
                    and int(_is_mm_embed.shape[0]) >= int(num_tokens)
                )
        _can_step_fn = getattr(
            self.model, "can_run_cache_only_prefill_for_step", None
        )
        _can_static_fn = getattr(self.model, "can_run_cache_only_prefill", None)
        if (
            skip_sample
            and not dummy_run
            and not is_profile
            and cudagraph_runtime_mode == CUDAGraphMode.NONE
            and self.pcp_manager is None
            and attn_metadata is not None
            and slot_mappings is not None
            and not _is_capturing
            and _mm_cache_only_ok
            and callable(getattr(self.model, "forward_cache_only", None))
            and (
                _can_step_fn(attn_metadata, slot_mappings)
                if callable(_can_step_fn)
                else (callable(_can_static_fn) and _can_static_fn())
            )
        ):
            input_buffers = self.input_buffers
            batch_descriptor = BatchDescriptor(num_tokens=num_tokens)
            with (
                torch.inference_mode(),
                set_forward_context(
                    attn_metadata,
                    self.vllm_config,
                    num_tokens=num_tokens,
                    cudagraph_runtime_mode=cudagraph_runtime_mode,
                    num_tokens_across_dp=num_tokens_across_dp,
                    slot_mapping=slot_mappings,
                    batch_descriptor=batch_descriptor,
                    is_padding=None,
                ),
            ):
                inputs_embeds = None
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
                    inputs_embeds = self.inputs_embeds[:num_tokens]
                self.model.forward_cache_only(
                    input_ids=input_buffers.input_ids[:num_tokens],
                    positions=input_buffers.positions[:num_tokens],
                    hidden_states=self.hidden_states[:num_tokens],
                    inputs_embeds=inputs_embeds,
                )
            return

        last_token_indices = self.last_token_indices[:num_reqs]""",
        marker="can_run_cache_only_prefill_for_step",
        desc="speculator: dispatch skip_sample eager prefill to model.forward_cache_only (Astra #4 + P1-9/P1-10/P2)",
    )

    # =========================================================================
    # Patch 4b: cuda_communicator.py — Wave B6 PREFER_OVER_FI defaults
    # =========================================================================
    cuda_comm_py = _resolve_vllm_file(
        vllm_root, "distributed/device_communicators/cuda_communicator.py"
    )
    touched.append(cuda_comm_py)

    apply_hunk(
        cuda_comm_py,
        old="""            and os.environ.get("FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI", "0") == "1"
        ):
            _prefer_elems = int(
                os.environ.get("FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI_ELEMS", "131072")
            )""",
        new="""            and os.environ.get("FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI", "1") == "1"
        ):
            _prefer_elems = int(
                os.environ.get("FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI_ELEMS", "147456")
            )""",
        marker='os.environ.get("FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI_ELEMS", "147456")',
        desc="cuda_communicator: default PREFER_OVER_FI=1 and PREFER_OVER_FI_ELEMS=147456 (48*3072)",
    )

    for p in touched:
        py_compile.compile(str(p), doraise=True)
    return touched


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
