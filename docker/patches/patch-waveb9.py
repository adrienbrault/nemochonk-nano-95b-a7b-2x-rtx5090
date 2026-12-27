#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Wave B9 (`r15-waveb9`) lossless SM120 serving optimizations on top of nemochonk-vllm:r14-waveb8.

Idempotent, Level-2 sleep/wake safe, CUDA-graph safe, env-gated patch script
for Mistral 5 NemoChonk-Nano-95B-A7B on flan (2x RTX 5090, SM120, TP=2, MTP=3,
FITQ 2.0 3.15bpw, NVFP4 KV cache):

1. Target 1 — `models/mistral/mistral_large5/nvidia/flan_ml5_1m.py` (10 hunks):
   - Add `_SPARSE_MQA_NVFP4_EXT = None` and `_BF12_CSR_LM_HEAD_EXT = None` globals.
   - Add `_flan_bf12_packed`, `_flan_bf12_csr_row_ptr`, `_flan_bf12_csr_col_val`
     to `FLAN_DISCARDABLE_TENSOR_ATTRS` (Level-2 sleep discards 576.8 MiB/GPU
     and graph-tensor inventory verifies exact virtual-address preservation).
   - Add `use_bf12_lm_head()`, `_get_bf12_csr_lm_head_ext()`,
     `_get_sparse_mqa_nvfp4_ext()`, `use_sparse_mqa_nvfp4_cuda()`, and
     `sparse_mqa_nvfp4_cuda_splits()`.
   - Add `FlanBf12CsrLMHeadMethod(UnquantizedLinearMethod)` with
     `_flan_requires_layerwise_reload = True`, pointer-preserving Level-2 reload
     (fail-closed on `exp_lut` or CSR `nnz`/shape change), immediate release of
     the raw 768 MiB BF16 weight, and direct FP32/BF16 output projection.
   - Smart `auto` default for `use_nvfp4_prefill_compact()`: `"0"` -> False,
     `"1"` -> True, `"auto"`/unset -> `not use_sparse_mqa_nvfp4_cuda()`.
   - Bump `_FAST_MXFP8_LARGE_M_MAX_ELEMS` default from `"12582912"` (`4096*3072`)
     to `"18874368"` (`6144*3072`), keeping `[64, 9216, 3072]` on FlashInfer.
   - Lower `flan_pcie_tp2_bulk_all_reduce_bf16` hard clamp `65536` -> `32768`
     (default `FLAN_ML5_PCIE_BULK_AR_MIN_ELEMS` = `"49152"`) and wire
     rank-invariant protocol priority BEFORE alignment normalization:
     `use_int8` (opt-in OFF) -> `use_dma_bf12` (default ON, `>= 786432`) ->
     `use_dma` (default OFF, `>= 786432`) -> `use_exp12` (default OFF,
     `>= 1048576`) -> SM `all_reduce_bf16`.
   - Wire `fast_delta` (`FLAN_ML5_TAIL_FAST_DELTA`, default `"1"`) into
     `flan_pcie_tp2_dist_stochastic_mtp_sample` with cached signature
     detection and graceful fallback for older `.so` builds.

2. Target 2 — `models/mistral/mistral_large5/nvidia/sparse_mqa_triton.py` (2 hunks):
   - Dispatch `triton_sparse_mqa_fp8_fwd` to
     `_flan_sparse_mqa_nvfp4_C.sparse_mqa_nvfp4_fwd` when `_USE_NVFP4_KV` and
     `use_sparse_mqa_nvfp4_cuda()` and all preconditions hold, returning exact
     `(out, max_logits, lse)` and falling through cleanly to Triton otherwise.

3. Target 3 — `distributed/device_communicators/cuda_communicator.py` (1 hunk):
   - Lower `FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI_ELEMS` default `"147456"` -> `"49152"`.

4. Target 4 — `models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py` (2 hunks):
   - Dispatch `ParallelLMHead` -> `FlanOnlineMxfp8LinearMethod` (if MXFP8),
     else `FlanBf12CsrLMHeadMethod` (if `use_bf12_lm_head()`), else
     `UnquantizedLinearMethod`.

5. Target 5 — `model_executor/model_loader/reload/direct.py` (1 hunk):
   - Refuse direct reload (use layerwise) when `FLAN_ML5_BF12_LM_HEAD=1`.

6. Target 6 — `model_executor/layers/logits_processor.py` (1 hunk):
   - Route `FlanBf12CsrLMHeadMethod` directly through
     `quant_method.apply(..., out_dtype=self.head_dtype)` (zero extra FP32 cast).

7. Target 7 — `models/mistral/mistral_large5/nvidia/mtp.py` (3 hunks):
   - Support shared BF12+CSR `lm_head` (`_flan_bf12_packed`) in
     `post_share_weights()`, `_gather_shortlist_local_weight()` (temporary
     unpack via `ext.unpack_bf12_csr(...)`, freed immediately in `finally:`
     with `torch.cuda.empty_cache()`), and `refresh_derived_weights()`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import py_compile
import sysconfig

EXPECTED_TARGET_COUNT = 7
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
    # Target 1: models/mistral/mistral_large5/nvidia/flan_ml5_1m.py (10 hunks)
    # =========================================================================
    flan_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/flan_ml5_1m.py"
    )
    touched.append(flan_py)

    # H1
    apply_hunk(
        flan_py,
        old="""_GDP_PREFILL_EXT = None
_TARGET_PREFILL_EMBED_CACHE: tuple[object, torch.Tensor, torch.Tensor] | None = None""",
        new="""_GDP_PREFILL_EXT = None
_SPARSE_MQA_NVFP4_EXT = None
_BF12_CSR_LM_HEAD_EXT = None
_TARGET_PREFILL_EMBED_CACHE: tuple[object, torch.Tensor, torch.Tensor] | None = None""",
        marker="_BF12_CSR_LM_HEAD_EXT = None",
        desc="flan_ml5_1m: add _SPARSE_MQA_NVFP4_EXT and _BF12_CSR_LM_HEAD_EXT globals",
    )

    # H2
    apply_hunk(
        flan_py,
        old="""    "_flan_shortlist_s_swizzled",
)""",
        new="""    "_flan_shortlist_s_swizzled",
    "_flan_bf12_packed",
    "_flan_bf12_csr_row_ptr",
    "_flan_bf12_csr_col_val",
)""",
        marker='"_flan_bf12_packed",',
        desc="flan_ml5_1m: add BF12+CSR attrs to FLAN_DISCARDABLE_TENSOR_ATTRS",
    )

    # H3
    apply_hunk(
        flan_py,
        old="""def use_online_mxfp8_lm_head() -> bool:
    return os.environ.get("FLAN_ML5_ONLINE_MXFP8_LM_HEAD", "0") == "1\"""",
        new="""def use_online_mxfp8_lm_head() -> bool:
    return os.environ.get("FLAN_ML5_ONLINE_MXFP8_LM_HEAD", "0") == "1"


def use_bf12_lm_head() -> bool:
    return (
        os.environ.get("FLAN_ML5_BF12_LM_HEAD", "1") == "1"
        and not use_online_mxfp8_lm_head()
        and _get_bf12_csr_lm_head_ext() is not None
    )""",
        marker="def use_bf12_lm_head() -> bool:",
        desc="flan_ml5_1m: add use_bf12_lm_head() helper",
    )

    # H4
    apply_hunk(
        flan_py,
        old="""def _get_gdp_prefill_ext():
    global _GDP_PREFILL_EXT
    if _GDP_PREFILL_EXT is None:
        try:
            from vllm.models.mistral.mistral_large5.nvidia import (
                _flan_gdp_prefill_C,
            )
            _GDP_PREFILL_EXT = _flan_gdp_prefill_C
        except ImportError:
            _GDP_PREFILL_EXT = False
    return None if _GDP_PREFILL_EXT is False else _GDP_PREFILL_EXT""",
        new="""def _get_gdp_prefill_ext():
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


def _get_sparse_mqa_nvfp4_ext():
    global _SPARSE_MQA_NVFP4_EXT
    if _SPARSE_MQA_NVFP4_EXT is None:
        try:
            from vllm.models.mistral.mistral_large5.nvidia import (
                _flan_sparse_mqa_nvfp4_C,
            )
            _SPARSE_MQA_NVFP4_EXT = _flan_sparse_mqa_nvfp4_C
        except ImportError:
            _SPARSE_MQA_NVFP4_EXT = False
    return None if _SPARSE_MQA_NVFP4_EXT is False else _SPARSE_MQA_NVFP4_EXT


def use_sparse_mqa_nvfp4_cuda() -> bool:
    return (
        os.environ.get("FLAN_ML5_SPARSE_MQA_NVFP4_CUDA", "1") == "1"
        and use_nvfp4_kv()
        and _get_sparse_mqa_nvfp4_ext() is not None
    )


def sparse_mqa_nvfp4_cuda_splits() -> int:
    return int(os.environ.get("FLAN_ML5_SPARSE_MQA_NVFP4_SPLITS", "0"))


def _get_bf12_csr_lm_head_ext():
    global _BF12_CSR_LM_HEAD_EXT
    if _BF12_CSR_LM_HEAD_EXT is None:
        try:
            from vllm.models.mistral.mistral_large5.nvidia import (
                _flan_bf12_csr_lm_head_C,
            )
            _BF12_CSR_LM_HEAD_EXT = _flan_bf12_csr_lm_head_C
        except ImportError:
            _BF12_CSR_LM_HEAD_EXT = False
    return None if _BF12_CSR_LM_HEAD_EXT is False else _BF12_CSR_LM_HEAD_EXT""",
        marker="def _get_bf12_csr_lm_head_ext():",
        desc="flan_ml5_1m: add NVFP4 sparse MQA and BF12+CSR lm_head ext loaders",
    )

    # H5
    apply_hunk(
        flan_py,
        old="""_FAST_MXFP8_LARGE_M_MAX_ELEMS = int(
    os.environ.get("FLAN_ML5_FAST_MXFP8_LARGE_M_MAX_ELEMS", "12582912")
)""",
        new="""_FAST_MXFP8_LARGE_M_MAX_ELEMS = int(
    os.environ.get("FLAN_ML5_FAST_MXFP8_LARGE_M_MAX_ELEMS", "18874368")
)""",
        marker='os.environ.get("FLAN_ML5_FAST_MXFP8_LARGE_M_MAX_ELEMS", "18874368")',
        desc="flan_ml5_1m: bump _FAST_MXFP8_LARGE_M_MAX_ELEMS default to 18874368",
    )

    # H6
    apply_hunk(
        flan_py,
        old="""    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.kernel is not None
        return self.kernel.apply_weights(layer, x, bias)""",
        new="""    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.kernel is not None
        return self.kernel.apply_weights(layer, x, bias)


# ---------------------------------------------------------------------------
# 1b. 100% Bit-exact lossless BF12+CSR target lm_head (SM120, Level-2 safe)
# ---------------------------------------------------------------------------
class FlanBf12CsrLMHeadMethod(UnquantizedLinearMethod):
    \"\"\"Packs BF16 ParallelLMHead weights into lossless SM120 BF12+CSR format.\"\"\"

    _flan_requires_layerwise_reload = True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w = layer.weight.data
        if (
            not w.is_cuda
            or w.dtype != torch.bfloat16
            or w.dim() != 2
            or w.numel() == 0
        ):
            raise RuntimeError(
                "FlanBf12CsrLMHeadMethod.process_weights_after_loading expected a "
                f"non-empty 2D CUDA bfloat16 weight (layerwise reload must restore BF16 first), "
                f"got shape={tuple(w.shape)} dtype={w.dtype} device={w.device}"
            )
        n_out, k_in = int(w.shape[0]), int(w.shape[1])
        if (n_out % 16) != 0 or (k_in % 128) != 0:
            raise ValueError(
                f"FlanBf12CsrLMHeadMethod requires N%16==0 and K%128==0, got ({n_out}, {k_in})"
            )
        ext = _get_bf12_csr_lm_head_ext()
        if ext is None:
            raise RuntimeError(
                "FlanBf12CsrLMHeadMethod requires _flan_bf12_csr_lm_head_C extension"
            )
        dev = w.device
        w_c = w if w.is_contiguous() else w.contiguous()
        if (w_c.data_ptr() & 15) != 0:
            w_c = w_c.clone()
        packed, row_ptr, col_val, exp_lut = ext.pack_bf12_csr(w_c)
        lut_regs = tuple(int(v) for v in ext.exp_lut_to_regs(exp_lut))

        is_reload = hasattr(layer, "_flan_bf12_lut")
        if is_reload:
            if lut_regs != layer._flan_bf12_lut:
                raise RuntimeError(
                    "BF12+CSR lm_head reload changed exp_lut; captured CUDA graphs "
                    "bake lut0..3 scalars and cannot safely replay"
                )
            prev_col = getattr(layer, "_flan_bf12_csr_col_val", None)
            prev_packed = getattr(layer, "_flan_bf12_packed", None)
            prev_row = getattr(layer, "_flan_bf12_csr_row_ptr", None)
            if (
                prev_col is None
                or col_val.shape != prev_col.shape
                or prev_packed is None
                or packed.shape != prev_packed.shape
                or prev_row is None
                or row_ptr.shape != prev_row.shape
            ):
                raise RuntimeError(
                    "BF12+CSR lm_head reload changed CSR nnz or packed shape; "
                    "captured CUDA graphs cannot safely replay"
                )

        _assign_or_copy_gpu(
            layer, "_flan_bf12_packed", packed, dev, require_inplace=is_reload
        )
        _assign_or_copy_gpu(
            layer, "_flan_bf12_csr_row_ptr", row_ptr, dev, require_inplace=is_reload
        )
        _assign_or_copy_gpu(
            layer, "_flan_bf12_csr_col_val", col_val, dev, require_inplace=is_reload
        )
        layer._flan_bf12_n = n_out
        layer._flan_bf12_k = k_in
        layer._flan_bf12_lut = lut_regs
        layer._flan_bf12_exp_lut_cpu = exp_lut.cpu()
        layer._flan_bf12_device = dev
        del packed, row_ptr, col_val, exp_lut, w_c, w
        layer._parameters["weight"] = Parameter(
            torch.empty((0,), dtype=torch.bfloat16, device=dev),
            requires_grad=False,
        )
        torch.cuda.empty_cache()

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        target_dtype = out_dtype if out_dtype is not None else x.dtype
        n_out = int(layer._flan_bf12_n)
        flat = x.reshape(-1, x.shape[-1])
        m = int(flat.shape[0])
        if m == 0:
            return torch.empty(
                (*x.shape[:-1], n_out), dtype=target_dtype, device=flat.device
            )
        if flat.dtype != torch.bfloat16:
            flat = flat.to(torch.bfloat16)
        if not flat.is_contiguous():
            flat = flat.contiguous()
        if (flat.data_ptr() & 15) != 0:
            flat = flat.clone()
        ext = _get_bf12_csr_lm_head_ext()
        if ext is None:
            raise RuntimeError(
                "FlanBf12CsrLMHeadMethod requires _flan_bf12_csr_lm_head_C extension"
            )
        lut0, lut1, lut2, lut3 = layer._flan_bf12_lut
        if target_dtype == torch.bfloat16:
            out = torch.empty((m, n_out), dtype=torch.bfloat16, device=flat.device)
            ext.lm_head_bf16(
                flat,
                layer._flan_bf12_packed,
                layer._flan_bf12_csr_row_ptr,
                layer._flan_bf12_csr_col_val,
                lut0,
                lut1,
                lut2,
                lut3,
                out,
            )
        else:
            out = torch.empty((m, n_out), dtype=torch.float32, device=flat.device)
            ext.lm_head_fp32(
                flat,
                layer._flan_bf12_packed,
                layer._flan_bf12_csr_row_ptr,
                layer._flan_bf12_csr_col_val,
                lut0,
                lut1,
                lut2,
                lut3,
                out,
            )
            if target_dtype != torch.float32:
                out = out.to(target_dtype)
        if bias is not None:
            out = out + bias.to(out.dtype)
        return out.reshape(*x.shape[:-1], n_out)""",
        marker="class FlanBf12CsrLMHeadMethod(UnquantizedLinearMethod):",
        desc="flan_ml5_1m: add FlanBf12CsrLMHeadMethod (Level-2 safe, FP32/BF16)",
    )

    # H7
    apply_hunk(
        flan_py,
        old="""def use_nvfp4_prefill_compact() -> bool:
    return os.environ.get("FLAN_ML5_NVFP4_PREFILL_COMPACT", "1") == "1" """,
        new="""def use_nvfp4_prefill_compact() -> bool:
    val = os.environ.get("FLAN_ML5_NVFP4_PREFILL_COMPACT", "auto").strip().lower()
    if val == "0":
        return False
    if val == "1":
        return True
    return not use_sparse_mqa_nvfp4_cuda()""",
        alt_olds=(
            """def use_nvfp4_prefill_compact() -> bool:
    return os.environ.get("FLAN_ML5_NVFP4_PREFILL_COMPACT", "1") == "1\"""",
        ),
        marker='os.environ.get("FLAN_ML5_NVFP4_PREFILL_COMPACT", "auto")',
        desc="flan_ml5_1m: smart auto default for use_nvfp4_prefill_compact",
    )

    # H8
    apply_hunk(
        flan_py,
        old="""    if min_elems_override is not None:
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
    enable_pdl = os.environ.get("FLAN_ML5_PCIE_BULK_PDL", "1") == "1"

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
        new="""    if min_elems_override is not None:
        min_elems = max(32768, int(min_elems_override))
    else:
        min_elems = max(
            32768, int(os.environ.get("FLAN_ML5_PCIE_BULK_AR_MIN_ELEMS", "49152"))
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
    enable_pdl = os.environ.get("FLAN_ML5_PCIE_BULK_PDL", "1") == "1"

    # P0-1 + P1-6: Select wire protocol using ONLY rank-invariant properties
    # (never pointer alignment of inp or out), then normalize alignment
    # afterwards so both TP ranks always run the exact same collective.
    # Priority: int8 (opt-in OFF) > dma_bf12 > dma > exp12 > SM bf16.
    is_capturing = torch.cuda.is_current_stream_capturing()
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
        and not is_capturing
        and hasattr(ws, "all_reduce_int8")
    )
    dma_allow_capture = (
        os.environ.get("FLAN_ML5_PCIE_BULK_AR_DMA_ALLOW_CAPTURE", "0") == "1"
    )
    dma_bf12_enabled = (
        os.environ.get("FLAN_ML5_PCIE_BULK_AR_DMA_BF12", "1") == "1"
    )
    dma_bf12_min_elems = int(
        os.environ.get("FLAN_ML5_PCIE_BULK_AR_DMA_BF12_MIN_ELEMS", "786432")
    )
    use_dma_bf12 = (
        not use_int8
        and dma_bf12_enabled
        and inp.dtype == torch.bfloat16
        and inp.numel() >= dma_bf12_min_elems
        and (dma_allow_capture or not is_capturing)
        and hasattr(ws, "all_reduce_bf16_dma_bf12")
    )
    dma_enabled = os.environ.get("FLAN_ML5_PCIE_BULK_AR_DMA", "0") == "1"
    dma_min_elems = int(
        os.environ.get("FLAN_ML5_PCIE_BULK_AR_DMA_MIN_ELEMS", "786432")
    )
    use_dma = (
        not use_int8
        and not use_dma_bf12
        and dma_enabled
        and inp.dtype == torch.bfloat16
        and inp.numel() >= dma_min_elems
        and (dma_allow_capture or not is_capturing)
        and hasattr(ws, "all_reduce_bf16_dma")
    )
    exp12_enabled = os.environ.get("FLAN_ML5_PCIE_BULK_AR_EXP12", "0") == "1"
    exp12_min_elems = int(
        os.environ.get("FLAN_ML5_PCIE_BULK_AR_EXP12_MIN_ELEMS", "1048576")
    )
    exp12_allow_capture = (
        os.environ.get("FLAN_ML5_PCIE_BULK_AR_EXP12_ALLOW_CAPTURE", "0") == "1"
    )
    use_exp12 = (
        not use_int8
        and not use_dma_bf12
        and not use_dma
        and exp12_enabled
        and inp.dtype == torch.bfloat16
        and inp.numel() >= exp12_min_elems
        and (exp12_allow_capture or not is_capturing)
        and hasattr(ws, "all_reduce_bf16_exp12")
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

    if use_dma_bf12:
        return ws.all_reduce_bf16_dma_bf12(inp_use, out)

    if use_dma:
        return ws.all_reduce_bf16_dma(inp_use, out)

    if use_exp12:
        return ws.all_reduce_bf16_exp12(
            inp_use,
            out,
            blocks=0,
            threads=256,
            enable_pdl=enable_pdl,
        )

    return ws.all_reduce_bf16(inp_use, out, blocks=0, enable_pdl=enable_pdl)""",
        marker="ws.all_reduce_bf16_dma_bf12(",
        desc="flan_ml5_1m: bulk AR clamp 32768/49152 + rank-invariant int8>dma_bf12>dma>exp12>bf16",
    )

    # H9
    apply_hunk(
        flan_py,
        old="""_WS_ALL_UNSEEDED_CACHE: dict[type, bool] = {}


def _ws_dist_stochastic_supports_all_unseeded(ws: object) -> bool:""",
        new="""_WS_ALL_UNSEEDED_CACHE: dict[type, bool] = {}
_WS_FAST_DELTA_CACHE: dict[type, bool] = {}


def _ws_dist_stochastic_supports_fast_delta(ws: object) -> bool:
    \"\"\"Detect whether `ws.dist_stochastic_mtp_sample` accepts `fast_delta`.\"\"\"
    if ws is None:
        return False
    ws_key = type(ws)
    cached = _WS_FAST_DELTA_CACHE.get(ws_key)
    if cached is not None:
        return cached
    fn = getattr(ws, "dist_stochastic_mtp_sample", None)
    if fn is None:
        _WS_FAST_DELTA_CACHE[ws_key] = False
        return False
    supported = False
    try:
        import inspect

        sig = inspect.signature(fn)
        if "fast_delta" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in sig.parameters.values()
        ):
            supported = True
    except (ValueError, TypeError):
        doc = getattr(fn, "__doc__", None) or ""
        supported = "fast_delta" in doc
    _WS_FAST_DELTA_CACHE[ws_key] = supported
    return supported


def _ws_dist_stochastic_supports_all_unseeded(ws: object) -> bool:""",
        marker="def _ws_dist_stochastic_supports_fast_delta(",
        desc="flan_ml5_1m: add _ws_dist_stochastic_supports_fast_delta helper",
    )

    # H10
    apply_hunk(
        flan_py,
        old="""    if all_unseeded:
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
    )""",
        new="""    fast_delta = os.environ.get("FLAN_ML5_TAIL_FAST_DELTA", "1") == "1"
    supports_fast_delta = _ws_dist_stochastic_supports_fast_delta(ws)

    if all_unseeded:
        if _ws_dist_stochastic_supports_all_unseeded(ws):
            if supports_fast_delta:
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
                            fast_delta=fast_delta,
                        )
                    )
                except TypeError:
                    _WS_FAST_DELTA_CACHE[type(ws)] = False
                    supports_fast_delta = False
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
                    _WS_ALL_UNSEEDED_CACHE[type(ws)] = False
        # Graceful backward-compatible fallback for older .so lacking `all_unseeded`:
        # force all-(-1) seeds so CUDA takes `unseeded_key` identically on both ranks.
        seeds_c = torch.full_like(seeds_c, -1)

    if supports_fast_delta:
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
                    fast_delta=fast_delta,
                )
            )
        except TypeError:
            _WS_FAST_DELTA_CACHE[type(ws)] = False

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
    )""",
        marker='os.environ.get("FLAN_ML5_TAIL_FAST_DELTA", "1")',
        desc="flan_ml5_1m: wire FLAN_ML5_TAIL_FAST_DELTA into dist_stochastic_mtp_sample",
    )

    # =========================================================================
    # Target 2: models/mistral/mistral_large5/nvidia/sparse_mqa_triton.py (2)
    # =========================================================================
    smqa_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/sparse_mqa_triton.py"
    )
    touched.append(smqa_py)

    # H11
    apply_hunk(
        smqa_py,
        old="""from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
    _compute_nvfp4_tile,
    _gather_mqa_nvfp4_rows_kernel,
    use_nvfp4_kv,
)""",
        new="""from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
    NVFP4_ROW_BYTES,
    _compute_nvfp4_tile,
    _gather_mqa_nvfp4_rows_kernel,
    _get_sparse_mqa_nvfp4_ext,
    sparse_mqa_nvfp4_cuda_splits,
    use_nvfp4_kv,
    use_sparse_mqa_nvfp4_cuda,
)""",
        marker="use_sparse_mqa_nvfp4_cuda,",
        desc="sparse_mqa_triton: import native SM120 NVFP4 CUDA helpers",
    )

    # H12
    apply_hunk(
        smqa_py,
        old="""def triton_sparse_mqa_fp8_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    \"\"\"Triton FP8 (`fp8_ds_mla`) sparse MQA attention (528-byte rows).\"\"\"
    return _run_sparse_mqa(
        q,
        kv,
        indices,
        sm_scale,
        attn_sink,
        topk_length,
        out,
        num_splits,
        is_fp8=True,
    )""",
        new="""def triton_sparse_mqa_fp8_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    \"\"\"Triton FP8 (`fp8_ds_mla`) or SM120 CUDA NVFP4 (288-byte) sparse MQA attention.\"\"\"
    if (
        _USE_NVFP4_KV
        and use_sparse_mqa_nvfp4_cuda()
        and attn_sink is None
        and q.is_cuda
        and q.dtype == torch.bfloat16
        and q.ndim == 3
        and q.shape[2] == _HEAD_DIM
        and 1 <= q.shape[1] <= _MAX_NUM_HEADS
        and q.stride(-1) == 1
        and kv.is_cuda
        and kv.device == q.device
        and kv.dtype == torch.uint8
        and kv.ndim == 3
        and kv.shape[1] == 1
        and kv.shape[2] == NVFP4_ROW_BYTES
        and kv.stride(-1) == 1
        and (kv.data_ptr() & 15) == 0
        and (kv.stride(0) & 15) == 0
        and indices.is_cuda
        and indices.device == q.device
        and indices.dtype == torch.int32
        and indices.ndim == 3
        and indices.shape[0] == q.shape[0]
        and indices.shape[1] == 1
        and indices.stride(-1) == 1
        and (
            topk_length is None
            or (
                topk_length.is_cuda
                and topk_length.device == q.device
                and topk_length.dtype == torch.int32
                and topk_length.ndim == 1
                and topk_length.shape[0] == q.shape[0]
                and topk_length.is_contiguous()
            )
        )
        and (
            out is None
            or (
                out.is_cuda
                and out.device == q.device
                and out.dtype == torch.bfloat16
                and out.shape == q.shape
                and out.stride(-1) == 1
            )
        )
    ):
        ext = _get_sparse_mqa_nvfp4_ext()
        if ext is not None:
            s_q, h_q, _ = q.shape
            if out is None:
                out = torch.empty(
                    (s_q, h_q, _HEAD_DIM), dtype=q.dtype, device=q.device
                )
            max_logits = torch.empty((s_q, h_q), dtype=torch.float32, device=q.device)
            lse = torch.empty((s_q, h_q), dtype=torch.float32, device=q.device)
            if s_q > 0:
                _splits = (
                    int(num_splits)
                    if (num_splits is not None and num_splits > 0)
                    else sparse_mqa_nvfp4_cuda_splits()
                )
                ext.sparse_mqa_nvfp4_fwd(
                    q,
                    kv,
                    indices,
                    float(sm_scale),
                    topk_length,
                    out,
                    lse,
                    _splits,
                )
            return out, max_logits, lse
    return _run_sparse_mqa(
        q,
        kv,
        indices,
        sm_scale,
        attn_sink,
        topk_length,
        out,
        num_splits,
        is_fp8=True,
    )""",
        marker="ext.sparse_mqa_nvfp4_fwd(",
        desc="sparse_mqa_triton: dispatch NVFP4 sparse MQA to SM120 CUDA ext",
    )

    # =========================================================================
    # Target 3: distributed/device_communicators/cuda_communicator.py (1 hunk)
    # =========================================================================
    comm_py = _resolve_vllm_file(
        vllm_root, "distributed/device_communicators/cuda_communicator.py"
    )
    touched.append(comm_py)

    # H13
    apply_hunk(
        comm_py,
        old="""            _prefer_elems = int(
                os.environ.get("FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI_ELEMS", "147456")
            )""",
        new="""            _prefer_elems = int(
                os.environ.get("FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI_ELEMS", "49152")
            )""",
        marker='os.environ.get("FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI_ELEMS", "49152")',
        desc="cuda_communicator: lower FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI_ELEMS default to 49152",
    )

    # =========================================================================
    # Target 4: models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py (2)
    # =========================================================================
    mre_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py"
    )
    touched.append(mre_py)

    # H14
    apply_hunk(
        mre_py,
        old="""        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            FlanOnlineMxfp8LinearMethod,
            use_online_mxfp8_gdp,
            use_online_mxfp8_lm_head,
            use_online_mxfp8_trunk,
            use_online_mxfp8_vision,
        )""",
        new="""        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            FlanBf12CsrLMHeadMethod,
            FlanOnlineMxfp8LinearMethod,
            use_bf12_lm_head,
            use_online_mxfp8_gdp,
            use_online_mxfp8_lm_head,
            use_online_mxfp8_trunk,
            use_online_mxfp8_vision,
        )""",
        marker="use_bf12_lm_head,",
        desc="mxfp4_routed_experts: import FlanBf12CsrLMHeadMethod and use_bf12_lm_head",
    )

    # H15
    apply_hunk(
        mre_py,
        old="""        if isinstance(layer, ParallelLMHead):
            if use_online_mxfp8_lm_head():
                return FlanOnlineMxfp8LinearMethod()
            return UnquantizedLinearMethod()""",
        new="""        if isinstance(layer, ParallelLMHead):
            if use_online_mxfp8_lm_head():
                return FlanOnlineMxfp8LinearMethod()
            elif use_bf12_lm_head():
                return FlanBf12CsrLMHeadMethod()
            return UnquantizedLinearMethod()""",
        marker="elif use_bf12_lm_head():",
        desc="mxfp4_routed_experts: dispatch ParallelLMHead to FlanBf12CsrLMHeadMethod",
    )

    # =========================================================================
    # Target 5: model_executor/model_loader/reload/direct.py (1 hunk)
    # =========================================================================
    direct_py = _resolve_vllm_file(
        vllm_root, "model_executor/model_loader/reload/direct.py"
    )
    touched.append(direct_py)

    # H16
    apply_hunk(
        direct_py,
        old="""        or _os.environ.get("FLAN_ML5_ONLINE_MXFP8_LM_HEAD", "0") == "1"
    ):""",
        new="""        or _os.environ.get("FLAN_ML5_ONLINE_MXFP8_LM_HEAD", "0") == "1"
        or _os.environ.get("FLAN_ML5_BF12_LM_HEAD", "1") == "1"
    ):""",
        marker='FLAN_ML5_BF12_LM_HEAD',
        desc="direct: include FLAN_ML5_BF12_LM_HEAD in layerwise reload guard",
    )

    # =========================================================================
    # Target 6: model_executor/layers/logits_processor.py (1 hunk)
    # =========================================================================
    lp_py = _resolve_vllm_file(
        vllm_root, "model_executor/layers/logits_processor.py"
    )
    touched.append(lp_py)

    # H17
    apply_hunk(
        lp_py,
        old="""        if (
            self.head_dtype is None
            or self.head_dtype == hidden_states.dtype
            or type(lm_head.quant_method).__name__ == "FlanOnlineMxfp8LinearMethod"
        ):""",
        new="""        if type(lm_head.quant_method).__name__ == "FlanBf12CsrLMHeadMethod":
            return lm_head.quant_method.apply(
                lm_head,
                hidden_states,
                bias=embedding_bias,
                out_dtype=self.head_dtype,
            )
        if (
            self.head_dtype is None
            or self.head_dtype == hidden_states.dtype
            or type(lm_head.quant_method).__name__ == "FlanOnlineMxfp8LinearMethod"
        ):""",
        marker='type(lm_head.quant_method).__name__ == "FlanBf12CsrLMHeadMethod"',
        desc="logits_processor: dispatch FlanBf12CsrLMHeadMethod with out_dtype=self.head_dtype",
    )

    # =========================================================================
    # Target 7: models/mistral/mistral_large5/nvidia/mtp.py (3 hunks)
    # =========================================================================
    mtp_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/mtp.py"
    )
    touched.append(mtp_py)

    # H18
    apply_hunk(
        mtp_py,
        old="""        lm_head = self.lm_head
        weight = getattr(lm_head, "weight", None)
        if weight is None or getattr(lm_head, "bias", None) is not None:
            logger.warning_once(
                "FLAN MTP draft shortlist skipped: lm_head lacks plain weight or has bias."
            )
            return

        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            _certify_mxfp8_scales_safe,
            build_draft_shortlist_ids,
        )

        vocab_size = self.logits_processor.org_vocab_size
        mode = os.getenv("FLAN_ML5_MTP_DRAFT_SHORTLIST_MODE", "latin").strip().lower()
        model_path: str | None = None
        for attr in ("tokenizer", "model"):
            cand = getattr(vllm_config.model_config, attr, None)
            if isinstance(cand, str) and os.path.isfile(os.path.join(cand, "tekken.json")):
                model_path = cand
                break
        if mode == "latin" and model_path is None and not shortlist_file:
            logger.info_once(
                "FLAN MTP draft shortlist: tekken.json not found; falling back to prefix mode."
            )
            mode = "prefix"

        ids_list = build_draft_shortlist_ids(
            vocab_size=vocab_size,
            shortlist_v=shortlist_v,
            model_path=model_path,
            mode=mode,
            shortlist_file=shortlist_file or None,
        )
        tp_size = lm_head.tp_size
        tp_rank = lm_head.tp_rank
        usable = (len(ids_list) // tp_size) * tp_size
        if usable <= 0:
            return
        ids_list = ids_list[:usable]
        v_local = usable // tp_size
        hidden_size = weight.shape[1]
        device = weight.device
        dtype = weight.dtype""",
        new="""        lm_head = self.lm_head
        is_bf12 = hasattr(lm_head, "_flan_bf12_packed")
        weight = getattr(lm_head, "weight", None)
        if (
            (not is_bf12 and (weight is None or weight.numel() == 0))
            or getattr(lm_head, "bias", None) is not None
        ):
            logger.warning_once(
                "FLAN MTP draft shortlist skipped: lm_head lacks plain weight or has bias."
            )
            return

        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            _certify_mxfp8_scales_safe,
            build_draft_shortlist_ids,
        )

        vocab_size = self.logits_processor.org_vocab_size
        mode = os.getenv("FLAN_ML5_MTP_DRAFT_SHORTLIST_MODE", "latin").strip().lower()
        model_path: str | None = None
        for attr in ("tokenizer", "model"):
            cand = getattr(vllm_config.model_config, attr, None)
            if isinstance(cand, str) and os.path.isfile(os.path.join(cand, "tekken.json")):
                model_path = cand
                break
        if mode == "latin" and model_path is None and not shortlist_file:
            logger.info_once(
                "FLAN MTP draft shortlist: tekken.json not found; falling back to prefix mode."
            )
            mode = "prefix"

        ids_list = build_draft_shortlist_ids(
            vocab_size=vocab_size,
            shortlist_v=shortlist_v,
            model_path=model_path,
            mode=mode,
            shortlist_file=shortlist_file or None,
        )
        tp_size = lm_head.tp_size
        tp_rank = lm_head.tp_rank
        usable = (len(ids_list) // tp_size) * tp_size
        if usable <= 0:
            return
        ids_list = ids_list[:usable]
        v_local = usable // tp_size
        if is_bf12:
            hidden_size = int(lm_head._flan_bf12_k)
            device = lm_head._flan_bf12_device
            dtype = torch.bfloat16
        else:
            hidden_size = weight.shape[1]
            device = weight.device
            dtype = weight.dtype""",
        marker='is_bf12 = hasattr(lm_head, "_flan_bf12_packed")',
        desc="mtp: support BF12+CSR lm_head metadata in post_share_weights",
    )

    # H19
    apply_hunk(
        mtp_py,
        old="""    def _gather_shortlist_local_weight(
        self, ids_all: torch.Tensor
    ) -> torch.Tensor:
        lm_head = self.lm_head
        weight = lm_head.weight
        tp_size = lm_head.tp_size
        tp_rank = lm_head.tp_rank
        v_local = self._flan_shortlist_v_valid
        hidden_size = weight.shape[1]
        device = weight.device
        dtype = weight.dtype
        vocab_start = lm_head.shard_indices.org_vocab_start_index
        vocab_end = lm_head.shard_indices.org_vocab_end_index

        local_weight = torch.empty((v_local, hidden_size), dtype=dtype, device=device)
        chunk_rows = 4096
        for dst_r in range(tp_size):
            dst_ids = ids_all[dst_r * v_local : (dst_r + 1) * v_local]
            for c0 in range(0, v_local, chunk_rows):
                c1 = min(c0 + chunk_rows, v_local)
                sub_ids = dst_ids[c0:c1]
                buf = torch.zeros(
                    (c1 - c0, hidden_size), dtype=dtype, device=device
                )
                owned = (sub_ids >= vocab_start) & (sub_ids < vocab_end)
                if owned.any():
                    buf[owned] = weight[sub_ids[owned] - vocab_start]
                if tp_size > 1:
                    buf = tensor_model_parallel_all_reduce(buf)
                if tp_rank == dst_r:
                    local_weight[c0:c1].copy_(buf)
        return local_weight""",
        new="""    def _gather_shortlist_local_weight(
        self, ids_all: torch.Tensor
    ) -> torch.Tensor:
        lm_head = self.lm_head
        unpacked_bf12 = None
        weight = None
        try:
            if hasattr(lm_head, "_flan_bf12_packed"):
                from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                    _get_bf12_csr_lm_head_ext,
                )

                ext = _get_bf12_csr_lm_head_ext()
                if ext is None:
                    raise RuntimeError(
                        "MTP shortlist gather failed: _flan_bf12_csr_lm_head_C unavailable"
                    )
                bf12_dev = lm_head._flan_bf12_device
                unpacked_bf12 = ext.unpack_bf12_csr(
                    lm_head._flan_bf12_packed,
                    lm_head._flan_bf12_csr_row_ptr,
                    lm_head._flan_bf12_csr_col_val,
                    lm_head._flan_bf12_exp_lut_cpu.to(bf12_dev),
                    int(lm_head._flan_bf12_n),
                    int(lm_head._flan_bf12_k),
                )
                weight = unpacked_bf12
            else:
                weight = lm_head.weight
            tp_size = lm_head.tp_size
            tp_rank = lm_head.tp_rank
            v_local = self._flan_shortlist_v_valid
            hidden_size = weight.shape[1]
            device = weight.device
            dtype = weight.dtype
            vocab_start = lm_head.shard_indices.org_vocab_start_index
            vocab_end = lm_head.shard_indices.org_vocab_end_index

            local_weight = torch.empty(
                (v_local, hidden_size), dtype=dtype, device=device
            )
            chunk_rows = 4096
            for dst_r in range(tp_size):
                dst_ids = ids_all[dst_r * v_local : (dst_r + 1) * v_local]
                for c0 in range(0, v_local, chunk_rows):
                    c1 = min(c0 + chunk_rows, v_local)
                    sub_ids = dst_ids[c0:c1]
                    buf = torch.zeros(
                        (c1 - c0, hidden_size), dtype=dtype, device=device
                    )
                    owned = (sub_ids >= vocab_start) & (sub_ids < vocab_end)
                    if owned.any():
                        buf[owned] = weight[sub_ids[owned] - vocab_start]
                    if tp_size > 1:
                        buf = tensor_model_parallel_all_reduce(buf)
                    if tp_rank == dst_r:
                        local_weight[c0:c1].copy_(buf)
            return local_weight
        finally:
            if unpacked_bf12 is not None:
                del weight
                del unpacked_bf12
                torch.cuda.empty_cache()""",
        marker="ext.unpack_bf12_csr(",
        desc="mtp: temporarily unpack BF12+CSR lm_head in _gather_shortlist_local_weight",
    )

    # H20
    apply_hunk(
        mtp_py,
        old="""        lm_head = getattr(self, "lm_head", None)
        weight = getattr(lm_head, "weight", None) if lm_head is not None else None
        if weight is None or weight.numel() == 0:
            raise RuntimeError(
                "MTP shortlist refresh failed: missing target lm_head.weight"
            )
        if (
            self._flan_shortlist_w_mxfp8 is None
            and self._flan_shortlist_weight is None
        ):
            raise RuntimeError(
                "MTP shortlist refresh failed: no target shortlist weight buffer"
            )
        device = weight.device
        tp_rank = lm_head.tp_rank
        v_local = self._flan_shortlist_v_valid
        ids_all = ids_all_cpu.to(device=device, non_blocking=True)
        local_ids = ids_all[tp_rank * v_local : (tp_rank + 1) * v_local]
        if self._flan_shortlist_ids.shape != local_ids.shape:
            raise RuntimeError(
                "MTP shortlist refresh failed: _flan_shortlist_ids shape mismatch "
                f"{tuple(self._flan_shortlist_ids.shape)} vs {tuple(local_ids.shape)}"
            )
        self._flan_shortlist_ids.copy_(local_ids)

        if weight.dtype == torch.float8_e4m3fn and hasattr(lm_head, "_flan_ws_linear"):""",
        new="""        lm_head = getattr(self, "lm_head", None)
        is_bf12 = lm_head is not None and hasattr(lm_head, "_flan_bf12_packed")
        weight = getattr(lm_head, "weight", None) if lm_head is not None else None
        if not is_bf12 and (weight is None or weight.numel() == 0):
            raise RuntimeError(
                "MTP shortlist refresh failed: missing target lm_head.weight"
            )
        if (
            self._flan_shortlist_w_mxfp8 is None
            and self._flan_shortlist_weight is None
        ):
            raise RuntimeError(
                "MTP shortlist refresh failed: no target shortlist weight buffer"
            )
        device = lm_head._flan_bf12_device if is_bf12 else weight.device
        tp_rank = lm_head.tp_rank
        v_local = self._flan_shortlist_v_valid
        ids_all = ids_all_cpu.to(device=device, non_blocking=True)
        local_ids = ids_all[tp_rank * v_local : (tp_rank + 1) * v_local]
        if self._flan_shortlist_ids.shape != local_ids.shape:
            raise RuntimeError(
                "MTP shortlist refresh failed: _flan_shortlist_ids shape mismatch "
                f"{tuple(self._flan_shortlist_ids.shape)} vs {tuple(local_ids.shape)}"
            )
        self._flan_shortlist_ids.copy_(local_ids)

        if (
            not is_bf12
            and weight.dtype == torch.float8_e4m3fn
            and hasattr(lm_head, "_flan_ws_linear")
        ):""",
        marker='is_bf12 = lm_head is not None and hasattr(lm_head, "_flan_bf12_packed")',
        desc="mtp: support BF12+CSR lm_head in refresh_derived_weights",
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
