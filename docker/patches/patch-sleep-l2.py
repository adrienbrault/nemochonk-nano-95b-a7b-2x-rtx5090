#!/usr/bin/env python3
"""vLLM Level 2 sleep/wake patch on top of nemochonk-vllm:r5-waveb2.

Idempotent patch script enabling fast, pointer-preserving vLLM Level 2 sleep/wake
(`~0.4s` sleep -> ~2 GiB/card residual VRAM for Pearl mining coexistence,
`~10-15s` reload wake instead of ~55-69s cold boot) for Mistral 5 NemoChonk-Nano
(95B-A7B, TP=2, FITQ 2.0 + online MXFP8 + CPU UVA embeddings + MTP=3 + NVFP4 KV):

1. `flan_ml5_1m.py`:
   - Mark `FlanFitq2MoEMethod`, `FlanFitqMoEMethod`, `FlanOnlineMxfp8LinearMethod`,
     and `FlanCpuUvaEmbeddingMethod` with `_flan_requires_layerwise_reload = True`.
   - `FlanFitq2MoEMethod` & `FlanFitqMoEMethod`: split shard read and tensor install
     so reload copies all 12 (or 8) GPU tensors IN-PLACE (`copy_`) at their exact
     original CUDA virtual addresses (preserving captured CUDA graphs), plus a
     bounded-RAM parallel `reload_flan_fitq_modules()` helper.
   - `FlanOnlineMxfp8LinearMethod`: guard against double-quantization and reuse
     `self.kernel` across reloads.
   - `FlanCpuUvaEmbeddingMethod`: preserve `layer._flan_cpu_weight` pinned host UVA
     pointer across reloads (copy IN-PLACE if a new checkpoint is loaded, skip GPU
     materialization altogether on same-checkpoint Level 2 wake).
2. `flashinfer.py` (`FlashInferCutlassMxfp8LinearKernel`):
   - Copy `layer._flan_ws_linear` IN-PLACE (`copy_`) on reload when an existing
     compatible tensor is present, preserving its CUDA-graph virtual address.
3. `model.py` (`prepare_ml5_weights`):
   - During same-checkpoint Level 2 wake (`is_same_checkpoint_reload()`), skip
     yielding `embed_tokens.weight` when `FlanCpuUvaEmbeddingMethod._flan_cpu_weight`
     is already intact in pinned host RAM (0.75 GiB GPU alloc + H2D/D2H saved).
4. `mtp.py` (`MistralLarge5MTP`):
   - Save a tiny CPU copy of `_flan_shortlist_ids` and implement
     `refresh_derived_weights()` to repopulate `_flan_shortlist_ids` and
     `_flan_shortlist_weight` / `_flan_shortlist_w_mxfp8` + scales IN-PLACE
     from the freshly reloaded `target.lm_head.weight`.
   - Track `_flan_loaded_in_reload` / `_flan_shortlist_refreshed` for deterministic
     MTP reload verification.
5. `model_loader/reload/direct.py`:
   - Refuse direct reload (route to `layerwise` reload from boot, guaranteeing
     `record_metadata_for_reloading`) when Flan ML5 online MXFP8 / FITQ2 / CPU UVA
     embed is active (direct reload cannot view FP8/0-byte storage back as BF16).
6. `v1/worker/gpu_worker.py`:
   - Extend `_discardable_parameters()` to include Flan ML5 non-Parameter CUDA
     tensors (`_fitq2_*`, `_fitq_*`, `_flan_ws_linear`, `_flan_shortlist_*`) so
     `CuMemAllocator.sleep(level=2)` discards their CuMem segments instead of
     offloading ~15.5 GiB/card to host RAM.
   - Clear `_PREFILL_W_SCRATCH` in `Worker.sleep()`.
   - Extend `Worker.reload_weights()` to set `same_checkpoint_reload`, reload all
     target + MTP FITQ2/FITQ1 shards in-place, ensure MTP checkpoint weights and
     shortlist refresh ran, and call `gc.collect(); torch.accelerator.empty_cache()`
     before `/wake_up?tags=kv_cache`.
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


def patch_all(vllm_root: Path) -> None:
    ml5_dir = vllm_root / "models/mistral/mistral_large5/nvidia"

    # =========================================================================
    # 1. flan_ml5_1m.py: pointer-preserving FITQ2/FITQ1, online MXFP8, CPU UVA
    #    embedding reload + bounded-RAM parallel FITQ shard reloader
    # =========================================================================
    flan_py = ml5_dir / "flan_ml5_1m.py"

    apply_hunk(
        flan_py,
        old="""_PREFILL_W_SCRATCH: dict[int, torch.Tensor] = {}
_VRAM_CAP_SET: set[int] = set()""",
        new="""from contextlib import contextmanager as _contextmanager
from contextvars import ContextVar as _ContextVar

_PREFILL_W_SCRATCH: dict[int, torch.Tensor] = {}
_VRAM_CAP_SET: set[int] = set()
_SAME_CHECKPOINT_RELOAD: _ContextVar[bool] = _ContextVar(
    "flan_ml5_same_checkpoint_reload", default=False
)

_FITQ2_TENSOR_ATTRS = (
    "_fitq2_w1_pool",
    "_fitq2_w1_offsets",
    "_fitq2_w1_codes",
    "_fitq2_w1_srow_u",
    "_fitq2_w1_suh",
    "_fitq2_w1_svh",
    "_fitq2_w2_pool",
    "_fitq2_w2_offsets",
    "_fitq2_w2_codes",
    "_fitq2_w2_srow_u",
    "_fitq2_w2_suh",
    "_fitq2_w2_svh",
)

_FITQ1_TENSOR_ATTRS = (
    "_fitq_w1_trellis",
    "_fitq_w1_srow",
    "_fitq_w1_suh",
    "_fitq_w1_svh",
    "_fitq_w2_trellis",
    "_fitq_w2_srow",
    "_fitq_w2_suh",
    "_fitq_w2_svh",
)

FLAN_DISCARDABLE_TENSOR_ATTRS = (
    *_FITQ2_TENSOR_ATTRS,
    *_FITQ1_TENSOR_ATTRS,
    "_flan_ws_linear",
    "_flan_shortlist_ids",
    "_flan_shortlist_weight",
    "_flan_shortlist_w_mxfp8",
    "_flan_shortlist_s_linear",
    "_flan_shortlist_s_swizzled",
)


@_contextmanager
def same_checkpoint_reload(enabled: bool = True):
    \"\"\"Mark a Level 2 wake reload of the same checkpoint (CPU UVA embed_tokens
    stays intact in pinned host RAM and need not be re-materialized on GPU).\"\"\"
    token = _SAME_CHECKPOINT_RELOAD.set(bool(enabled))
    try:
        yield
    finally:
        _SAME_CHECKPOINT_RELOAD.reset(token)


def is_same_checkpoint_reload() -> bool:
    return _SAME_CHECKPOINT_RELOAD.get()


def _assign_or_copy_gpu(
    layer: torch.nn.Module,
    attr: str,
    cpu_tensor: torch.Tensor,
    dev: torch.device,
    *,
    require_inplace: bool = False,
) -> None:
    existing = getattr(layer, attr, None)
    if (
        isinstance(existing, torch.Tensor)
        and existing.device == dev
        and existing.shape == cpu_tensor.shape
        and existing.dtype == cpu_tensor.dtype
        and existing.is_contiguous()
    ):
        existing.copy_(cpu_tensor, non_blocking=True)
        return
    if require_inplace:
        raise RuntimeError(
            f"Level 2 reload expected existing contiguous CUDA tensor for {attr} "
            f"with shape={tuple(cpu_tensor.shape)} dtype={cpu_tensor.dtype} on {dev}, "
            f"got {type(existing).__name__}"
        )
    setattr(layer, attr, cpu_tensor.contiguous().to(dev))""",
        marker="FLAN_DISCARDABLE_TENSOR_ATTRS = (",
        desc="flan_ml5_1m: add sleep/reload helpers and discardable attr list",
    )

    apply_hunk(
        flan_py,
        old='''class FlanFitq2MoEMethod(FusedMoEMethodBase):
    """Serve Mistral 5 non-gated routed experts (incl. MTP L40) from FITQ 2.0 mixed-code shards on SM120."""

    @property
    def experts_cls(self) -> type:
        return type(self)

    @property
    def is_monolithic(self) -> bool:
        return False''',
        new='''class FlanFitq2MoEMethod(FusedMoEMethodBase):
    """Serve Mistral 5 non-gated routed experts (incl. MTP L40) from FITQ 2.0 mixed-code shards on SM120."""

    _flan_requires_layerwise_reload = True

    @property
    def experts_cls(self) -> type:
        return type(self)

    @property
    def is_monolithic(self) -> bool:
        return False''',
        marker="class FlanFitq2MoEMethod(FusedMoEMethodBase):\n"
        '    """Serve Mistral 5 non-gated routed experts (incl. MTP L40) from FITQ 2.0 mixed-code shards on SM120."""\n\n'
        "    _flan_requires_layerwise_reload = True",
        desc="flan_ml5_1m: tag FlanFitq2MoEMethod for layerwise reload",
    )

    apply_hunk(
        flan_py,
        old="""    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from safetensors import safe_open

        dev = torch.device("cuda", torch.cuda.current_device())
        dev_idx = dev.index or 0
        if dev_idx not in _VRAM_CAP_SET:
            _VRAM_CAP_SET.add(dev_idx)
            cap = float(os.environ.get("FLAN_ML5_VRAM_CAP_FRAC", "0.935"))
            if 0.5 < cap < 1.0:
                torch.cuda.set_per_process_memory_fraction(cap, dev_idx)
        tp_rank = self.moe.tp_rank
        tp_size = self.moe.tp_size
        assert tp_size == 2, f"FlanFitq2MoEMethod expects TP=2 pre-packed shards, got TP={tp_size}"

        with safe_open(self.shard_path, framework="pt", device="cpu") as f:
            n_full = f.get_slice("w1_srow_u").get_shape()[1]
            i_local = n_full // tp_size
            n0 = tp_rank * i_local
            n1 = n0 + i_local

            layer._fitq2_w1_pool = f.get_tensor(f"w1_tp{tp_rank}_pool").contiguous().to(dev)
            layer._fitq2_w1_offsets = f.get_tensor("w1_tp_offsets").contiguous().to(dev)
            layer._fitq2_w1_codes = f.get_tensor("w1_code").contiguous().to(dev)
            layer._fitq2_w1_srow_u = f.get_slice("w1_srow_u")[:, n0:n1].contiguous().to(dev)
            layer._fitq2_w1_suh = f.get_tensor("w1_suh").contiguous().to(dev)
            layer._fitq2_w1_svh = f.get_slice("w1_svh")[:, n0:n1].contiguous().to(dev)

            layer._fitq2_w2_pool = f.get_tensor(f"w2_tp{tp_rank}_pool").contiguous().to(dev)
            layer._fitq2_w2_offsets = f.get_tensor("w2_tp_offsets").contiguous().to(dev)
            layer._fitq2_w2_codes = f.get_tensor("w2_code").contiguous().to(dev)
            layer._fitq2_w2_srow_u = f.get_tensor("w2_srow_u").contiguous().to(dev)
            layer._fitq2_w2_suh = f.get_slice("w2_suh")[:, n0:n1].contiguous().to(dev)
            layer._fitq2_w2_svh = f.get_tensor("w2_svh").contiguous().to(dev)""",
        new="""    def _read_shard_cpu(self) -> tuple[dict[str, object], dict[str, torch.Tensor]]:
        from safetensors import safe_open

        tp_rank = self.moe.tp_rank
        tp_size = self.moe.tp_size
        assert tp_size == 2, f"FlanFitq2MoEMethod expects TP=2 pre-packed shards, got TP={tp_size}"

        with safe_open(self.shard_path, framework="pt", device="cpu") as f:
            n_full = f.get_slice("w1_srow_u").get_shape()[1]
            i_local = n_full // tp_size
            n0 = tp_rank * i_local
            n1 = n0 + i_local
            tensors = {
                "_fitq2_w1_pool": f.get_tensor(f"w1_tp{tp_rank}_pool").contiguous(),
                "_fitq2_w1_offsets": f.get_tensor("w1_tp_offsets").contiguous(),
                "_fitq2_w1_codes": f.get_tensor("w1_code").contiguous(),
                "_fitq2_w1_srow_u": f.get_slice("w1_srow_u")[:, n0:n1].contiguous(),
                "_fitq2_w1_suh": f.get_tensor("w1_suh").contiguous(),
                "_fitq2_w1_svh": f.get_slice("w1_svh")[:, n0:n1].contiguous(),
                "_fitq2_w2_pool": f.get_tensor(f"w2_tp{tp_rank}_pool").contiguous(),
                "_fitq2_w2_offsets": f.get_tensor("w2_tp_offsets").contiguous(),
                "_fitq2_w2_codes": f.get_tensor("w2_code").contiguous(),
                "_fitq2_w2_srow_u": f.get_tensor("w2_srow_u").contiguous(),
                "_fitq2_w2_suh": f.get_slice("w2_suh")[:, n0:n1].contiguous(),
                "_fitq2_w2_svh": f.get_tensor("w2_svh").contiguous(),
            }
        return {}, tensors

    def _install_shard_tensors(
        self,
        layer: torch.nn.Module,
        meta: dict[str, object],
        tensors: dict[str, torch.Tensor],
        dev: torch.device,
        *,
        require_inplace: bool = False,
    ) -> None:
        del meta
        for attr, cpu_t in tensors.items():
            _assign_or_copy_gpu(
                layer, attr, cpu_t, dev, require_inplace=require_inplace
            )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        dev = torch.device("cuda", torch.cuda.current_device())
        dev_idx = dev.index or 0
        if dev_idx not in _VRAM_CAP_SET:
            _VRAM_CAP_SET.add(dev_idx)
            cap = float(os.environ.get("FLAN_ML5_VRAM_CAP_FRAC", "0.935"))
            if 0.5 < cap < 1.0:
                torch.cuda.set_per_process_memory_fraction(cap, dev_idx)
        meta, tensors = self._read_shard_cpu()
        self._install_shard_tensors(layer, meta, tensors, dev, require_inplace=False)""",
        marker="def _install_shard_tensors(",
        desc="flan_ml5_1m: pointer-preserving in-place reload for FlanFitq2MoEMethod",
    )

    apply_hunk(
        flan_py,
        old='''class FlanFitqMoEMethod(FusedMoEMethodBase):
    """Serve Mistral 5 non-gated routed experts from FITQ 1.0 SyAv shards on SM120."""''',
        new='''class FlanFitqMoEMethod(FusedMoEMethodBase):
    """Serve Mistral 5 non-gated routed experts from FITQ 1.0 SyAv shards on SM120."""

    _flan_requires_layerwise_reload = True''',
        marker="class FlanFitqMoEMethod(FusedMoEMethodBase):\n"
        '    """Serve Mistral 5 non-gated routed experts from FITQ 1.0 SyAv shards on SM120."""\n\n'
        "    _flan_requires_layerwise_reload = True",
        desc="flan_ml5_1m: tag FlanFitqMoEMethod for layerwise reload",
    )

    apply_hunk(
        flan_py,
        old="""    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from safetensors import safe_open

        dev = torch.device("cuda", torch.cuda.current_device())
        dev_idx = dev.index or 0
        if dev_idx not in _VRAM_CAP_SET:
            _VRAM_CAP_SET.add(dev_idx)
            cap = float(os.environ.get("FLAN_ML5_VRAM_CAP_FRAC", "0.935"))
            if 0.5 < cap < 1.0:
                torch.cuda.set_per_process_memory_fraction(cap, dev_idx)
        tp_rank = self.moe.tp_rank
        tp_size = self.moe.tp_size

        with safe_open(self.shard_path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            layer._fitq_ks_w1 = int(meta["ks_w1"])
            layer._fitq_ks_w2 = int(meta["ks_w2"])
            layer._fitq_rot_in_w1 = int(meta["rot_in_w1"])
            layer._fitq_rot_in_w2 = int(meta["rot_in_w2"])
            layer._fitq_unit_w1 = float(meta["unit_w1"])
            layer._fitq_unit_w2 = float(meta["unit_w2"])

            n_full = f.get_slice("w1_srow").get_shape()[1]
            assert n_full % tp_size == 0
            i_local = n_full // tp_size
            assert i_local % 128 == 0
            n0 = tp_rank * i_local
            n1 = n0 + i_local
            tn0 = n0 // 16
            tn1 = n1 // 16

            layer._fitq_w1_trellis = (
                f.get_slice("w1_trellis")[:, tn0:tn1, :, :].contiguous().to(dev)
            )
            layer._fitq_w1_srow = (
                f.get_slice("w1_srow")[:, n0:n1].contiguous().to(dev)
            )
            layer._fitq_w1_suh = f.get_tensor("w1_suh").contiguous().to(dev)
            layer._fitq_w1_svh = (
                f.get_slice("w1_svh")[:, n0:n1].contiguous().to(dev)
            )

            layer._fitq_w2_trellis = (
                f.get_slice("w2_trellis")[:, :, tn0:tn1, :].contiguous().to(dev)
            )
            layer._fitq_w2_srow = f.get_tensor("w2_srow").contiguous().to(dev)
            layer._fitq_w2_suh = (
                f.get_slice("w2_suh")[:, n0:n1].contiguous().to(dev)
            )
            layer._fitq_w2_svh = f.get_tensor("w2_svh").contiguous().to(dev)""",
        new="""    def _read_shard_cpu(self) -> tuple[dict[str, object], dict[str, torch.Tensor]]:
        from safetensors import safe_open

        tp_rank = self.moe.tp_rank
        tp_size = self.moe.tp_size

        with safe_open(self.shard_path, framework="pt", device="cpu") as f:
            raw_meta = f.metadata() or {}
            meta: dict[str, object] = {
                "_fitq_ks_w1": int(raw_meta["ks_w1"]),
                "_fitq_ks_w2": int(raw_meta["ks_w2"]),
                "_fitq_rot_in_w1": int(raw_meta["rot_in_w1"]),
                "_fitq_rot_in_w2": int(raw_meta["rot_in_w2"]),
                "_fitq_unit_w1": float(raw_meta["unit_w1"]),
                "_fitq_unit_w2": float(raw_meta["unit_w2"]),
            }
            n_full = f.get_slice("w1_srow").get_shape()[1]
            assert n_full % tp_size == 0
            i_local = n_full // tp_size
            assert i_local % 128 == 0
            n0 = tp_rank * i_local
            n1 = n0 + i_local
            tn0 = n0 // 16
            tn1 = n1 // 16
            tensors = {
                "_fitq_w1_trellis": f.get_slice("w1_trellis")[:, tn0:tn1, :, :].contiguous(),
                "_fitq_w1_srow": f.get_slice("w1_srow")[:, n0:n1].contiguous(),
                "_fitq_w1_suh": f.get_tensor("w1_suh").contiguous(),
                "_fitq_w1_svh": f.get_slice("w1_svh")[:, n0:n1].contiguous(),
                "_fitq_w2_trellis": f.get_slice("w2_trellis")[:, :, tn0:tn1, :].contiguous(),
                "_fitq_w2_srow": f.get_tensor("w2_srow").contiguous(),
                "_fitq_w2_suh": f.get_slice("w2_suh")[:, n0:n1].contiguous(),
                "_fitq_w2_svh": f.get_tensor("w2_svh").contiguous(),
            }
        return meta, tensors

    def _install_shard_tensors(
        self,
        layer: torch.nn.Module,
        meta: dict[str, object],
        tensors: dict[str, torch.Tensor],
        dev: torch.device,
        *,
        require_inplace: bool = False,
    ) -> None:
        for k, v in meta.items():
            setattr(layer, k, v)
        for attr, cpu_t in tensors.items():
            _assign_or_copy_gpu(
                layer, attr, cpu_t, dev, require_inplace=require_inplace
            )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        dev = torch.device("cuda", torch.cuda.current_device())
        dev_idx = dev.index or 0
        if dev_idx not in _VRAM_CAP_SET:
            _VRAM_CAP_SET.add(dev_idx)
            cap = float(os.environ.get("FLAN_ML5_VRAM_CAP_FRAC", "0.935"))
            if 0.5 < cap < 1.0:
                torch.cuda.set_per_process_memory_fraction(cap, dev_idx)
        meta, tensors = self._read_shard_cpu()
        self._install_shard_tensors(layer, meta, tensors, dev, require_inplace=False)""",
        marker='"_fitq_w1_trellis": f.get_slice("w1_trellis")[:, tn0:tn1, :, :].contiguous(),',
        desc="flan_ml5_1m: pointer-preserving in-place reload for FlanFitqMoEMethod",
    )

    apply_hunk(
        flan_py,
        old='''class FlanOnlineMxfp8LinearMethod(UnquantizedLinearMethod):
    """Loads BF16 weights from stock Mistral checkpoint, then quantizes to MXFP8 on GPU."""

    def __init__(self) -> None:
        super().__init__()
        self.kernel = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from vllm.model_executor.kernels.linear import init_mxfp8_linear_kernel
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            mxfp8_e4m3_quantize,
        )
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kMxfp8Dynamic,
        )

        w = layer.weight.data
        w_q, w_s = mxfp8_e4m3_quantize(w.contiguous(), is_sf_swizzled_layout=False)
        del w
        layer._parameters["weight"] = Parameter(w_q, requires_grad=False)
        layer.register_parameter("weight_scale", Parameter(w_s, requires_grad=False))
        if not hasattr(layer, "output_size_per_partition"):
            layer.output_size_per_partition = w_q.shape[0]
        self.kernel = init_mxfp8_linear_kernel(
            weight_shape=(w_q.shape[0], w_q.shape[1]),
            activation_quant_key=kMxfp8Dynamic,
        )
        self.kernel.process_weights_after_loading(layer)
        from vllm.model_executor.layers.fusion.quant_activation import (
            expose_input_quant_key,
        )
        expose_input_quant_key(layer, self.kernel)''',
        alt_olds=(
            '''class FlanOnlineMxfp8LinearMethod(UnquantizedLinearMethod):
    """Loads BF16 weights from stock Mistral checkpoint, then quantizes to MXFP8 on GPU."""

    def __init__(self) -> None:
        super().__init__()
        self.kernel = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from vllm.model_executor.kernels.linear import init_mxfp8_linear_kernel
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            mxfp8_e4m3_quantize,
        )
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kMxfp8Dynamic,
        )

        w = layer.weight.data
        w_q, w_s = mxfp8_e4m3_quantize(w.contiguous(), is_sf_swizzled_layout=False)
        del w
        layer._parameters["weight"] = Parameter(w_q, requires_grad=False)
        layer.register_parameter("weight_scale", Parameter(w_s, requires_grad=False))
        if not hasattr(layer, "output_size_per_partition"):
            layer.output_size_per_partition = w_q.shape[0]
        self.kernel = init_mxfp8_linear_kernel(
            weight_shape=(w_q.shape[0], w_q.shape[1]),
            activation_quant_key=kMxfp8Dynamic,
        )
        self.kernel.process_weights_after_loading(layer)''',
        ),
        new='''class FlanOnlineMxfp8LinearMethod(UnquantizedLinearMethod):
    """Loads BF16 weights from stock Mistral checkpoint, then quantizes to MXFP8 on GPU."""

    _flan_requires_layerwise_reload = True

    def __init__(self) -> None:
        super().__init__()
        self.kernel = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from vllm.model_executor.kernels.linear import init_mxfp8_linear_kernel
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            mxfp8_e4m3_quantize,
        )
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kMxfp8Dynamic,
        )

        w = layer.weight.data
        if w.dtype == torch.float8_e4m3fn:
            raise RuntimeError(
                "FlanOnlineMxfp8LinearMethod.process_weights_after_loading received "
                "already-quantized FP8 weight; layerwise reload must restore BF16 first."
            )
        w_q, w_s = mxfp8_e4m3_quantize(w.contiguous(), is_sf_swizzled_layout=False)
        del w
        layer._parameters["weight"] = Parameter(w_q, requires_grad=False)
        layer.register_parameter("weight_scale", Parameter(w_s, requires_grad=False))
        if not hasattr(layer, "output_size_per_partition"):
            layer.output_size_per_partition = w_q.shape[0]
        if self.kernel is None:
            self.kernel = init_mxfp8_linear_kernel(
                weight_shape=(w_q.shape[0], w_q.shape[1]),
                activation_quant_key=kMxfp8Dynamic,
            )
        self.kernel.process_weights_after_loading(layer)
        from vllm.model_executor.layers.fusion.quant_activation import (
            expose_input_quant_key,
        )
        expose_input_quant_key(layer, self.kernel)''',
        marker="FlanOnlineMxfp8LinearMethod.process_weights_after_loading received ",
        desc="flan_ml5_1m: reload-safe FlanOnlineMxfp8LinearMethod (guard + kernel reuse)",
    )

    apply_hunk(
        flan_py,
        old='''class FlanCpuUvaEmbeddingMethod(UnquantizedEmbeddingMethod):
    """Moves embed_tokens shard to pinned host RAM and gathers via CUDA UVA."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w = layer.weight.data
        cpu_w = torch.empty(w.shape, dtype=w.dtype, device="cpu", pin_memory=True)
        cpu_w.copy_(w)
        layer._flan_cpu_weight = cpu_w
        layer._flan_embed_dim = w.shape[1]
        layer._flan_embed_dtype = w.dtype
        layer.use_fused_embedding = False
        dev = w.device
        dt = w.dtype
        del w
        # Free the GPU weight shard immediately (bypass replace_parameter which keeps old storage!)
        layer._parameters["weight"] = Parameter(
            torch.empty((0,), dtype=dt, device=dev), requires_grad=False
        )
        torch.cuda.empty_cache()''',
        new='''class FlanCpuUvaEmbeddingMethod(UnquantizedEmbeddingMethod):
    """Moves embed_tokens shard to pinned host RAM and gathers via CUDA UVA."""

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
        torch.cuda.empty_cache()''',
        marker="Preserve the exact pinned host UVA pointer captured by CUDA graphs.",
        desc="flan_ml5_1m: pointer-preserving FlanCpuUvaEmbeddingMethod reload",
    )

    reloader_helper = '''

# ---------------------------------------------------------------------------
# 5. Bounded-RAM parallel in-place FITQ2 / FITQ1 shard reloader (Level 2 wake)
# ---------------------------------------------------------------------------
@torch.no_grad()
def reload_flan_fitq_modules(
    root: torch.nn.Module,
    max_workers: int | None = None,
) -> int:
    """Reload all FlanFitq2MoEMethod / FlanFitqMoEMethod layers under `root`
    IN-PLACE into their existing CUDA-graph virtual addresses.

    Uses a bounded sliding window of worker threads to overlap NVMe safetensors
    reads with H2D copies while capping transient host RAM at ~1 GiB/rank.
    """
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    targets: list[tuple[torch.nn.Module, FlanFitq2MoEMethod | FlanFitqMoEMethod]] = []
    seen: set[int] = set()
    for module in root.modules():
        if id(module) in seen:
            continue
        qm = getattr(module, "quant_method", None)
        if isinstance(qm, (FlanFitq2MoEMethod, FlanFitqMoEMethod)):
            seen.add(id(module))
            targets.append((module, qm))

    if not targets:
        return 0

    if max_workers is None:
        max_workers = max(1, int(os.environ.get("FLAN_ML5_FITQ_RELOAD_WORKERS", "2")))
    dev = torch.device("cuda", torch.cuda.current_device())

    if max_workers == 1 or len(targets) == 1:
        for layer, qm in targets:
            meta, tensors = qm._read_shard_cpu()
            qm._install_shard_tensors(layer, meta, tensors, dev, require_inplace=True)
            del tensors
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            inflight: deque = deque()
            it = iter(targets)
            for _ in range(min(max_workers, len(targets))):
                layer, qm = next(it)
                inflight.append((layer, qm, pool.submit(qm._read_shard_cpu)))
            while inflight:
                layer, qm, fut = inflight.popleft()
                meta, tensors = fut.result()
                try:
                    nxt_layer, nxt_qm = next(it)
                    inflight.append(
                        (nxt_layer, nxt_qm, pool.submit(nxt_qm._read_shard_cpu))
                    )
                except StopIteration:
                    pass
                qm._install_shard_tensors(
                    layer, meta, tensors, dev, require_inplace=True
                )
                del tensors

    torch.cuda.synchronize(dev)
    return len(targets)
'''
    ftxt = flan_py.read_text()
    if "def reload_flan_fitq_modules(" not in ftxt:
        flan_py.write_text(ftxt + reloader_helper)
        print(f"[OK]   flan_ml5_1m: add reload_flan_fitq_modules ({flan_py.name})")
    else:
        print(f"[SKIP] flan_ml5_1m: add reload_flan_fitq_modules ({flan_py.name})")

    inventory_helper = '''

# ---------------------------------------------------------------------------
# 6. Pre-sleep inventory, checkpoint fingerprint & post-reload verification (W1/W2)
# ---------------------------------------------------------------------------
FLAN_GRAPH_BACKED_TENSOR_ATTRS = (
    *FLAN_DISCARDABLE_TENSOR_ATTRS,
    "_flan_cpu_weight",
)


def count_flan_fitq_modules(root: torch.nn.Module | None) -> int:
    """Count distinct FlanFitq2MoEMethod / FlanFitqMoEMethod modules under `root`."""
    if root is None:
        return 0
    seen: set[int] = set()
    for module in root.modules():
        if id(module) in seen:
            continue
        qm = getattr(module, "quant_method", None)
        if isinstance(qm, (FlanFitq2MoEMethod, FlanFitqMoEMethod)):
            seen.add(id(module))
    return len(seen)


def collect_flan_graph_tensor_inventory(
    root: torch.nn.Module | None,
    prefix: str = "",
) -> dict[str, tuple[int, tuple[int, ...], str]]:
    """Capture `(data_ptr, shape, dtype)` of every CUDA-graph-backed Flan tensor."""
    inventory: dict[str, tuple[int, tuple[int, ...], str]] = {}
    if root is None:
        return inventory
    seen: set[int] = set()
    for mod_name, module in root.named_modules():
        if id(module) in seen:
            continue
        seen.add(id(module))
        for attr in FLAN_GRAPH_BACKED_TENSOR_ATTRS:
            tensor = getattr(module, attr, None)
            if (
                isinstance(tensor, torch.Tensor)
                and tensor.numel() > 0
                and (tensor.is_cuda or attr == "_flan_cpu_weight")
            ):
                key = f"{prefix}{mod_name}.{attr}" if mod_name else f"{prefix}{attr}"
                inventory[key] = (
                    int(tensor.data_ptr()),
                    tuple(int(s) for s in tensor.shape),
                    str(tensor.dtype),
                )
    return inventory


def flan_checkpoint_fingerprint(
    model_dir: str | os.PathLike | None,
    fitq_dir: str | os.PathLike | None = None,
) -> str:
    """Hash `(filename, size, mtime_ns)` of `params.json` and `*.safetensors`
    in the model dir and FITQ shard dir so Level 2 wake detects on-disk updates (W2).
    """
    import hashlib
    from pathlib import Path as _Path

    if fitq_dir is None:
        fitq_env = os.environ.get("FLAN_ML5_FITQ_DIR", "").strip()
        fitq_dir = fitq_env if fitq_env else None

    entries: list[tuple[str, str, int, int]] = []
    for tag, raw_dir in (("model", model_dir), ("fitq", fitq_dir)):
        if not raw_dir:
            continue
        d = _Path(raw_dir)
        if not d.is_dir():
            continue
        candidates = sorted(
            p
            for p in d.iterdir()
            if p.is_file() and (p.name == "params.json" or p.name.endswith(".safetensors"))
        )
        for p in candidates:
            st = p.stat()
            entries.append((tag, p.name, int(st.st_size), int(st.st_mtime_ns)))

    if not entries:
        return ""
    h = hashlib.sha256()
    for tag, fname, sz, mtime_ns in entries:
        h.update(f"{tag}:{fname}:{sz}:{mtime_ns}\\n".encode("utf-8"))
    return h.hexdigest()
'''
    ftxt = flan_py.read_text()
    if "def flan_checkpoint_fingerprint(" not in ftxt:
        flan_py.write_text(ftxt + inventory_helper)
        print(f"[OK]   flan_ml5_1m: add W1/W2 inventory & checkpoint fingerprint helpers ({flan_py.name})")
    else:
        print(f"[SKIP] flan_ml5_1m: add W1/W2 inventory & checkpoint fingerprint helpers ({flan_py.name})")

    # =========================================================================
    # 2. flashinfer.py: copy layer._flan_ws_linear IN-PLACE on reload (W1 strict)
    # =========================================================================
    fi_mxfp8_py = vllm_root / "model_executor/kernels/linear/mxfp8/flashinfer.py"
    fi_txt = fi_mxfp8_py.read_text()
    if "if not _skip_flan_ws_linear:" in fi_txt:
        apply_hunk(
            fi_mxfp8_py,
            old="""        if not _skip_flan_ws_linear:
            _ws_linear = weight_scale_2d.view(torch.uint8).contiguous()
            _existing_ws = getattr(layer, "_flan_ws_linear", None)
            if (
                isinstance(_existing_ws, torch.Tensor)
                and _existing_ws.device == _ws_linear.device
                and _existing_ws.shape == _ws_linear.shape
                and _existing_ws.dtype == _ws_linear.dtype
                and _existing_ws.is_contiguous()
            ):
                _existing_ws.copy_(_ws_linear)
            else:
                layer._flan_ws_linear = _ws_linear.clone()
            import vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m  # noqa: F401""",
            new="""        if not _skip_flan_ws_linear:
            _ws_linear = weight_scale_2d.view(torch.uint8).contiguous()
            _existing_ws = getattr(layer, "_flan_ws_linear", None)
            if _existing_ws is not None:
                if (
                    isinstance(_existing_ws, torch.Tensor)
                    and _existing_ws.device == _ws_linear.device
                    and _existing_ws.shape == _ws_linear.shape
                    and _existing_ws.dtype == _ws_linear.dtype
                    and _existing_ws.is_contiguous()
                ):
                    _existing_ws.copy_(_ws_linear)
                else:
                    raise RuntimeError(
                        "Level 2 reload _flan_ws_linear mismatch (refusing to replace "
                        f"CUDA-graph-backed address): existing="
                        f"{getattr(_existing_ws, 'shape', None)}/"
                        f"{getattr(_existing_ws, 'dtype', None)}/"
                        f"{getattr(_existing_ws, 'device', None)} vs "
                        f"new={tuple(_ws_linear.shape)}/{_ws_linear.dtype}/{_ws_linear.device}"
                    )
            else:
                layer._flan_ws_linear = _ws_linear.clone()
            import vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m  # noqa: F401""",
            marker="Level 2 reload _flan_ws_linear mismatch",
            desc="flashinfer: copy layer._flan_ws_linear in-place on reload and reject mismatch (W1, skip-vision)",
        )
    else:
        apply_hunk(
            fi_mxfp8_py,
            old="""        layer._flan_ws_linear = weight_scale_2d.view(torch.uint8).contiguous().clone()
        import vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m  # noqa: F401
        replace_parameter(layer, "weight", weight.contiguous())
        replace_parameter(layer, "weight_scale", weight_scale_swizzled.contiguous())""",
            alt_olds=(
                """        _ws_linear = weight_scale_2d.view(torch.uint8).contiguous()
        _existing_ws = getattr(layer, "_flan_ws_linear", None)
        if (
            isinstance(_existing_ws, torch.Tensor)
            and _existing_ws.device == _ws_linear.device
            and _existing_ws.shape == _ws_linear.shape
            and _existing_ws.dtype == _ws_linear.dtype
            and _existing_ws.is_contiguous()
        ):
            _existing_ws.copy_(_ws_linear)
        else:
            layer._flan_ws_linear = _ws_linear.clone()
        import vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m  # noqa: F401
        replace_parameter(layer, "weight", weight.contiguous())
        replace_parameter(layer, "weight_scale", weight_scale_swizzled.contiguous())""",
            ),
            new="""        _ws_linear = weight_scale_2d.view(torch.uint8).contiguous()
        _existing_ws = getattr(layer, "_flan_ws_linear", None)
        if _existing_ws is not None:
            if (
                isinstance(_existing_ws, torch.Tensor)
                and _existing_ws.device == _ws_linear.device
                and _existing_ws.shape == _ws_linear.shape
                and _existing_ws.dtype == _ws_linear.dtype
                and _existing_ws.is_contiguous()
            ):
                _existing_ws.copy_(_ws_linear)
            else:
                raise RuntimeError(
                    "Level 2 reload _flan_ws_linear mismatch (refusing to replace "
                    f"CUDA-graph-backed address): existing="
                    f"{getattr(_existing_ws, 'shape', None)}/"
                    f"{getattr(_existing_ws, 'dtype', None)}/"
                    f"{getattr(_existing_ws, 'device', None)} vs "
                    f"new={tuple(_ws_linear.shape)}/{_ws_linear.dtype}/{_ws_linear.device}"
                )
        else:
            layer._flan_ws_linear = _ws_linear.clone()
        import vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m  # noqa: F401
        replace_parameter(layer, "weight", weight.contiguous())
        replace_parameter(layer, "weight_scale", weight_scale_swizzled.contiguous())""",
            marker="Level 2 reload _flan_ws_linear mismatch",
            desc="flashinfer: copy layer._flan_ws_linear in-place on reload and reject mismatch (W1)",
        )

    # =========================================================================
    # 3. model.py: skip CPU UVA embed_tokens GPU reload on same-checkpoint wake
    # =========================================================================
    model_py = ml5_dir / "model.py"
    apply_hunk(
        model_py,
        old="""    mxfp8_moe_prefix_tuple = tuple(mxfp8_moe_prefixes)
    mxfp4_moe_prefix_tuple = tuple(mxfp4_moe_prefixes)
    fitq_moe_prefix_tuple = tuple(fitq_moe_prefixes)

    pending_bf16: dict[str, torch.Tensor] = {}""",
        new="""    mxfp8_moe_prefix_tuple = tuple(mxfp8_moe_prefixes)
    mxfp4_moe_prefix_tuple = tuple(mxfp4_moe_prefixes)
    fitq_moe_prefix_tuple = tuple(fitq_moe_prefixes)

    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
        FlanCpuUvaEmbeddingMethod,
        is_same_checkpoint_reload,
    )
    skip_cpu_embed_layers: set[str] = set()
    if is_same_checkpoint_reload():
        for _mname, _mod in root.named_modules():
            if (
                isinstance(
                    getattr(_mod, "quant_method", None),
                    FlanCpuUvaEmbeddingMethod,
                )
                and getattr(_mod, "_flan_cpu_weight", None) is not None
            ):
                skip_cpu_embed_layers.add(_mname)

    pending_bf16: dict[str, torch.Tensor] = {}""",
        marker="skip_cpu_embed_layers: set[str] = set()",
        desc="model: detect intact CPU UVA embed_tokens during same-checkpoint reload",
    )

    apply_hunk(
        model_py,
        old="""        layer, _, leaf = mapped_name.rpartition(".")
        if bool(fitq_moe_prefix_tuple) and layer.startswith(fitq_moe_prefix_tuple):
            continue""",
        new="""        layer, _, leaf = mapped_name.rpartition(".")
        if bool(fitq_moe_prefix_tuple) and layer.startswith(fitq_moe_prefix_tuple):
            continue
        if skip_cpu_embed_layers and layer in skip_cpu_embed_layers:
            continue""",
        marker="if skip_cpu_embed_layers and layer in skip_cpu_embed_layers:",
        desc="model: skip embed_tokens GPU materialization on same-checkpoint Level 2 wake",
    )

    # =========================================================================
    # 4. mtp.py: pointer-preserving in-place shortlist refresh_derived_weights()
    # =========================================================================
    mtp_py = ml5_dir / "mtp.py"

    apply_hunk(
        mtp_py,
        old="""        self._flan_shortlist_v_valid: int = 0
        self._flan_shortlist_tp_size: int = 1""",
        new="""        self._flan_shortlist_v_valid: int = 0
        self._flan_shortlist_tp_size: int = 1
        self._flan_shortlist_ids_all_cpu: torch.Tensor | None = None
        self._flan_loaded_in_reload: bool = False
        self._flan_shortlist_refreshed: bool = False""",
        marker="self._flan_shortlist_ids_all_cpu: torch.Tensor | None = None",
        desc="mtp: add shortlist CPU IDs backup and reload tracking flags",
    )

    apply_hunk(
        mtp_py,
        old="""        ids_all = torch.tensor(ids_list, dtype=torch.int64, device=device)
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

        self._flan_shortlist_ids = ids_all[
            tp_rank * v_local : (tp_rank + 1) * v_local
        ].contiguous()
        self._flan_shortlist_v_valid = v_local
        self._flan_shortlist_tp_size = tp_size""",
        new="""        ids_all = torch.tensor(ids_list, dtype=torch.int64, device=device)
        self._flan_shortlist_ids_all_cpu = ids_all.cpu()
        self._flan_shortlist_v_valid = v_local
        self._flan_shortlist_tp_size = tp_size
        local_weight = self._gather_shortlist_local_weight(ids_all)

        self._flan_shortlist_ids = ids_all[
            tp_rank * v_local : (tp_rank + 1) * v_local
        ].contiguous()""",
        marker="self._flan_shortlist_ids_all_cpu = ids_all.cpu()",
        desc="mtp: use shared _gather_shortlist_local_weight and save CPU shortlist IDs",
    )

    apply_hunk(
        mtp_py,
        old="""    def _reduce_local_argmax(""",
        new="""    def _gather_shortlist_local_weight(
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
        return local_weight

    @torch.no_grad()
    def refresh_derived_weights(self) -> None:
        \"\"\"Refresh TP-sharded MTP draft shortlist weights/IDs IN-PLACE after
        Level 2 sleep/wake or weight reload so captured CUDA graph pointers stay valid.\"\"\"
        if self._flan_shortlist_ids is None:
            self._flan_shortlist_refreshed = True
            return
        # W1: Never mark refreshed before verifying sources and completing in-place copies!
        self._flan_shortlist_refreshed = False
        ids_all_cpu = getattr(self, "_flan_shortlist_ids_all_cpu", None)
        if ids_all_cpu is None:
            raise RuntimeError(
                "MTP shortlist refresh failed: missing _flan_shortlist_ids_all_cpu"
            )
        lm_head = getattr(self, "lm_head", None)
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
        local_weight = self._gather_shortlist_local_weight(ids_all)
        del ids_all

        if self._flan_shortlist_w_mxfp8 is not None:
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                mxfp8_e4m3_quantize,
            )

            hidden_size = local_weight.shape[1]
            padded_v = self._flan_shortlist_w_mxfp8.shape[0]
            if padded_v != v_local:
                w_pad = torch.zeros(
                    (padded_v, hidden_size),
                    dtype=local_weight.dtype,
                    device=device,
                )
                w_pad[:v_local].copy_(local_weight)
                del local_weight
            else:
                w_pad = local_weight.contiguous()
            w_q, s_linear = mxfp8_e4m3_quantize(w_pad, is_sf_swizzled_layout=False)
            _, s_swizzled = mxfp8_e4m3_quantize(w_pad, is_sf_swizzled_layout=True)
            del w_pad
            if (
                self._flan_shortlist_s_linear is None
                or self._flan_shortlist_s_swizzled is None
            ):
                raise RuntimeError(
                    "MTP shortlist refresh failed: missing MXFP8 scale buffers"
                )
            self._flan_shortlist_w_mxfp8.copy_(w_q)
            self._flan_shortlist_s_linear.copy_(s_linear.view(torch.uint8))
            self._flan_shortlist_s_swizzled.copy_(s_swizzled)
        elif self._flan_shortlist_weight is not None:
            self._flan_shortlist_weight.copy_(local_weight)
        self._flan_shortlist_refreshed = True

    def _reduce_local_argmax(""",
        marker="def refresh_derived_weights(self) -> None:",
        desc="mtp: add strict in-place refresh_derived_weights() for draft shortlist",
    )

    apply_hunk(
        mtp_py,
        old="""    @torch.no_grad()
    def refresh_derived_weights(self) -> None:
        \"\"\"Refresh TP-sharded MTP draft shortlist weights/IDs IN-PLACE after
        Level 2 sleep/wake or weight reload so captured CUDA graph pointers stay valid.\"\"\"
        self._flan_shortlist_refreshed = True
        if self._flan_shortlist_ids is None:
            return
        ids_all_cpu = getattr(self, "_flan_shortlist_ids_all_cpu", None)
        if ids_all_cpu is None:
            return
        lm_head = self.lm_head
        weight = getattr(lm_head, "weight", None)
        if weight is None:
            return
        device = weight.device
        tp_rank = lm_head.tp_rank
        v_local = self._flan_shortlist_v_valid
        ids_all = ids_all_cpu.to(device=device, non_blocking=True)
        self._flan_shortlist_ids.copy_(
            ids_all[tp_rank * v_local : (tp_rank + 1) * v_local]
        )

        if weight.dtype == torch.float8_e4m3fn and hasattr(lm_head, "_flan_ws_linear"):
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                swizzle_mxfp8_scale,
            )

            assert self._flan_shortlist_w_mxfp8 is not None
            assert self._flan_shortlist_s_linear is not None
            assert self._flan_shortlist_s_swizzled is not None
            local_w_u8, local_s_u8 = self._gather_shortlist_local_mxfp8(ids_all)
            del ids_all
            hidden_size = local_w_u8.shape[1]
            scale_k = local_s_u8.shape[1]
            padded_v = self._flan_shortlist_w_mxfp8.shape[0]
            if padded_v != v_local:
                w_pad_u8 = torch.zeros(
                    (padded_v, hidden_size), dtype=torch.uint8, device=device
                )
                w_pad_u8[:v_local].copy_(local_w_u8)
                s_pad_u8 = torch.full(
                    (padded_v, scale_k), 127, dtype=torch.uint8, device=device
                )
                s_pad_u8[:v_local].copy_(local_s_u8)
                del local_w_u8, local_s_u8
            else:
                w_pad_u8 = local_w_u8.contiguous()
                s_pad_u8 = local_s_u8.contiguous()
            s_swizzled = swizzle_mxfp8_scale(
                s_pad_u8.view(torch.float8_e8m0fnu), M=padded_v, K=hidden_size
            )
            self._flan_shortlist_w_mxfp8.view(torch.uint8).copy_(w_pad_u8)
            self._flan_shortlist_s_linear.copy_(s_pad_u8)
            self._flan_shortlist_s_swizzled.copy_(s_swizzled)
            return

        local_weight = self._gather_shortlist_local_weight(ids_all)
        del ids_all

        if self._flan_shortlist_w_mxfp8 is not None:
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                mxfp8_e4m3_quantize,
            )

            hidden_size = local_weight.shape[1]
            padded_v = self._flan_shortlist_w_mxfp8.shape[0]
            if padded_v != v_local:
                w_pad = torch.zeros(
                    (padded_v, hidden_size),
                    dtype=local_weight.dtype,
                    device=device,
                )
                w_pad[:v_local].copy_(local_weight)
                del local_weight
            else:
                w_pad = local_weight.contiguous()
            w_q, s_linear = mxfp8_e4m3_quantize(w_pad, is_sf_swizzled_layout=False)
            _, s_swizzled = mxfp8_e4m3_quantize(w_pad, is_sf_swizzled_layout=True)
            del w_pad
            self._flan_shortlist_w_mxfp8.copy_(w_q)
            assert self._flan_shortlist_s_linear is not None
            assert self._flan_shortlist_s_swizzled is not None
            self._flan_shortlist_s_linear.copy_(s_linear.view(torch.uint8))
            self._flan_shortlist_s_swizzled.copy_(s_swizzled)
        elif self._flan_shortlist_weight is not None:
            self._flan_shortlist_weight.copy_(local_weight)""",
        alt_olds=(
            """    @torch.no_grad()
    def refresh_derived_weights(self) -> None:
        \"\"\"Refresh TP-sharded MTP draft shortlist weights/IDs IN-PLACE after
        Level 2 sleep/wake or weight reload so captured CUDA graph pointers stay valid.\"\"\"
        self._flan_shortlist_refreshed = True
        if self._flan_shortlist_ids is None:
            return
        ids_all_cpu = getattr(self, "_flan_shortlist_ids_all_cpu", None)
        if ids_all_cpu is None:
            return
        lm_head = self.lm_head
        weight = getattr(lm_head, "weight", None)
        if weight is None:
            return
        device = weight.device
        tp_rank = lm_head.tp_rank
        v_local = self._flan_shortlist_v_valid
        ids_all = ids_all_cpu.to(device=device, non_blocking=True)
        self._flan_shortlist_ids.copy_(
            ids_all[tp_rank * v_local : (tp_rank + 1) * v_local]
        )
        local_weight = self._gather_shortlist_local_weight(ids_all)
        del ids_all

        if self._flan_shortlist_w_mxfp8 is not None:
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                mxfp8_e4m3_quantize,
            )

            hidden_size = local_weight.shape[1]
            padded_v = self._flan_shortlist_w_mxfp8.shape[0]
            if padded_v != v_local:
                w_pad = torch.zeros(
                    (padded_v, hidden_size),
                    dtype=local_weight.dtype,
                    device=device,
                )
                w_pad[:v_local].copy_(local_weight)
                del local_weight
            else:
                w_pad = local_weight.contiguous()
            w_q, s_linear = mxfp8_e4m3_quantize(w_pad, is_sf_swizzled_layout=False)
            _, s_swizzled = mxfp8_e4m3_quantize(w_pad, is_sf_swizzled_layout=True)
            del w_pad
            self._flan_shortlist_w_mxfp8.copy_(w_q)
            assert self._flan_shortlist_s_linear is not None
            assert self._flan_shortlist_s_swizzled is not None
            self._flan_shortlist_s_linear.copy_(s_linear.view(torch.uint8))
            self._flan_shortlist_s_swizzled.copy_(s_swizzled)
        elif self._flan_shortlist_weight is not None:
            self._flan_shortlist_weight.copy_(local_weight)""",
        ),
        new="""    @torch.no_grad()
    def refresh_derived_weights(self) -> None:
        \"\"\"Refresh TP-sharded MTP draft shortlist weights/IDs IN-PLACE after
        Level 2 sleep/wake or weight reload so captured CUDA graph pointers stay valid.\"\"\"
        if self._flan_shortlist_ids is None:
            self._flan_shortlist_refreshed = True
            return
        # W1: Never mark refreshed before verifying sources and completing in-place copies!
        self._flan_shortlist_refreshed = False
        ids_all_cpu = getattr(self, "_flan_shortlist_ids_all_cpu", None)
        if ids_all_cpu is None:
            raise RuntimeError(
                "MTP shortlist refresh failed: missing _flan_shortlist_ids_all_cpu"
            )
        lm_head = getattr(self, "lm_head", None)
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

        if weight.dtype == torch.float8_e4m3fn and hasattr(lm_head, "_flan_ws_linear"):
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                swizzle_mxfp8_scale,
            )

            if (
                self._flan_shortlist_w_mxfp8 is None
                or self._flan_shortlist_s_linear is None
                or self._flan_shortlist_s_swizzled is None
            ):
                raise RuntimeError(
                    "MTP shortlist refresh failed: missing MXFP8 shortlist buffers"
                )
            local_w_u8, local_s_u8 = self._gather_shortlist_local_mxfp8(ids_all)
            del ids_all
            hidden_size = local_w_u8.shape[1]
            scale_k = local_s_u8.shape[1]
            padded_v = self._flan_shortlist_w_mxfp8.shape[0]
            if padded_v != v_local:
                w_pad_u8 = torch.zeros(
                    (padded_v, hidden_size), dtype=torch.uint8, device=device
                )
                w_pad_u8[:v_local].copy_(local_w_u8)
                s_pad_u8 = torch.full(
                    (padded_v, scale_k), 127, dtype=torch.uint8, device=device
                )
                s_pad_u8[:v_local].copy_(local_s_u8)
                del local_w_u8, local_s_u8
            else:
                w_pad_u8 = local_w_u8.contiguous()
                s_pad_u8 = local_s_u8.contiguous()
            s_swizzled = swizzle_mxfp8_scale(
                s_pad_u8.view(torch.float8_e8m0fnu), M=padded_v, K=hidden_size
            )
            self._flan_shortlist_w_mxfp8.view(torch.uint8).copy_(w_pad_u8)
            self._flan_shortlist_s_linear.copy_(s_pad_u8)
            self._flan_shortlist_s_swizzled.copy_(s_swizzled)
            self._flan_shortlist_refreshed = True
            return

        local_weight = self._gather_shortlist_local_weight(ids_all)
        del ids_all

        if self._flan_shortlist_w_mxfp8 is not None:
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                mxfp8_e4m3_quantize,
            )

            hidden_size = local_weight.shape[1]
            padded_v = self._flan_shortlist_w_mxfp8.shape[0]
            if padded_v != v_local:
                w_pad = torch.zeros(
                    (padded_v, hidden_size),
                    dtype=local_weight.dtype,
                    device=device,
                )
                w_pad[:v_local].copy_(local_weight)
                del local_weight
            else:
                w_pad = local_weight.contiguous()
            w_q, s_linear = mxfp8_e4m3_quantize(w_pad, is_sf_swizzled_layout=False)
            _, s_swizzled = mxfp8_e4m3_quantize(w_pad, is_sf_swizzled_layout=True)
            del w_pad
            if (
                self._flan_shortlist_s_linear is None
                or self._flan_shortlist_s_swizzled is None
            ):
                raise RuntimeError(
                    "MTP shortlist refresh failed: missing MXFP8 scale buffers"
                )
            self._flan_shortlist_w_mxfp8.copy_(w_q)
            self._flan_shortlist_s_linear.copy_(s_linear.view(torch.uint8))
            self._flan_shortlist_s_swizzled.copy_(s_swizzled)
        elif self._flan_shortlist_weight is not None:
            self._flan_shortlist_weight.copy_(local_weight)
        self._flan_shortlist_refreshed = True""",
        marker="MTP shortlist refresh failed:",
        desc="mtp: harden refresh_derived_weights() on r7-waveb4 (W1)",
    )

    apply_hunk(
        mtp_py,
        old="""        # embed_tokens and lm_head are shared from the target by `load_eagle_model`.
        return loaded | {"model.embed_tokens.weight", "lm_head.weight"}""",
        new="""        self._flan_loaded_in_reload = True
        # embed_tokens and lm_head are shared from the target by `load_eagle_model`.
        return loaded | {"model.embed_tokens.weight", "lm_head.weight"}""",
        marker="self._flan_loaded_in_reload = True",
        desc="mtp: mark _flan_loaded_in_reload in MistralLarge5MTP.load_weights",
    )

    # =========================================================================
    # 5. model_loader/reload/direct.py: route Flan ML5 to layerwise reload
    # =========================================================================
    direct_py = vllm_root / "model_executor/model_loader/reload/direct.py"

    apply_hunk(
        direct_py,
        old="""    spec = config.speculative_config
    if spec is not None and spec.draft_lm_head_quantization is not None:
        # after `begin` the draft's quantized lm_head is a view of the target
        # lm_head's storage: post-load processing would write it there
        return "draft_lm_head_quantization"
    return None""",
        new="""    spec = config.speculative_config
    if spec is not None and spec.draft_lm_head_quantization is not None:
        # after `begin` the draft's quantized lm_head is a view of the target
        # lm_head's storage: post-load processing would write it there
        return "draft_lm_head_quantization"
    import os as _os

    if (
        _os.environ.get("FLAN_ML5_FITQ_DIR", "").strip()
        or _os.environ.get("FLAN_ML5_CPU_EMBED", "0") == "1"
        or _os.environ.get("FLAN_ML5_ONLINE_MXFP8_GDP", "0") == "1"
        or _os.environ.get("FLAN_ML5_ONLINE_MXFP8_VISION", "0") == "1"
    ):
        # Flan ML5 online MXFP8 halves weight storage (BF16 -> FP8), CPU UVA
        # embed retires GPU storage, and FITQ2 shards reload in place via layerwise.
        return "flan ML5 online MXFP8 / FITQ2 / CPU UVA embed"
    return None""",
        marker="flan ML5 online MXFP8 / FITQ2 / CPU UVA embed",
        desc="direct: refuse direct reload early for Flan ML5 so layerwise metadata is recorded",
    )

    apply_hunk(
        direct_py,
        old="""        if isinstance(method, (OnlineLinearBase, OnlineMoEMethodBase)) or (
            getattr(module, "shared_expert_online_loader", None) is not None
        ):
            return f"online quantization ({name}: {type(method).__name__})"
""",
        new="""        if isinstance(method, (OnlineLinearBase, OnlineMoEMethodBase)) or (
            getattr(module, "shared_expert_online_loader", None) is not None
        ):
            return f"online quantization ({name}: {type(method).__name__})"
        if getattr(method, "_flan_requires_layerwise_reload", False):
            return f"flan online/fitq ({name}: {type(method).__name__})"
""",
        marker="_flan_requires_layerwise_reload",
        desc="direct: refuse direct reload for _flan_requires_layerwise_reload methods",
    )

    # =========================================================================
    # 6. v1/worker/gpu_worker.py: discard Flan non-Parameter weight tensors on
    #    sleep(level=2), clear prefill scratch, and reload FITQ2 + MTP cleanly
    # =========================================================================
    worker_py = vllm_root / "v1/worker/gpu_worker.py"

    apply_hunk(
        worker_py,
        old="""        if draft_names and not any(fnmatch_filter(draft_names, p) for p in patterns):
            logger.warning_once(
                "Level 2 sleep discards draft model weights; reload_weights "
                "restores only a draft stored in the target's checkpoint "
                "(e.g. MTP). Unless the draft is updated "
                "separately, set --sleep-preserve-parameter-names 'draft.*' "
                "to keep them."
            )
        return set(storage.values()) - preserved""",
        alt_olds=(
            """        draft_preserved = bool(draft_names) and any(
            fnmatch_filter(draft_names, p) for p in patterns
        )
        if draft_names and not draft_preserved:
            logger.warning_once(
                "Level 2 sleep discards draft model weights; reload_weights "
                "restores only a draft stored in the target's checkpoint "
                "(e.g. MTP). Unless the draft is updated "
                "separately, set --sleep-preserve-parameter-names 'draft.*' "
                "to keep them."
            )
        discardable = set(storage.values()) - preserved
        # Include Flan ML5 non-Parameter weight/derived CUDA tensors (FITQ/FITQ2
        # shards, linear MXFP8 scales, MTP draft shortlist) so Level 2 sleep
        # discards their CuMem segments instead of offloading ~15+ GiB/card to RAM.
        try:
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                FLAN_DISCARDABLE_TENSOR_ATTRS,
            )
        except ImportError:
            FLAN_DISCARDABLE_TENSOR_ATTRS = ()
        if FLAN_DISCARDABLE_TENSOR_ATTRS:
            roots: list[nn.Module] = [model]
            draft = self.get_draft_model()
            if draft is not None and not draft_preserved:
                roots.append(draft)
            for root in roots:
                for module in root.modules():
                    for attr in FLAN_DISCARDABLE_TENSOR_ATTRS:
                        tensor = getattr(module, attr, None)
                        if (
                            isinstance(tensor, torch.Tensor)
                            and tensor.is_cuda
                            and tensor.numel() > 0
                        ):
                            ptr = tensor.untyped_storage().data_ptr()
                            if ptr not in preserved:
                                discardable.add(ptr)
        return discardable""",
        ),
        new="""        # W2: Require ALL draft parameters to match preservation patterns before
        # treating the draft as preserved (partial preservation still reloads).
        _preserved_draft_names: set[str] = set()
        for _p in patterns:
            _preserved_draft_names.update(fnmatch_filter(draft_names, _p))
        draft_fully_preserved = bool(draft_names) and (
            len(_preserved_draft_names) == len(draft_names)
        )
        if draft_names and not draft_fully_preserved:
            logger.warning_once(
                "Level 2 sleep discards draft model weights; reload_weights "
                "restores only a draft stored in the target's checkpoint "
                "(e.g. MTP). Unless the draft is updated "
                "separately, set --sleep-preserve-parameter-names 'draft.*' "
                "to keep them."
            )
        discardable = set(storage.values()) - preserved
        # Include Flan ML5 non-Parameter weight/derived CUDA tensors (FITQ/FITQ2
        # shards, linear MXFP8 scales, MTP draft shortlist) so Level 2 sleep
        # discards their CuMem segments instead of offloading ~15+ GiB/card to RAM.
        try:
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                FLAN_DISCARDABLE_TENSOR_ATTRS,
            )
        except ImportError:
            FLAN_DISCARDABLE_TENSOR_ATTRS = ()
        if FLAN_DISCARDABLE_TENSOR_ATTRS:
            roots: list[nn.Module] = [model]
            draft = self.get_draft_model()
            if draft is not None and not draft_fully_preserved:
                roots.append(draft)
            for root in roots:
                for module in root.modules():
                    for attr in FLAN_DISCARDABLE_TENSOR_ATTRS:
                        tensor = getattr(module, attr, None)
                        if (
                            isinstance(tensor, torch.Tensor)
                            and tensor.is_cuda
                            and tensor.numel() > 0
                        ):
                            ptr = tensor.untyped_storage().data_ptr()
                            if ptr not in preserved:
                                discardable.add(ptr)
        return discardable""",
        marker="draft_fully_preserved = bool(draft_names) and (",
        desc="gpu_worker: include Flan ML5 non-Parameter weight tensors in Level 2 discardable set (W2 strict draft)",
    )

    apply_hunk(
        worker_py,
        old="""        self.sleep_mode_backend.suspend(discardable)""",
        alt_olds=(
            """        try:
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                _PREFILL_W_SCRATCH,
            )

            _PREFILL_W_SCRATCH.clear()
        except ImportError:
            pass
        self.sleep_mode_backend.suspend(discardable)""",
        ),
        new="""        try:
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                _PREFILL_W_SCRATCH,
                collect_flan_graph_tensor_inventory,
                count_flan_fitq_modules,
                flan_checkpoint_fingerprint,
            )

            _PREFILL_W_SCRATCH.clear()
            # W1/W2: Record pre-sleep FITQ counts, graph-backed tensor addresses,
            # and on-disk checkpoint fingerprint before discarding CuMem segments.
            _flan_model = self.model_runner.get_model()
            _flan_draft = self.get_draft_model()
            _flan_model_dir = getattr(self.model_config, "model", None)
            _flan_inv_tensors = collect_flan_graph_tensor_inventory(
                _flan_model, prefix="target."
            )
            if _flan_draft is not None:
                _flan_inv_tensors.update(
                    collect_flan_graph_tensor_inventory(
                        _flan_draft, prefix="draft."
                    )
                )
            self._flan_sleep_inventory = {
                "expected_target_fitq": count_flan_fitq_modules(_flan_model),
                "expected_draft_fitq": count_flan_fitq_modules(_flan_draft),
                "tensors": _flan_inv_tensors,
                "checkpoint_fingerprint": flan_checkpoint_fingerprint(
                    _flan_model_dir
                ),
                "model_dir": _flan_model_dir,
            }
        except ImportError:
            pass
        self.sleep_mode_backend.suspend(discardable)""",
        marker="self._flan_sleep_inventory = {",
        desc="gpu_worker: record W1/W2 pre-sleep inventory and clear _PREFILL_W_SCRATCH before sleep suspend",
    )

    apply_hunk(
        worker_py,
        old="""        with kv_cache_loan, set_current_vllm_config(self.vllm_config):
            self.model_runner.reload_weights(
                weights_iterator, weights_path, is_checkpoint_format
            )
        if self.vllm_config.load_config.release_weight_page_cache:""",
        alt_olds=(
            """        try:
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                reload_flan_fitq_modules,
                same_checkpoint_reload,
            )
        except ImportError:
            reload_flan_fitq_modules = None
            same_checkpoint_reload = None

        draft = self.get_draft_model()
        if draft is not None:
            if hasattr(draft, "_flan_loaded_in_reload"):
                draft._flan_loaded_in_reload = False
            if hasattr(draft, "_flan_shortlist_refreshed"):
                draft._flan_shortlist_refreshed = False

        same_ckpt_ctx = (
            same_checkpoint_reload(
                enabled=(weights_iterator is None and weights_path is None)
            )
            if same_checkpoint_reload is not None
            else nullcontext()
        )
        with kv_cache_loan, set_current_vllm_config(self.vllm_config), same_ckpt_ctx:
            self.model_runner.reload_weights(
                weights_iterator, weights_path, is_checkpoint_format
            )
            draft_preserved = False
            if draft is not None:
                draft_param_names = [f"draft.{n}" for n, _ in draft.named_parameters()]
                patterns = self.model_config.sleep_preserve_parameter_names
                draft_preserved = bool(draft_param_names) and any(
                    fnmatch_filter(draft_param_names, p) for p in patterns
                )
                # Safety net: if GPUModelRunner.reload_weights did not reload an
                # unpreserved MistralLarge5MTP draft, reload its checkpoint weights here.
                if (
                    is_checkpoint_format
                    and weights_iterator is None
                    and not draft_preserved
                    and hasattr(draft, "_flan_loaded_in_reload")
                    and not draft._flan_loaded_in_reload
                    and self.speculative_config is not None
                    and self.speculative_config.draft_model_config is not None
                ):
                    from vllm.model_executor.model_loader.reload.inplace import (
                        reload_weights as _inplace_reload_weights,
                    )
                    from vllm.model_executor.model_loader.utils import (
                        get_draft_load_config,
                    )

                    draft_cfg = copy.copy(self.vllm_config)
                    draft_cfg.model_config = self.speculative_config.draft_model_config
                    draft_cfg.load_config = get_draft_load_config(self.vllm_config)
                    draft_ctx = (
                        self.model_runner.draft_context()
                        if hasattr(self.model_runner, "draft_context")
                        else nullcontext()
                    )
                    with draft_ctx, set_current_vllm_config(draft_cfg):
                        _inplace_reload_weights(
                            draft_cfg, draft, None, weights_path, True
                        )

            if reload_flan_fitq_modules is not None:
                n_target_fitq = reload_flan_fitq_modules(self.model_runner.get_model())
                n_draft_fitq = 0
                if draft is not None and (not draft_preserved or weights_path is not None):
                    n_draft_fitq = reload_flan_fitq_modules(draft)
                if n_target_fitq or n_draft_fitq:
                    logger.info(
                        "Flan FITQ2/FITQ1 in-place reload complete: "
                        "%d target + %d draft layers.",
                        n_target_fitq,
                        n_draft_fitq,
                    )

            if (
                draft is not None
                and hasattr(draft, "refresh_derived_weights")
                and not getattr(draft, "_flan_shortlist_refreshed", False)
            ):
                draft.refresh_derived_weights()

        gc.collect()
        torch.accelerator.empty_cache()
        if self.vllm_config.load_config.release_weight_page_cache:""",
        ),
        new="""        try:
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                collect_flan_graph_tensor_inventory,
                count_flan_fitq_modules,
                flan_checkpoint_fingerprint,
                reload_flan_fitq_modules,
                same_checkpoint_reload,
            )
        except ImportError:
            collect_flan_graph_tensor_inventory = None
            count_flan_fitq_modules = None
            flan_checkpoint_fingerprint = None
            reload_flan_fitq_modules = None
            same_checkpoint_reload = None

        _flan_inv = getattr(self, "_flan_sleep_inventory", None)
        _flan_target_model = self.model_runner.get_model()
        draft = self.get_draft_model()

        # W2: Explicitly reject unsupported iterator-based Level 2 reloads when
        # Flan FITQ/graph-backed state is present.
        if weights_iterator is not None:
            _has_flan_state = False
            if isinstance(_flan_inv, dict) and (
                int(_flan_inv.get("expected_target_fitq", 0)) > 0
                or int(_flan_inv.get("expected_draft_fitq", 0)) > 0
                or bool(_flan_inv.get("tensors"))
            ):
                _has_flan_state = True
            elif count_flan_fitq_modules is not None and (
                count_flan_fitq_modules(_flan_target_model) > 0
                or count_flan_fitq_modules(draft) > 0
            ):
                _has_flan_state = True
            if _has_flan_state:
                raise RuntimeError(
                    "Level 2 iterator-based weight reload is unsupported for "
                    "Flan ML5 FITQ/shortlist models; reload from checkpoint path."
                )

        if draft is not None:
            if hasattr(draft, "_flan_loaded_in_reload"):
                draft._flan_loaded_in_reload = False
            if hasattr(draft, "_flan_shortlist_refreshed"):
                draft._flan_shortlist_refreshed = False

        # W2: Only enable same_checkpoint_reload (skip CPU UVA embed_tokens)
        # when on-disk checkpoint fingerprint strictly matches pre-sleep state.
        _same_ckpt_ok = False
        if (
            weights_iterator is None
            and weights_path is None
            and flan_checkpoint_fingerprint is not None
            and isinstance(_flan_inv, dict)
        ):
            _prev_fp = str(_flan_inv.get("checkpoint_fingerprint", "") or "")
            _cur_fp = flan_checkpoint_fingerprint(
                getattr(self.model_config, "model", None)
            )
            _same_ckpt_ok = bool(_prev_fp) and (_cur_fp == _prev_fp)

        same_ckpt_ctx = (
            same_checkpoint_reload(enabled=_same_ckpt_ok)
            if same_checkpoint_reload is not None
            else nullcontext()
        )
        with kv_cache_loan, set_current_vllm_config(self.vllm_config), same_ckpt_ctx:
            self.model_runner.reload_weights(
                weights_iterator, weights_path, is_checkpoint_format
            )
            draft_fully_preserved = False
            if draft is not None:
                draft_param_names = [f"draft.{n}" for n, _ in draft.named_parameters()]
                patterns = self.model_config.sleep_preserve_parameter_names
                _preserved_draft: set[str] = set()
                for _pat in patterns:
                    _preserved_draft.update(fnmatch_filter(draft_param_names, _pat))
                draft_fully_preserved = bool(draft_param_names) and (
                    len(_preserved_draft) == len(draft_param_names)
                )
                # Safety net: if GPUModelRunner.reload_weights did not reload a
                # non-fully-preserved MistralLarge5MTP draft, reload it here.
                if (
                    is_checkpoint_format
                    and weights_iterator is None
                    and not draft_fully_preserved
                    and hasattr(draft, "_flan_loaded_in_reload")
                    and not draft._flan_loaded_in_reload
                    and self.speculative_config is not None
                    and self.speculative_config.draft_model_config is not None
                ):
                    from vllm.model_executor.model_loader.reload.inplace import (
                        reload_weights as _inplace_reload_weights,
                    )
                    from vllm.model_executor.model_loader.utils import (
                        get_draft_load_config,
                    )

                    draft_cfg = copy.copy(self.vllm_config)
                    draft_cfg.model_config = self.speculative_config.draft_model_config
                    draft_cfg.load_config = get_draft_load_config(self.vllm_config)
                    draft_ctx = (
                        self.model_runner.draft_context()
                        if hasattr(self.model_runner, "draft_context")
                        else nullcontext()
                    )
                    with draft_ctx, set_current_vllm_config(draft_cfg):
                        _inplace_reload_weights(
                            draft_cfg, draft, None, weights_path, True
                        )

            if reload_flan_fitq_modules is not None:
                n_target_fitq = reload_flan_fitq_modules(_flan_target_model)
                _reload_draft_fitq = draft is not None and (
                    not draft_fully_preserved
                    or weights_path is not None
                    or not _same_ckpt_ok
                )
                n_draft_fitq = (
                    reload_flan_fitq_modules(draft) if _reload_draft_fitq else 0
                )
                # W1: Verify exact pre-sleep FITQ layer counts (never pass on 0!).
                if isinstance(_flan_inv, dict):
                    expected_target_fitq = int(
                        _flan_inv.get("expected_target_fitq", 0)
                    )
                    expected_draft_fitq = (
                        int(_flan_inv.get("expected_draft_fitq", 0))
                        if _reload_draft_fitq
                        else 0
                    )
                    if n_target_fitq != expected_target_fitq:
                        raise RuntimeError(
                            f"Level 2 wake FITQ target count mismatch: "
                            f"reloaded={n_target_fitq} != expected={expected_target_fitq}"
                        )
                    if n_draft_fitq != expected_draft_fitq:
                        raise RuntimeError(
                            f"Level 2 wake FITQ draft count mismatch: "
                            f"reloaded={n_draft_fitq} != expected={expected_draft_fitq}"
                        )
                if n_target_fitq or n_draft_fitq:
                    logger.info(
                        "Flan FITQ2/FITQ1 in-place reload complete: "
                        "%d target + %d draft layers.",
                        n_target_fitq,
                        n_draft_fitq,
                    )

            if (
                draft is not None
                and hasattr(draft, "refresh_derived_weights")
                and (not draft_fully_preserved or not _same_ckpt_ok)
                and not getattr(draft, "_flan_shortlist_refreshed", False)
            ):
                draft.refresh_derived_weights()
                if not getattr(draft, "_flan_shortlist_refreshed", False):
                    raise RuntimeError(
                        "Level 2 wake MTP shortlist refresh did not complete"
                    )

            # W1: Verify every pre-sleep graph-backed tensor preserved its exact
            # (data_ptr, shape, dtype) — fail loudly so hold-model.sh cold-boots!
            if (
                collect_flan_graph_tensor_inventory is not None
                and isinstance(_flan_inv, dict)
                and _flan_inv.get("tensors")
            ):
                _post_tensors = collect_flan_graph_tensor_inventory(
                    _flan_target_model, prefix="target."
                )
                if draft is not None:
                    _post_tensors.update(
                        collect_flan_graph_tensor_inventory(
                            draft, prefix="draft."
                        )
                    )
                for _tkey, _pre_meta in _flan_inv["tensors"].items():
                    _post_meta = _post_tensors.get(_tkey)
                    if _post_meta != _pre_meta:
                        raise RuntimeError(
                            f"Level 2 wake pointer drift on {_tkey}: "
                            f"pre={_pre_meta} vs post={_post_meta}"
                        )

        gc.collect()
        torch.accelerator.empty_cache()
        if self.vllm_config.load_config.release_weight_page_cache:""",
        marker="Level 2 wake pointer drift",
        desc="gpu_worker: reload Flan FITQ2/MTP in-place with W1/W2 inventory & fingerprint verification",
    )

    # =========================================================================
    # 7. pixtral.py: route pre_mm_projector_norm through param.weight_loader
    #    (upstream vLLM bug: direct default_weight_loader() bypasses layerwise
    #    online_process_loader on Level 2 wake, leaving pre_mm_projector_norm
    #    weight zeroed so vision reads red PNGs as "White")
    # =========================================================================
    pixtral_py = vllm_root / "model_executor/models/pixtral.py"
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
