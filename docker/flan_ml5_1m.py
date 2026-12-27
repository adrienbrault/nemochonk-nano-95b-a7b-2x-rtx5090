# SPDX-License-Identifier: Apache-2.0
"""Flan 1M-context optimizations for Mistral 5 NemoChonk Nano on 2x RTX 5090 (SM120).

All levers are opt-in via environment variables (default off):
- FLAN_ML5_ONLINE_MXFP8_GDP=1 : quantize BF16 GDP attention + latent-MoE linears to MXFP8
  at load time via FlashInferCutlassMxfp8LinearKernel (~1.05 GiB/GPU saved, near-lossless).
- FLAN_ML5_ONLINE_MXFP8_VISION=1 : quantize BF16 Pixtral vision encoder transformer linears
  to MXFP8 at load time (~1.3 GiB/GPU saved, near-lossless).
- FLAN_ML5_CPU_EMBED=1        : pin VocabParallelEmbedding (embed_tokens) in host RAM and
  gather via CUDA UVA Triton kernel (~0.75 GiB/GPU saved, 100% bit-exact BF16, CUDA-graph safe).
- FLAN_ML5_NVFP4_KV=1         : store sparse-MQA KV rows in 288-byte NVFP4 (E2M1 + per-16
  FP8 E4M3 scales) instead of 528-byte FP8 (~2.11 GiB/GPU saved at 1M tokens, FP8 indexer intact).
- FLAN_ML5_FITQ_DIR=<dir>     : serve routed-expert layers from FITQ 1.0 SyAv per-layer shards
  (`L{NN:02d}-fitq.safetensors`) via SM120 `_flan_fitq_ml5_C` (~7.5 GiB/GPU saved).
"""

from __future__ import annotations

import os
import re
import torch
from torch.nn.parameter import Parameter

from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.utils import replace_parameter
from vllm.triton_utils import tl, triton

NVFP4_ROW_BYTES = 288  # 128B K_e2m1 + 128B V_e2m1 + 16B K_e4m3_scales + 16B V_e4m3_scales
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_FITQ_EXT = None
_FITQ2_EXT = None
_PREFILL_W_SCRATCH: dict[int, torch.Tensor] = {}
_VRAM_CAP_SET: set[int] = set()


def use_online_mxfp8_gdp() -> bool:
    return os.environ.get("FLAN_ML5_ONLINE_MXFP8_GDP", "0") == "1"


def use_online_mxfp8_vision() -> bool:
    return os.environ.get("FLAN_ML5_ONLINE_MXFP8_VISION", "0") == "1"


def use_online_mxfp8_trunk() -> bool:
    return os.environ.get("FLAN_ML5_ONLINE_MXFP8_TRUNK", "1") == "1"


def use_cpu_embed() -> bool:
    return os.environ.get("FLAN_ML5_CPU_EMBED", "0") == "1"


def use_nvfp4_kv() -> bool:
    return os.environ.get("FLAN_ML5_NVFP4_KV", "0") == "1"


def flan_fitq_layer_path(prefix: str) -> str | None:
    fitq_dir = os.environ.get("FLAN_ML5_FITQ_DIR", "").strip()
    if not fitq_dir:
        return None
    m = _LAYER_RE.search(prefix)
    if not m:
        return None
    layer_idx = int(m.group(1))
    excl = os.environ.get("FLAN_ML5_FITQ_EXCLUDE_LAYERS", "").strip()
    if excl:
        excl_set = {int(tok) for tok in excl.split(",") if tok.strip()}
        if layer_idx in excl_set:
            return None
    p2 = os.path.join(fitq_dir, f"L{layer_idx:02d}-fitq2.safetensors")
    if os.path.isfile(p2):
        return p2
    p = os.path.join(fitq_dir, f"L{layer_idx:02d}-fitq.safetensors")
    return p if os.path.isfile(p) else None


def _get_fitq_ext():
    global _FITQ_EXT
    if _FITQ_EXT is None:
        try:
            from vllm.models.mistral.mistral_large5.nvidia import _flan_fitq2_ml5_C
            _FITQ_EXT = _flan_fitq2_ml5_C
        except ImportError:
            from vllm.models.mistral.mistral_large5.nvidia import _flan_fitq_ml5_C
            _FITQ_EXT = _flan_fitq_ml5_C
    return _FITQ_EXT


def _get_fitq2_ext():
    global _FITQ2_EXT
    if _FITQ2_EXT is None:
        from vllm.models.mistral.mistral_large5.nvidia import _flan_fitq2_ml5_C
        _FITQ2_EXT = _flan_fitq2_ml5_C
    return _FITQ2_EXT


_USE_FAST_MXFP8_GEMV = os.environ.get("FLAN_ML5_FAST_MXFP8_GEMV", "1") == "1"
_FAST_MXFP8_MAX_M = int(os.environ.get("FLAN_ML5_FAST_MXFP8_MAX_M", "4"))


@torch.library.custom_op("vllm::flan_mxfp8_linear", mutates_args=())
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
    if _USE_FAST_MXFP8_GEMV and x.dtype == torch.bfloat16 and 0 < m <= _FAST_MXFP8_MAX_M and (k & 15) == 0:
        ext = _get_fitq_ext()
        out = ext.mxfp8_gemv_sm120(
            x_2d.contiguous(),
            weight.view(torch.uint8),
            weight_scale_linear,
            bias if (bias is not None and padded_n == n_out) else None,
        )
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
    return torch.empty((*x.shape[:-1], n_out), dtype=x.dtype, device=x.device)


class FlanFitq2MoEMethod(FusedMoEMethodBase):
    """Serve Mistral 5 non-gated routed experts (incl. MTP L40) from FITQ 2.0 mixed-code shards on SM120."""

    def __init__(self, moe: FusedMoEConfig, shard_path: str) -> None:
        super().__init__(moe)
        self.shard_path = shard_path
        clamp = moe.activation_clamped_relu2_limit
        assert clamp is not None, "FlanFitq2MoEMethod requires activation_clamped_relu2_limit"
        self.clamp_scale = float(clamp)
        self.w2_k_splits_override = int(os.environ.get("FLAN_ML5_FITQ2_W2_KSPLITS", "0"))

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        self._num_experts = num_experts
        self._hidden_size = hidden_size
        self._inter_local = intermediate_size_per_partition
        self._params_dtype = params_dtype

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> FusedMoEQuantConfig | None:
        return None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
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
            layer._fitq2_w2_svh = f.get_tensor("w2_svh").contiguous().to(dev)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts=None,
        shared_experts_input=None,
    ) -> torch.Tensor:
        ext = _get_fitq2_ext()
        x_c = x.contiguous()
        ids_c = topk_ids.to(torch.int32).contiguous()
        wts_c = topk_weights.to(torch.float32).contiguous()
        m_total = x_c.shape[0]
        out = torch.empty_like(x_c)
        if m_total == 0:
            return out
        if m_total < 64:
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
        chunk = 2048
        for start in range(0, m_total, chunk):
            end = min(start + chunk, m_total)
            self._apply_prefill_triton(
                ext,
                layer,
                x_c[start:end],
                ids_c[start:end],
                wts_c[start:end],
                out[start:end],
            )
        return out

    def _apply_prefill_triton(
        self,
        ext,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        from vllm.model_executor.layers.fused_moe.fused_moe import (
            invoke_fused_moe_triton_kernel,
        )
        import numpy as np

        m, h = x.shape
        topk = topk_ids.shape[1]
        e_total, i_local = layer._fitq2_w1_srow_u.shape
        dev = x.device

        flat_ids = topk_ids.reshape(-1)
        flat_wts = topk_weights.reshape(-1)
        valid_pos = torch.nonzero(flat_ids >= 0, as_tuple=False).squeeze(1)
        if valid_pos.numel() == 0:
            out.zero_()
            return
        valid_e = flat_ids.index_select(0, valid_pos)
        sort_idx = torch.argsort(valid_e)
        sorted_e = valid_e.index_select(0, sort_idx)
        sorted_pos = valid_pos.index_select(0, sort_idx)
        sorted_tok = torch.div(sorted_pos, topk, rounding_mode="floor")
        sorted_wts = flat_wts.index_select(0, sorted_pos)

        if layer._fitq2_w1_suh.dim() == 1:
            x_rot = torch.empty_like(x)
            ext.fitq2_had_rows(x, None, layer._fitq2_w1_suh, x_rot, 0.0)
            x_sorted = x_rot.index_select(0, sorted_tok)
        else:
            x_g = x.index_select(0, sorted_tok)
            x_sorted = torch.empty_like(x_g)
            ext.fitq2_had_rows(x_g, sorted_e, layer._fitq2_w1_suh, x_sorted, 0.0)

        counts = torch.bincount(sorted_e.to(torch.int64), minlength=e_total)
        counts_cpu = counts.tolist()
        active_e_list = [e for e, c in enumerate(counts_cpu) if c > 0]
        cum = 0
        e_starts = {}
        e_ends = {}
        for e in active_e_list:
            e_starts[e] = cum
            cum += counts_cpu[e]
            e_ends[e] = cum

        num_active = len(active_e_list)
        active_gpu = torch.tensor(active_e_list, dtype=torch.int32, device=dev)
        k_batch = 16
        dev_idx = dev.index or 0
        scratch = _PREFILL_W_SCRATCH.get(dev_idx)
        need_shape = (k_batch, i_local, h)
        if scratch is None or scratch.shape != need_shape or scratch.dtype != x.dtype:
            scratch = torch.empty(need_shape, dtype=x.dtype, device=dev)
            _PREFILL_W_SCRATCH[dev_idx] = scratch
        w_scratch = scratch[: min(k_batch, num_active)]
        cfg = {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8,
            "num_warps": 4,
            "num_stages": 3,
        }

        r_total = sorted_e.shape[0]
        mid_sorted = torch.empty((r_total, i_local), dtype=x.dtype, device=dev)
        y_sorted = torch.empty((r_total, h), dtype=x.dtype, device=dev)

        block_m = 64
        batch_meta = []
        for b0 in range(0, num_active, k_batch):
            b_len = min(k_batch, num_active - b0)
            s_tok = e_starts[active_e_list[b0]]
            e_tok = e_ends[active_e_list[b0 + b_len - 1]]
            n_batch_tok = e_tok - s_tok
            total_blocks = 0
            for bi in range(b_len):
                c = counts_cpu[active_e_list[b0 + bi]]
                total_blocks += (c + block_m - 1) // block_m
            st_np = np.full(total_blocks * block_m, n_batch_tok, dtype=np.int32)
            eids_np = np.empty(total_blocks, dtype=np.int32)
            blk_pos = 0
            tok_off = 0
            for bi in range(b_len):
                c = counts_cpu[active_e_list[b0 + bi]]
                nb = (c + block_m - 1) // block_m
                st_np[blk_pos * block_m : blk_pos * block_m + c] = np.arange(
                    tok_off, tok_off + c, dtype=np.int32
                )
                eids_np[blk_pos : blk_pos + nb] = bi
                blk_pos += nb
                tok_off += c
            st = torch.from_numpy(st_np).to(dev, non_blocking=True)
            eids = torch.from_numpy(eids_np).to(dev, non_blocking=True)
            nt = torch.tensor(total_blocks * block_m, dtype=torch.int32, device=dev)
            batch_meta.append((b0, b_len, s_tok, e_tok, st, eids, nt))

        # 1. W1: single-launch mixed-code dequant + Triton fused_moe
        for b0, b_len, s_tok, e_tok, st, eids, nt in batch_meta:
            w_buf = w_scratch[:b_len]
            ext.fitq2_dequant_tiles_bf16(
                active_gpu[b0 : b0 + b_len],
                layer._fitq2_w1_pool,
                layer._fitq2_w1_offsets,
                layer._fitq2_w1_codes,
                layer._fitq2_w1_srow_u,
                layer._fitq2_w1_svh,
                w_buf,
            )
            invoke_fused_moe_triton_kernel(
                x_sorted[s_tok:e_tok],
                w_buf,
                mid_sorted[s_tok:e_tok].unsqueeze(1),
                None,
                None,
                None,
                st,
                eids,
                nt,
                False,
                1,
                cfg,
                tl.bfloat16,
                False,
                False,
                False,
                False,
                False,
                None,
            )

        # 2. Fused Clamped ReLU^2 + W2 input H_128
        ext.fitq2_had_rows(
            mid_sorted,
            sorted_e,
            layer._fitq2_w2_suh,
            mid_sorted,
            self.clamp_scale,
        )

        # 3. W2: single-launch mixed-code dequant + Triton fused_moe (with mul_routed_weight=True)
        for b0, b_len, s_tok, e_tok, st, eids, nt in batch_meta:
            w_buf = w_scratch[:b_len].view(b_len, h, i_local)
            ext.fitq2_dequant_tiles_bf16(
                active_gpu[b0 : b0 + b_len],
                layer._fitq2_w2_pool,
                layer._fitq2_w2_offsets,
                layer._fitq2_w2_codes,
                layer._fitq2_w2_srow_u,
                layer._fitq2_w2_svh,
                w_buf,
            )
            invoke_fused_moe_triton_kernel(
                mid_sorted[s_tok:e_tok],
                w_buf,
                y_sorted[s_tok:e_tok].unsqueeze(1),
                None,
                None,
                sorted_wts[s_tok:e_tok].unsqueeze(1),
                st,
                eids,
                nt,
                True,
                1,
                cfg,
                tl.bfloat16,
                False,
                False,
                False,
                False,
                False,
                None,
            )

        del mid_sorted
        out_f32 = torch.zeros((m, h), dtype=torch.float32, device=dev)
        # Chunk fp32 upcast so peak scratch stays < 8 MiB during 525K prefill
        for s0 in range(0, r_total, 4096):
            s1 = min(s0 + 4096, r_total)
            out_f32.index_add_(0, sorted_tok[s0:s1], y_sorted[s0:s1].to(torch.float32))
        out.copy_(out_f32)


class FlanFitqMoEMethod(FusedMoEMethodBase):
    """Serve Mistral 5 non-gated routed experts from FITQ 1.0 SyAv shards on SM120."""

    def __init__(self, moe: FusedMoEConfig, shard_path: str) -> None:
        super().__init__(moe)
        self.shard_path = shard_path
        clamp = moe.activation_clamped_relu2_limit
        assert clamp is not None, "FlanFitqMoEMethod requires activation_clamped_relu2_limit"
        self.clamp_scale = float(clamp)

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        self._num_experts = num_experts
        self._hidden_size = hidden_size
        self._inter_local = intermediate_size_per_partition
        self._params_dtype = params_dtype

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> FusedMoEQuantConfig | None:
        return None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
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
            layer._fitq_w2_svh = f.get_tensor("w2_svh").contiguous().to(dev)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts=None,
        shared_experts_input=None,
    ) -> torch.Tensor:
        ext = _get_fitq_ext()
        x_c = x.contiguous()
        ids_c = topk_ids.to(torch.int32).contiguous()
        wts_c = topk_weights.to(torch.float32).contiguous()
        m_total = x_c.shape[0]
        out = torch.empty_like(x_c)
        if m_total == 0:
            return out
        # Decode (M < 64, incl. all CUDA graphs): zero-sync fused SM120 kernel
        # Prefill (M >= 64, eager): grouped-expert dequant + cuBLAS BF16 GEMM
        if m_total < 64:
            ext.fitq_ml5_moe_forward(
                x_c,
                ids_c,
                wts_c,
                layer._fitq_w1_trellis,
                layer._fitq_w1_srow,
                layer._fitq_w1_suh,
                layer._fitq_w1_svh,
                layer._fitq_w2_trellis,
                layer._fitq_w2_srow,
                layer._fitq_w2_suh,
                layer._fitq_w2_svh,
                layer._fitq_ks_w1,
                layer._fitq_ks_w2,
                layer._fitq_rot_in_w1,
                layer._fitq_rot_in_w2,
                layer._fitq_unit_w1,
                layer._fitq_unit_w2,
                self.clamp_scale,
                out,
            )
            return out
        chunk = 2048
        for start in range(0, m_total, chunk):
            end = min(start + chunk, m_total)
            self._apply_prefill_triton(
                ext,
                layer,
                x_c[start:end],
                ids_c[start:end],
                wts_c[start:end],
                out[start:end],
            )
        return out

    def _apply_prefill_triton(
        self,
        ext,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        from vllm.model_executor.layers.fused_moe.fused_moe import (
            invoke_fused_moe_triton_kernel,
            moe_align_block_size,
        )

        m, h = x.shape
        topk = topk_ids.shape[1]
        e_total, i_local = layer._fitq_w1_srow.shape
        dev = x.device

        flat_ids = topk_ids.reshape(-1)
        flat_wts = topk_weights.reshape(-1)
        valid_pos = torch.nonzero(flat_ids >= 0, as_tuple=False).squeeze(1)
        if valid_pos.numel() == 0:
            out.zero_()
            return
        valid_e = flat_ids.index_select(0, valid_pos)
        sort_idx = torch.argsort(valid_e)
        sorted_e = valid_e.index_select(0, sort_idx)
        sorted_pos = valid_pos.index_select(0, sort_idx)
        sorted_tok = torch.div(sorted_pos, topk, rounding_mode="floor")
        sorted_wts = flat_wts.index_select(0, sorted_pos)

        # Rotate x once if shared w1_suh, else gather+rotate
        if layer._fitq_w1_suh.dim() == 1:
            x_rot = torch.empty_like(x)
            ext.fitq_had_rows(x, None, layer._fitq_w1_suh, x_rot, layer._fitq_rot_in_w1)
            x_sorted = x_rot.index_select(0, sorted_tok)
        else:
            x_g = x.index_select(0, sorted_tok)
            x_sorted = torch.empty_like(x_g)
            ext.fitq_had_rows(x_g, sorted_e, layer._fitq_w1_suh, x_sorted, layer._fitq_rot_in_w1)

        counts = torch.bincount(sorted_e.to(torch.int64), minlength=e_total)
        counts_cpu = counts.tolist()
        active_e_list = [e for e, c in enumerate(counts_cpu) if c > 0]
        # Offsets into sorted arrays for each expert
        cum = 0
        e_starts = {}
        e_ends = {}
        for e in active_e_list:
            e_starts[e] = cum
            cum += counts_cpu[e]
            e_ends[e] = cum

        num_active = len(active_e_list)
        active_gpu = torch.tensor(active_e_list, dtype=torch.int32, device=dev)
        k_batch = 16
        dev_idx = dev.index or 0
        scratch = _PREFILL_W_SCRATCH.get(dev_idx)
        need_shape = (k_batch, i_local, h)
        if scratch is None or scratch.shape != need_shape or scratch.dtype != x.dtype:
            scratch = torch.empty(need_shape, dtype=x.dtype, device=dev)
            _PREFILL_W_SCRATCH[dev_idx] = scratch
        w_scratch = scratch[: min(k_batch, num_active)]
        cfg = {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8,
            "num_warps": 4,
            "num_stages": 3,
        }

        r_total = sorted_e.shape[0]
        mid_sorted = torch.empty((r_total, i_local), dtype=x.dtype, device=dev)
        y_sorted = torch.empty((r_total, h), dtype=x.dtype, device=dev)

        # Build padded block-aligned indices on CPU in O(R) (~0.2 ms total vs 114 ms for 16x moe_align_block_size)
        import numpy as np
        block_m = 64
        batch_meta = []
        for b0 in range(0, num_active, k_batch):
            b_len = min(k_batch, num_active - b0)
            s_tok = e_starts[active_e_list[b0]]
            e_tok = e_ends[active_e_list[b0 + b_len - 1]]
            n_batch_tok = e_tok - s_tok
            total_blocks = 0
            for bi in range(b_len):
                c = counts_cpu[active_e_list[b0 + bi]]
                total_blocks += (c + block_m - 1) // block_m
            st_np = np.full(total_blocks * block_m, n_batch_tok, dtype=np.int32)
            eids_np = np.empty(total_blocks, dtype=np.int32)
            blk_pos = 0
            tok_off = 0
            for bi in range(b_len):
                c = counts_cpu[active_e_list[b0 + bi]]
                nb = (c + block_m - 1) // block_m
                st_np[blk_pos * block_m : blk_pos * block_m + c] = np.arange(
                    tok_off, tok_off + c, dtype=np.int32
                )
                eids_np[blk_pos : blk_pos + nb] = bi
                blk_pos += nb
                tok_off += c
            st = torch.from_numpy(st_np).to(dev, non_blocking=True)
            eids = torch.from_numpy(eids_np).to(dev, non_blocking=True)
            nt = torch.tensor(total_blocks * block_m, dtype=torch.int32, device=dev)
            batch_meta.append((b0, b_len, s_tok, e_tok, st, eids, nt))

        # 1. W1: dequant + Triton fused_moe
        for b0, b_len, s_tok, e_tok, st, eids, nt in batch_meta:
            w_buf = w_scratch[:b_len]
            ext.fitq_dequant_tiles_bf16(
                active_gpu[b0 : b0 + b_len],
                layer._fitq_w1_trellis,
                layer._fitq_w1_srow,
                layer._fitq_w1_svh,
                w_buf,
                layer._fitq_ks_w1,
                layer._fitq_unit_w1,
            )
            invoke_fused_moe_triton_kernel(
                x_sorted[s_tok:e_tok],
                w_buf,
                mid_sorted[s_tok:e_tok].unsqueeze(1),
                None,
                None,
                None,
                st,
                eids,
                nt,
                False,
                1,
                cfg,
                tl.bfloat16,
                False,
                False,
                False,
                False,
                False,
                None,
            )

        # 2. Fused Clamped ReLU^2 + W2 input Hadamard (single mid_sorted pass)
        ext.fitq_had_rows(
            mid_sorted,
            sorted_e,
            layer._fitq_w2_suh,
            mid_sorted,
            layer._fitq_rot_in_w2,
            self.clamp_scale,
        )

        # 3. W2: dequant + Triton fused_moe (with mul_routed_weight=True!)
        for b0, b_len, s_tok, e_tok, st, eids, nt in batch_meta:
            w_buf = w_scratch[:b_len].view(b_len, h, i_local)
            ext.fitq_dequant_tiles_bf16(
                active_gpu[b0 : b0 + b_len],
                layer._fitq_w2_trellis,
                layer._fitq_w2_srow,
                layer._fitq_w2_svh,
                w_buf,
                layer._fitq_ks_w2,
                layer._fitq_unit_w2,
            )
            invoke_fused_moe_triton_kernel(
                mid_sorted[s_tok:e_tok],
                w_buf,
                y_sorted[s_tok:e_tok].unsqueeze(1),
                None,
                None,
                sorted_wts[s_tok:e_tok].unsqueeze(1),
                st,
                eids,
                nt,
                True,
                1,
                cfg,
                tl.bfloat16,
                False,
                False,
                False,
                False,
                False,
                None,
            )

        del mid_sorted
        out_f32 = torch.zeros((m, h), dtype=torch.float32, device=dev)
        # Chunk fp32 upcast so peak scratch stays < 8 MiB during 525K prefill
        for s0 in range(0, r_total, 4096):
            s1 = min(s0 + 4096, r_total)
            out_f32.index_add_(0, sorted_tok[s0:s1], y_sorted[s0:s1].to(torch.float32))
        out.copy_(out_f32)


# ---------------------------------------------------------------------------
# 1. Online MXFP8 quantization for BF16 GDP / latent-MoE linear layers
# ---------------------------------------------------------------------------
class FlanOnlineMxfp8LinearMethod(UnquantizedLinearMethod):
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

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.kernel is not None
        return self.kernel.apply_weights(layer, x, bias)


# ---------------------------------------------------------------------------
# 2. Bit-exact BF16 pinned-CPU UVA embedding gather (CUDA-graph safe)
# ---------------------------------------------------------------------------
@triton.jit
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
        return out.view(*orig_shape, hidden_size)


# ---------------------------------------------------------------------------
# 3. NVFP4 (E2M1 + per-16 FP8 E4M3 scales) 288-byte sparse-MQA KV cache
# Layout per 288-byte row (HEAD_DIM=256, 16 blocks of 16 per K/V):
#   [0..63]    K0 packed: lo nibble = K[0..63],   hi nibble = K[64..127]
#   [64..127]  K1 packed: lo nibble = K[128..191], hi nibble = K[192..255]
#   [128..191] V0 packed: lo nibble = V[0..63],   hi nibble = V[64..127]
#   [192..255] V1 packed: lo nibble = V[128..191], hi nibble = V[192..255]
#   [256..271] K scales (16 x fp8_e4m3fn, 1 per 16 elements of K)
#   [272..287] V scales (16 x fp8_e4m3fn, 1 per 16 elements of V)
# ---------------------------------------------------------------------------
@triton.jit
def _e2m1_quant_nibble(x: tl.tensor, inv_scale: tl.tensor) -> tl.tensor:
    sign = (x < 0.0).to(tl.uint8) << 3
    v = tl.abs(x) * inv_scale
    c = (
        (v >= 0.25).to(tl.uint8)
        + (v >= 0.75).to(tl.uint8)
        + (v >= 1.25).to(tl.uint8)
        + (v >= 1.75).to(tl.uint8)
        + (v >= 2.5).to(tl.uint8)
        + (v >= 3.5).to(tl.uint8)
        + (v >= 5.0).to(tl.uint8)
    )
    return sign | c


@triton.jit
def _e2m1_dequant(nibble: tl.tensor) -> tl.tensor:
    m = nibble & 7
    exp = m >> 1
    mant = (m & 1).to(tl.float32)
    val = tl.where(
        exp == 0,
        mant * 0.5,
        (1.0 + mant * 0.5) * tl.exp2((exp - 1).to(tl.float32)),
    )
    return tl.where((nibble & 8) != 0, -val, val)


@triton.jit
def _write_nvfp4_rows_kernel(
    key_ptr: tl.tensor,
    value_ptr: tl.tensor,
    key_stride: tl.tensor,
    value_stride: tl.tensor,
    cache_ptr: tl.tensor,
    block_stride: tl.tensor,
    slot_mapping_ptr: tl.tensor,
    block_size: tl.tensor,
    amax_floor: tl.tensor,
    HEAD_SIZE: tl.constexpr,
    ROW_BYTES: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + token).to(tl.int64)
    if slot < 0:
        return
    row = (
        cache_ptr
        + (slot // block_size) * block_stride
        + (slot % block_size) * ROW_BYTES
    )
    scales_fp8 = (row + 256).to(tl.pointer_type(tl.float8e4nv))
    offs16 = tl.arange(0, 16)
    floor_val = tl.maximum(amax_floor.to(tl.float32), 1e-5)

    for part in tl.static_range(2):
        src = (key_ptr + token * key_stride) if part == 0 else (value_ptr + token * value_stride)
        dst_pack = row + part * 128
        dst_scale = scales_fp8 + part * 16
        # 2 halves of 128 elements each; within each half, 4 blocks of 16 in lo (0..63) and 4 in hi (64..127)
        for half in tl.static_range(2):
            half_src = src + half * 128
            half_dst = dst_pack + half * 64
            for blk in tl.static_range(4):
                x_lo = tl.load(half_src + blk * 16 + offs16).to(tl.float32)
                amax_lo = tl.maximum(tl.max(tl.abs(x_lo), axis=0), floor_val)
                s_lo_fp8 = tl.clamp(amax_lo / 6.0, 1e-4, 448.0).to(tl.float8e4nv)
                s_lo = s_lo_fp8.to(tl.float32)
                q_lo = _e2m1_quant_nibble(x_lo, 1.0 / s_lo)
                tl.store(dst_scale + half * 8 + blk, s_lo_fp8)

                x_hi = tl.load(half_src + 64 + blk * 16 + offs16).to(tl.float32)
                amax_hi = tl.maximum(tl.max(tl.abs(x_hi), axis=0), floor_val)
                s_hi_fp8 = tl.clamp(amax_hi / 6.0, 1e-4, 448.0).to(tl.float8e4nv)
                s_hi = s_hi_fp8.to(tl.float32)
                q_hi = _e2m1_quant_nibble(x_hi, 1.0 / s_hi)
                tl.store(dst_scale + half * 8 + 4 + blk, s_hi_fp8)

                packed = q_lo | (q_hi << 4)
                tl.store(half_dst + blk * 16 + offs16, packed)


@triton.jit(
    do_not_specialize=["s_kv", "num_rows"],
    do_not_specialize_on_alignment=["rows_ptr"],
)
def _gather_mqa_nvfp4_rows_kernel(
    kv_u8_ptr: tl.tensor,
    kv_row_stride: tl.tensor,
    s_kv: tl.tensor,
    rows_ptr: tl.tensor,
    num_rows: tl.tensor,
    out_ptr: tl.tensor,
    out_row_stride: tl.tensor,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    idx = tl.load(rows_ptr + row)
    valid = (idx >= 0) & (idx < s_kv)
    src = kv_u8_ptr + idx.to(tl.int64) * kv_row_stride
    dst = out_ptr + row * out_row_stride
    scales_fp8 = (src + 256).to(tl.pointer_type(tl.float8e4nv))
    offs64 = tl.arange(0, 64)
    blk_idx = offs64 >> 4  # 0..3

    for part in tl.static_range(2):
        for half in tl.static_range(2):
            packed = tl.load(
                src + part * 128 + half * 64 + offs64, mask=valid, other=0
            )
            s_lo = tl.load(
                scales_fp8 + part * 16 + half * 8 + blk_idx, mask=valid, other=0.0
            ).to(tl.float32)
            s_hi = tl.load(
                scales_fp8 + part * 16 + half * 8 + 4 + blk_idx, mask=valid, other=0.0
            ).to(tl.float32)
            v_lo = _e2m1_dequant(packed & 0xF) * s_lo
            v_hi = _e2m1_dequant(packed >> 4) * s_hi
            dst_half = dst + part * 256 + half * 128
            tl.store(dst_half + offs64, v_lo.to(tl.bfloat16))
            tl.store(dst_half + 64 + offs64, v_hi.to(tl.bfloat16))


@triton.jit
def _nvfp4_online_softmax_update(
    qk: tl.tensor,
    mask_h: tl.tensor,
    mask_kv: tl.tensor,
    e_max: tl.tensor,
    e_sum: tl.tensor,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    qk = tl.where(mask_h[:, None] & mask_kv[None, :], qk, -float("inf"))
    tile_max = tl.max(qk, axis=1)
    n_e_max = tl.maximum(tile_max, e_max)
    safe_max = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)
    re_scale = tl.exp2(e_max - safe_max)
    p = tl.where(
        mask_h[:, None] & mask_kv[None, :], tl.exp2(qk - safe_max[:, None]), 0.0
    )
    e_sum = e_sum * re_scale + tl.sum(p, axis=1)
    return p, re_scale, n_e_max, e_sum


@triton.jit
def _compute_nvfp4_tile(
    q_ptr: tl.tensor,
    kv_fp8_ptr: tl.tensor,
    kv_u8_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    cur_q: tl.tensor,
    cur_head: tl.tensor,
    mask_h: tl.tensor,
    split_start: tl.tensor,
    loop_end: tl.tensor,
    seq_kv: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    sm_scale_log2: tl.tensor,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    offs64 = tl.arange(0, 64)
    blk_idx = offs64 >> 4  # [64] in 0..3
    q_base = q_ptr + cur_q * stride_q_token + cur_head[:, None] * stride_q_head
    q0_lo = tl.load(q_base + offs64[None, :], mask=mask_h[:, None], other=0.0)
    q0_hi = tl.load(q_base + (64 + offs64)[None, :], mask=mask_h[:, None], other=0.0)
    q1_lo = tl.load(q_base + (128 + offs64)[None, :], mask=mask_h[:, None], other=0.0)
    q1_hi = tl.load(q_base + (192 + offs64)[None, :], mask=mask_h[:, None], other=0.0)
    q_dtype = q0_lo.dtype

    e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc0_lo = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
    acc0_hi = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
    acc1_lo = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
    acc1_hi = tl.zeros([BLOCK_H, 64], dtype=tl.float32)

    idx_base = indices_ptr + cur_q * stride_indices_token
    scales_base_fp8 = kv_u8_ptr.to(tl.pointer_type(tl.float8e4nv))

    for start in range(split_start, loop_end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < loop_end
        indices = tl.load(idx_base + offs_n, mask=mask_n, other=-1)
        mask_kv = mask_n & (indices >= 0) & (indices < seq_kv)
        row_offs = indices.to(tl.int64) * stride_kv_token

        # K0 (0..127)
        pk0 = tl.load(
            kv_u8_ptr + row_offs[None, :] + offs64[:, None],
            mask=mask_kv[None, :],
            other=0,
        )
        sk0_lo = tl.load(
            scales_base_fp8 + row_offs[None, :] + 256 + blk_idx[:, None],
            mask=mask_kv[None, :],
            other=0.0,
        ).to(tl.float32)
        sk0_hi = tl.load(
            scales_base_fp8 + row_offs[None, :] + 256 + 4 + blk_idx[:, None],
            mask=mask_kv[None, :],
            other=0.0,
        ).to(tl.float32)
        k0_lo = (_e2m1_dequant(pk0 & 0xF) * sk0_lo).to(q_dtype)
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
        v1_hi = (_e2m1_dequant(pv1 >> 4) * sv1_hi).to(q_dtype)

        rs = re_scale[:, None]
        acc0_lo = acc0_lo * rs + tl.dot(p_q, v0_lo)
        acc0_hi = acc0_hi * rs + tl.dot(p_q, v0_hi)
        acc1_lo = acc1_lo * rs + tl.dot(p_q, v1_lo)
        acc1_hi = acc1_hi * rs + tl.dot(p_q, v1_hi)

    acc0 = tl.reshape(tl.permute(tl.join(acc0_lo, acc0_hi), (0, 2, 1)), (BLOCK_H, 128))
    acc1 = tl.reshape(tl.permute(tl.join(acc1_lo, acc1_hi), (0, 2, 1)), (BLOCK_H, 128))
    return acc0, acc1, e_max, e_sum
