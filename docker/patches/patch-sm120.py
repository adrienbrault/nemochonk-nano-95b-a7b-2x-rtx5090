#!/usr/bin/env python3
"""Patch Mistral 5 NemoChonk vLLM fork for SM120 (RTX 5090) + opt-in 1M-context levers."""
from pathlib import Path
import sysconfig

vllm_root = Path(sysconfig.get_paths()["purelib"]) / "vllm"
base = vllm_root / "models/mistral/mistral_large5/nvidia"

patches = [
    # 1. SM120 Humming MXFP4 routed experts + opt-in CPU UVA embed_tokens + online MXFP8 GDP/latent
    (
        base / "mxfp4_routed_experts.py",
        """    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts) and not self.is_layer_excluded(prefix):
            if current_platform.is_device_capability(90):""",
        """    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        from vllm.model_executor.layers.linear import LinearBase
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            VocabParallelEmbedding,
        )
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            FlanCpuUvaEmbeddingMethod,
            FlanFitqMoEMethod,
            FlanOnlineMxfp8LinearMethod,
            flan_fitq_layer_path,
            use_cpu_embed,
            use_online_mxfp8_gdp,
            use_online_mxfp8_vision,
        )
        if (
            use_cpu_embed()
            and isinstance(layer, VocabParallelEmbedding)
            and not isinstance(layer, ParallelLMHead)
        ):
            return FlanCpuUvaEmbeddingMethod()
        if (
            use_online_mxfp8_gdp()
            and isinstance(layer, LinearBase)
            and self.is_layer_excluded(prefix)
            and prefix.endswith(
                (".wqkv_gate", ".o_proj", ".routed_expert_down_proj", ".routed_expert_up_proj")
            )
        ):
            return FlanOnlineMxfp8LinearMethod()
        if (
            use_online_mxfp8_vision()
            and isinstance(layer, LinearBase)
            and self.is_layer_excluded(prefix)
            and "vision_encoder.transformer.layers." in prefix
        ):
            return FlanOnlineMxfp8LinearMethod()
        if isinstance(layer, RoutedExperts) and not self.is_layer_excluded(prefix):
            fitq_shard = flan_fitq_layer_path(prefix)
            if fitq_shard is not None:
                return FlanFitqMoEMethod(moe=layer.moe_config, shard_path=fitq_shard)
            if current_platform.is_device_capability(90) or current_platform.is_device_capability_family(120):""",
    ),
    # 2. SM120 Humming MoE backend auto-selection
    (
        base / "moe.py",
        "and current_platform.is_device_capability(90)",
        "and (current_platform.is_device_capability(90) or current_platform.is_device_capability_family(120))",
    ),
    # 3. SM120 Triton sparse-MQA capability + zero-workspace direct NVFP4 prefill
    (
        base / "sparse_mqa.py",
        "return capability.major in (9, 10)",
        "return capability.major in (9, 10, 12)",
    ),
    (
        base / "sparse_mqa.py",
        """def _prefill_workspace_rows(vllm_config: VllmConfig) -> int:
    \"\"\"Rows of the bf16 prefill workspace, sized as sparse MLA's.\"\"\"
    factor = vllm_config.attention_config.sparse_mla_prefill_workspace_factor
    assert factor is not None
    return vllm_config.model_config.max_model_len * factor""",
        """def _prefill_workspace_rows(vllm_config: VllmConfig) -> int:
    \"\"\"Rows of the bf16 prefill workspace, sized as sparse MLA's.\"\"\"
    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import use_nvfp4_kv
    if use_nvfp4_kv():
        return 1
    factor = vllm_config.attention_config.sparse_mla_prefill_workspace_factor
    assert factor is not None
    return vllm_config.model_config.max_model_len * factor""",
    ),
    (
        base / "sparse_mqa.py",
        """            num_short = num_fp8_prefills(
                np.diff(query_start_loc[num_decodes : prefills.stop + 1]),
                seq_lens_cpu[prefills].numpy(),
                self.rows_per_prefill_query,
            )""",
        """            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import use_nvfp4_kv
            num_short = (
                num_prefills
                if use_nvfp4_kv()
                else num_fp8_prefills(
                    np.diff(query_start_loc[num_decodes : prefills.stop + 1]),
                    seq_lens_cpu[prefills].numpy(),
                    self.rows_per_prefill_query,
                )
            )""",
    ),
    # 3b. Cap indexer prefill workspace to 1x max_model_len (132 MiB instead of 2.1 GiB)
    (
        base / "indexer.py",
        """    if getattr(hf_text_config, "kv_lora_rank", None) is None:
        return max_model_len * (576 * 2 // 132) * factor""",
        """    if getattr(hf_text_config, "kv_lora_rank", None) is None:
        return max_model_len""",
    ),
    # 3c. Pass quant_config to embed_tokens so FLAN_ML5_CPU_EMBED=1 can pin it in host RAM
    (
        base / "model.py",
        """            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "embed_tokens"),
            )""",
        """            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "embed_tokens"),
            )""",
    ),
    # 3d. Skip stock MXFP4 routed-expert weights for layers served by FlanFitqMoEMethod
    (
        base / "model.py",
        """    mxfp4_moe_prefixes: set[str] = set()
    for name, module in root.named_modules():""",
        """    mxfp4_moe_prefixes: set[str] = set()
    fitq_moe_prefixes: set[str] = set()
    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import FlanFitqMoEMethod
    for name, module in root.named_modules():""",
    ),
    (
        base / "model.py",
        """        elif isinstance(module, RoutedExperts) and isinstance(
            getattr(module, "quant_method", None),
            ML5_MXFP4_MOE_METHODS,
        ):""",
        """        elif isinstance(module, RoutedExperts) and isinstance(
            getattr(module, "quant_method", None),
            FlanFitqMoEMethod,
        ):
            fitq_moe_prefixes.add(f"{name}.")
            if name.endswith(".routed_experts"):
                fitq_moe_prefixes.add(name.removesuffix("routed_experts"))
        elif isinstance(module, RoutedExperts) and isinstance(
            getattr(module, "quant_method", None),
            ML5_MXFP4_MOE_METHODS,
        ):""",
    ),
    (
        base / "model.py",
        """    return mxfp8_linears, mxfp8_moe_prefixes, mxfp4_moe_prefixes, bf16_linears


def prepare_ml5_weights(
    root: nn.Module,
    packed_modules_mapping: dict[str, list[str]],
    weights: Iterable[tuple[str, torch.Tensor]],
    map_name: Callable[[str], str | None],
) -> Iterable[tuple[str, torch.Tensor]]:
    \"\"\"Convert BF16 + FP32 `qscale_weight` pairs on the fly with CPU staging.\"\"\"
    (
        mxfp8_linears,
        mxfp8_moe_prefixes,
        mxfp4_moe_prefixes,
        bf16_linears,
    ) = _linear_precision_sets_for_module(root, packed_modules_mapping)
    mxfp8_moe_prefix_tuple = tuple(mxfp8_moe_prefixes)
    mxfp4_moe_prefix_tuple = tuple(mxfp4_moe_prefixes)""",
        """    return mxfp8_linears, mxfp8_moe_prefixes, mxfp4_moe_prefixes, bf16_linears, fitq_moe_prefixes


def prepare_ml5_weights(
    root: nn.Module,
    packed_modules_mapping: dict[str, list[str]],
    weights: Iterable[tuple[str, torch.Tensor]],
    map_name: Callable[[str], str | None],
) -> Iterable[tuple[str, torch.Tensor]]:
    \"\"\"Convert BF16 + FP32 `qscale_weight` pairs on the fly with CPU staging.\"\"\"
    (
        mxfp8_linears,
        mxfp8_moe_prefixes,
        mxfp4_moe_prefixes,
        bf16_linears,
        fitq_moe_prefixes,
    ) = _linear_precision_sets_for_module(root, packed_modules_mapping)
    mxfp8_moe_prefix_tuple = tuple(mxfp8_moe_prefixes)
    mxfp4_moe_prefix_tuple = tuple(mxfp4_moe_prefixes)
    fitq_moe_prefix_tuple = tuple(fitq_moe_prefixes)""",
    ),
    (
        base / "model.py",
        """        layer, _, leaf = mapped_name.rpartition(".")
        is_mxfp8_target = layer in mxfp8_linears or (""",
        """        layer, _, leaf = mapped_name.rpartition(".")
        if bool(fitq_moe_prefix_tuple) and layer.startswith(fitq_moe_prefix_tuple):
            continue
        is_mxfp8_target = layer in mxfp8_linears or (""",
    ),
    # 4. Lower prompt_logprob warmup logits peak from 1024 MiB to 256 MiB (lossless)
    (
        vllm_root / "v1/worker/gpu/sample/prompt_logprob.py",
        "CHUNK_SIZE = 1024",
        "CHUNK_SIZE = 256",
    ),
    # 5. Opt-in NVFP4 288-byte sparse-MQA KV cache writer
    (
        base / "sparse_mqa_fp8_cache.py",
        "FP8_ROW_BYTES = 528",
        """from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
    NVFP4_ROW_BYTES,
    _write_nvfp4_rows_kernel,
    use_nvfp4_kv,
)

FP8_ROW_BYTES = NVFP4_ROW_BYTES if use_nvfp4_kv() else 528""",
    ),
    (
        base / "sparse_mqa_fp8_cache.py",
        """    _write_fp8_rows_kernel[(num_tokens,)](
        key,
        value,
        key.stride(0),
        value.stride(0),
        cache,
        cache.stride(0),
        slot_mapping,
        cache.shape[1],
        448.0 * float(scale_floor),
        HEAD_SIZE=_HEAD_SIZE,
        GROUP=_GROUP,
        ROW_BYTES=FP8_ROW_BYTES,
        num_warps=1,
    )""",
        """    if use_nvfp4_kv():
        _write_nvfp4_rows_kernel[(num_tokens,)](
            key,
            value,
            key.stride(0),
            value.stride(0),
            cache,
            cache.stride(0),
            slot_mapping,
            cache.shape[1],
            6.0 * float(scale_floor),
            HEAD_SIZE=_HEAD_SIZE,
            ROW_BYTES=FP8_ROW_BYTES,
            num_warps=1,
        )
        return
    _write_fp8_rows_kernel[(num_tokens,)](
        key,
        value,
        key.stride(0),
        value.stride(0),
        cache,
        cache.stride(0),
        slot_mapping,
        cache.shape[1],
        448.0 * float(scale_floor),
        HEAD_SIZE=_HEAD_SIZE,
        GROUP=_GROUP,
        ROW_BYTES=FP8_ROW_BYTES,
        num_warps=1,
    )""",
    ),
    # 6. Opt-in NVFP4 288-byte sparse-MQA Triton decode + gather kernels
    (
        base / "sparse_mqa_triton.py",
        """from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
)""",
        """from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
    _compute_nvfp4_tile,
    _gather_mqa_nvfp4_rows_kernel,
    use_nvfp4_kv,
)
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
)""",
    ),
    (
        base / "sparse_mqa_triton.py",
        """    if num_rows == 0:
        return out
    _gather_mqa_fp8_rows_kernel[(num_rows,)](""",
        """    if num_rows == 0:
        return out
    if use_nvfp4_kv():
        _gather_mqa_nvfp4_rows_kernel[(num_rows,)](
            kv,
            kv.stride(0),
            kv.shape[0],
            rows,
            num_rows,
            out,
            out.stride(0),
            num_warps=2,
        )
        return out
    _gather_mqa_fp8_rows_kernel[(num_rows,)](""",
    ),
    (
        base / "sparse_mqa_triton.py",
        "    return acc0, acc1, e_max, e_sum\n\n\n@triton.jit(\n    do_not_specialize=[\"seq_kv\", \"h_q\", \"index_topk\", \"sm_scale_log2\"],\n    do_not_specialize_on_alignment=[\"topk_length_ptr\"],\n)\ndef _sparse_mqa_bf16_final_kernel(",
        "    return acc0, acc1, e_max, e_sum\n\n\n_USE_NVFP4_KV = use_nvfp4_kv()\nif _USE_NVFP4_KV:\n    _compute_fp8_tile = _compute_nvfp4_tile\n\n\n@triton.jit(\n    do_not_specialize=[\"seq_kv\", \"h_q\", \"index_topk\", \"sm_scale_log2\"],\n    do_not_specialize_on_alignment=[\"topk_length_ptr\"],\n)\ndef _sparse_mqa_bf16_final_kernel(",
    ),
    # 7. Fast SM120 MXFP8 decode GEMV (M <= 16) in FlashInferCutlassMxfp8LinearKernel
    (
        vllm_root / "model_executor/kernels/linear/mxfp8/flashinfer.py",
        """        replace_parameter(layer, "weight", weight.contiguous())
        replace_parameter(layer, "weight_scale", weight_scale_swizzled.contiguous())""",
        """        layer._flan_ws_linear = weight_scale_2d.view(torch.uint8).contiguous().clone()
        import vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m  # noqa: F401
        replace_parameter(layer, "weight", weight.contiguous())
        replace_parameter(layer, "weight_scale", weight_scale_swizzled.contiguous())""",
    ),
    (
        vllm_root / "model_executor/kernels/linear/mxfp8/flashinfer.py",
        """        padded_n, K = weight.shape
        N = layer.output_size_per_partition

        qa = as_quantized_activation(x, self.input_quant_key())
        if qa is not None:""",
        """        padded_n, K = weight.shape
        N = layer.output_size_per_partition

        qa = as_quantized_activation(x, self.input_quant_key())
        if qa is None and isinstance(x, torch.Tensor) and hasattr(layer, "_flan_ws_linear"):
            return torch.ops.vllm.flan_mxfp8_linear(
                x, weight, weight_scale, layer._flan_ws_linear, bias, N
            )
        if qa is not None:""",
    ),
]

for path, old, new in patches:
    text = path.read_text()
    assert old in text, f"Target not found in {path}: {old!r}"
    assert text.count(old) == 1, f"Multiple matches in {path}: {old!r}"
    path.write_text(text.replace(old, new, 1))
    print(f"Patched {path}")
