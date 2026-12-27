#!/usr/bin/env python3
"""Delta patch on top of nemochonk-vllm:day0 to wire FlanFitq2MoEMethod (incl. MTP L40)
and FlanOnlineMxfp8LinearMethod on BF16-trunk checkpoints (MistralBf16Mxfp4Mxfp8RoutedExpertsConfig)."""
from pathlib import Path
import sysconfig

vllm_root = Path(sysconfig.get_paths()["purelib"]) / "vllm"
base = vllm_root / "models/mistral/mistral_large5/nvidia"

patches = [
    # 1. Wire FlanFitq2MoEMethod in MistralModelOptMxfp4Mxfp8RoutedExpertsConfig.get_quant_method
    (
        base / "mxfp4_routed_experts.py",
        """        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            FlanCpuUvaEmbeddingMethod,
            FlanFitqMoEMethod,
            FlanOnlineMxfp8LinearMethod,
            flan_fitq_layer_path,
            use_cpu_embed,
            use_online_mxfp8_gdp,
            use_online_mxfp8_vision,
        )""",
        """        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            FlanCpuUvaEmbeddingMethod,
            FlanFitq2MoEMethod,
            FlanFitqMoEMethod,
            FlanOnlineMxfp8LinearMethod,
            flan_fitq_layer_path,
            use_cpu_embed,
            use_online_mxfp8_gdp,
            use_online_mxfp8_trunk,
            use_online_mxfp8_vision,
        )""",
    ),
    (
        base / "mxfp4_routed_experts.py",
        """        if isinstance(layer, RoutedExperts) and not self.is_layer_excluded(prefix):
            fitq_shard = flan_fitq_layer_path(prefix)
            if fitq_shard is not None:
                return FlanFitqMoEMethod(moe=layer.moe_config, shard_path=fitq_shard)""",
        """        if isinstance(layer, RoutedExperts) and not self.is_layer_excluded(prefix):
            fitq_shard = flan_fitq_layer_path(prefix)
            if fitq_shard is not None:
                if fitq_shard.endswith("-fitq2.safetensors"):
                    return FlanFitq2MoEMethod(moe=layer.moe_config, shard_path=fitq_shard)
                return FlanFitqMoEMethod(moe=layer.moe_config, shard_path=fitq_shard)""",
    ),
    # 2. Wire online MXFP8 (GDP/latent, vision, and trunk DSA/dense/shared/indexer) in
    #    MistralBf16Mxfp4Mxfp8RoutedExpertsConfig.get_quant_method (used when quantization=null)
    (
        base / "mxfp4_routed_experts.py",
        """    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase | ParallelLMHead):
            return UnquantizedLinearMethod()
        return super().get_quant_method(layer, prefix)""",
        """    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            FlanOnlineMxfp8LinearMethod,
            use_online_mxfp8_gdp,
            use_online_mxfp8_trunk,
            use_online_mxfp8_vision,
        )
        if isinstance(layer, LinearBase) and not isinstance(layer, ParallelLMHead):
            if use_online_mxfp8_gdp() and prefix.endswith(
                (".wqkv_gate", ".o_proj", ".routed_expert_down_proj", ".routed_expert_up_proj")
            ):
                return FlanOnlineMxfp8LinearMethod()
            if use_online_mxfp8_vision() and "vision_encoder.transformer.layers." in prefix:
                return FlanOnlineMxfp8LinearMethod()
            if use_online_mxfp8_trunk() and prefix.endswith(
                (
                    ".qkv_proj",
                    ".mlp.w1",
                    ".mlp.w2",
                    ".shared_experts.w1",
                    ".shared_experts.w2",
                    ".indexer.wq_b",
                )
            ):
                return FlanOnlineMxfp8LinearMethod()
            return UnquantizedLinearMethod()
        if isinstance(layer, ParallelLMHead):
            return UnquantizedLinearMethod()
        return super().get_quant_method(layer, prefix)""",
    ),
    # 3. Recognize FlanFitq2MoEMethod in model.py _linear_precision_sets_for_module
    (
        base / "model.py",
        """    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import FlanFitqMoEMethod""",
        """    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import FlanFitq2MoEMethod, FlanFitqMoEMethod""",
    ),
    (
        base / "model.py",
        """        elif isinstance(module, RoutedExperts) and isinstance(
            getattr(module, "quant_method", None),
            FlanFitqMoEMethod,
        ):""",
        """        elif isinstance(module, RoutedExperts) and isinstance(
            getattr(module, "quant_method", None),
            (FlanFitqMoEMethod, FlanFitq2MoEMethod),
        ):""",
    ),
    # 4. Pass quant_config into Pixtral VisionTransformer so FLAN_ML5_ONLINE_MXFP8_VISION=1
    #    actually quantizes the 30 vision layers to MXFP8 (~1.5 GiB/GPU VRAM saved!).
    (
        vllm_root / "model_executor/models/pixtral.py",
        """        with self._mark_tower_model(vllm_config, "image"):
            self.vision_encoder = VisionTransformer(
                self.vision_args,
                prefix=maybe_prefix(prefix, "vision_encoder"),
            )""",
        """        with self._mark_tower_model(vllm_config, "image"):
            self.vision_encoder = VisionTransformer(
                self.vision_args,
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "vision_encoder"),
            )""",
    ),
]

for path, old, new in patches:
    text = path.read_text()
    assert old in text, f"Target not found in {path}: {old!r}"
    assert text.count(old) == 1, f"Multiple matches in {path}: {old!r}"
    path.write_text(text.replace(old, new, 1))
    print(f"Patched {path}")
