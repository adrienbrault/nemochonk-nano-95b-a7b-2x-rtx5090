#!/usr/bin/env python3
"""Wave B1 lossless stack optimizations on top of nemochonk-vllm:r2-fitq2:
1. FlashInfer PCIe IPC AllReduce: add dim 768 (fixes 31 silent PYNCCL latent-MoE ARs/step).
2. FlashInfer Cake GDP FP32 decode on SM120 (sm_120a) -> unlocks Cake GDP + Triton gdn_decode_prep.
3. RoutedMoEOverlap support for FlanFitq2MoEMethod (env-gated: VLLM_MISTRAL_ROUTED_MOE_OVERLAP=1).
4. flan_ml5_1m.py: experts_cls property, M <= 128 decode dispatch, sorted_pos prefill weight fix.
"""
import copy
import json
from pathlib import Path
import sysconfig

sp = Path(sysconfig.get_paths()["purelib"])
vllm_root = sp / "vllm"

# 1. Patch flashinfer_pcie_ipc_all_reduce.py to support hidden_dims = [hidden_dim, 768]
pcie_py = vllm_root / "distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py"
txt = pcie_py.read_text()
old_setup = """        self.hidden_dim = int(hidden_dim)
        self.dtype = dtype
        max_numel = batches[-1] * self.hidden_dim
        workspace = flashinfer_comm.PcieIpcAllReduceWorkspace(
            group=self.group,
            max_numel=max_numel,
            dtype=dtype,
            tune_batches=batches,
            tune_cache=str(tune_cache),
        )
        self.workspace = workspace

        # tune() reuses a complete persisted cache and profiles only cache
        # misses. It is deliberately mandatory: FlashInfer's seed policy was
        # substantially slower than NCCL for the target TP4 decode workload.
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        workspace.tune(
            [self.hidden_dim],
            dtype=dtype,
            tune_group=self.tune_group,
        )
        workspace.prepare([(batch, self.hidden_dim) for batch in batches], dtype=dtype)"""

new_setup = """        self.hidden_dim = int(hidden_dim)
        extra_dims = [768] if self.hidden_dim == 3072 else []
        self.hidden_dims = tuple([self.hidden_dim, *extra_dims])
        self.dtype = dtype
        max_numel = batches[-1] * self.hidden_dim
        workspace = flashinfer_comm.PcieIpcAllReduceWorkspace(
            group=self.group,
            max_numel=max_numel,
            dtype=dtype,
            tune_batches=batches,
            tune_cache=str(tune_cache),
        )
        self.workspace = workspace

        # tune() reuses a complete persisted cache and profiles only cache
        # misses. It is deliberately mandatory: FlashInfer's seed policy was
        # substantially slower than NCCL for the target TP4 decode workload.
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        workspace.tune(
            list(self.hidden_dims),
            dtype=dtype,
            tune_group=self.tune_group,
        )
        workspace.prepare(
            [(batch, d) for d in self.hidden_dims for batch in batches],
            dtype=dtype,
        )"""
assert old_setup in txt, "pcie setup hunk not found"
txt = txt.replace(old_setup, new_setup, 1)

old_should = """            and inp.dim() == 2
            and inp.shape[1] == self.hidden_dim"""
new_should = """            and inp.dim() == 2
            and inp.shape[1] in getattr(self, "hidden_dims", (self.hidden_dim,))"""
assert old_should in txt, "pcie should_use hunk not found"
txt = txt.replace(old_should, new_should, 1)
pcie_py.write_text(txt)
print("Patched", pcie_py)

# 2. Patch FlashInfer cake_gdp_backend (cake_jit.py + build.json) for sm_120a FP32 decode routes
cake_dir = sp / "flashinfer/cake_gdp_backend"
cake_jit_py = cake_dir / "cake_jit.py"
cj_txt = cake_jit_py.read_text()
sm120_hook = """
# --- FLAN SM120 FP32 Cake GDP decode enablement (clones sm_90a FP32 decode routes only) ---
def _enable_flan_sm120_cake_gdp_decode() -> None:
    import copy as _copy
    if (12, 0) in ARCH_BY_CAPABILITY:
        return
    ARCH_BY_CAPABILITY[(12, 0)] = "sm_120a"
    global ARCHES
    if "sm_120a" not in ARCHES:
        ARCHES = tuple(ARCHES) + ("sm_120a",)
    ROUTES["sm_120a"] = {
        k: [n for n in v if MODULES[n]["build"].get("state_dtype", "f32") == "f32"]
        for k, v in ROUTES["sm_90a"].items()
        if k.startswith("decode_")
    }
    dec_names = {n for v in ROUTES["sm_120a"].values() for n in v}
    for name in dec_names:
        rec = MODULES[name]
        if "sm_120a" not in rec["arches"]:
            rec["arches"] = list(rec["arches"]) + ["sm_120a"]
        rule = rec.get("select_rule")
        if isinstance(rule, list):
            for cell in rule:
                if isinstance(cell, dict) and "sm_90a" in (cell.get("arches") or []):
                    if "sm_120a" not in cell["arches"]:
                        cell["arches"] = list(cell["arches"]) + ["sm_120a"]
        elif isinstance(rule, dict) and "sm_90a" in (rule.get("arches") or []):
            if "sm_120a" not in rule["arches"]:
                rule["arches"] = list(rule["arches"]) + ["sm_120a"]

_enable_flan_sm120_cake_gdp_decode()
"""
if "_enable_flan_sm120_cake_gdp_decode" not in cj_txt:
    cake_jit_py.write_text(cj_txt + sm120_hook)
print("Patched", cake_jit_py)

# Patch build.json to add sm_120a arch_flags + cloned sm_90a decode library entries
build_json = cake_dir / "build.json"
doc = json.loads(build_json.read_text())
doc["arch_flags"]["sm_120a"] = ["-gencode=arch=compute_120a,code=sm_120a"]
import flashinfer.cake_gdp_backend.cake_jit as _cj
dec_names = {n for v in _cj.ROUTES["sm_120a"].values() for n in v}
existing = {e["name"] for e in doc["libraries"]}
added = 0
for e in list(doc["libraries"]):
    if e["arch"] == "sm_90a" and any(e["name"].startswith(dn + "_") for dn in dec_names):
        ne = copy.deepcopy(e)
        ne["arch"] = "sm_120a"
        ne["name"] = e["name"][:-len("_sm_90a")] + "_sm_120a"
        ne["path"] = "aot/" + ne["name"] + ".so"
        if ne["name"] not in existing:
            doc["libraries"].append(ne)
            existing.add(ne["name"])
            added += 1
build_json.write_text(json.dumps(doc, indent=2))
print(f"Patched {build_json} (+{added} sm_120a decode entries)")

# 3. Patch routed_moe_overlap.py to support FlanFitq2MoEMethod
overlap_py = vllm_root / "models/mistral/mistral_large5/nvidia/routed_moe_overlap.py"
otxt = overlap_py.read_text()

o1_old = """CONFIGS_DIR = Path(__file__).with_name("routed_moe_overlap_configs")
_SUPPORTED_EXPERTS = (FlashInferCuteDSLMxfp4Experts,)"""
o1_new = """try:
    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
        FlanFitq2MoEMethod,
    )
    _FLAN_FITQ_EXPERTS: tuple[type, ...] = (FlanFitq2MoEMethod,)
except ImportError:
    _FLAN_FITQ_EXPERTS = ()

CONFIGS_DIR = Path(__file__).with_name("routed_moe_overlap_configs")
_SUPPORTED_EXPERTS = (FlashInferCuteDSLMxfp4Experts, *_FLAN_FITQ_EXPERTS)"""
assert o1_old in otxt
otxt = otxt.replace(o1_old, o1_new, 1)

o2_old = """    if not path.is_file():
        logger.warning_once(
            "Routed MoE side stream disabled: no overlap config %s.", path
        )
        return None"""
o2_new = """    if not path.is_file():
        if experts_cls in _FLAN_FITQ_EXPERTS:
            side_ar_max = int(
                os.getenv("FLAN_ML5_MOE_OVERLAP_SIDE_AR_MAX_TOKENS", "0")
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
        return None"""
assert o2_old in otxt
otxt = otxt.replace(o2_old, o2_new, 1)

o3_old = """            self._launch(
                shortcut, True, num_tokens <= self.policy.side_all_reduce_max_tokens
            )"""
o3_new = """            use_side_prologue = not (
                isinstance(self.runner._quant_method, _FLAN_FITQ_EXPERTS)
                and os.getenv("FLAN_ML5_MOE_OVERLAP_MAIN_PROLOGUE", "0") == "1"
            )
            self._launch(
                shortcut,
                use_side_prologue,
                num_tokens <= self.policy.side_all_reduce_max_tokens,
            )"""
assert o3_old in otxt
otxt = otxt.replace(o3_old, o3_new, 1)

o4_old = """        # Main-stream allocations that the side stream reads.
        self.keep = prologue_inputs"""
o4_new = """        if (
            isinstance(self.runner._quant_method, _FLAN_FITQ_EXPERTS)
            and not torch.cuda.is_current_stream_capturing()
            and shortcut.shape[0] > 128
        ):
            assert not side_prologue and not side_epilogue
            self.pending = self.runner(routed_input, router_logits)
            self.join_event.record(current_stream())
            return
        # Main-stream allocations that the side stream reads.
        self.keep = prologue_inputs"""
assert o4_old in otxt
otxt = otxt.replace(o4_old, o4_new, 1)

o5_old = """        quant_method = self.runner._quant_method
        kernel = quant_method.moe_kernel
        experts = None if kernel is None else kernel.fused_experts"""
o5_new = """        quant_method = self.runner._quant_method
        kernel = getattr(quant_method, "moe_kernel", None)
        experts = quant_method if kernel is None else kernel.fused_experts"""
assert o5_old in otxt
otxt = otxt.replace(o5_old, o5_new, 1)

overlap_py.write_text(otxt)
print("Patched", overlap_py)

# 4. Patch flan_ml5_1m.py: experts_cls + is_monolithic, M <= 128 decode dispatch, sorted_pos fix,
#    expose_input_quant_key for fused WideResidual MXFP8 quant at M > MAX_M, and zero-SFU bit-exact _e2m1_dequant
flan_py = vllm_root / "models/mistral/mistral_large5/nvidia/flan_ml5_1m.py"
ftxt = flan_py.read_text()
f1_old = '''class FlanFitq2MoEMethod(FusedMoEMethodBase):
    """Serve Mistral 5 non-gated routed experts (incl. MTP L40) from FITQ 2.0 mixed-code shards on SM120."""'''
f1_new = '''class FlanFitq2MoEMethod(FusedMoEMethodBase):
    """Serve Mistral 5 non-gated routed experts (incl. MTP L40) from FITQ 2.0 mixed-code shards on SM120."""

    @property
    def experts_cls(self) -> type:
        return type(self)

    @property
    def is_monolithic(self) -> bool:
        return False'''
assert f1_old in ftxt
ftxt = ftxt.replace(f1_old, f1_new, 1)
ftxt = ftxt.replace("if m_total < 64:", "if m_total <= 128:", 1)
ftxt = ftxt.replace(
    "sorted_wts = flat_wts.index_select(0, sort_idx)",
    "sorted_wts = flat_wts.index_select(0, sorted_pos)",
)

f2_old = """        self.kernel.process_weights_after_loading(layer)"""
f2_new = """        self.kernel.process_weights_after_loading(layer)
        from vllm.model_executor.layers.fusion.quant_activation import (
            expose_input_quant_key,
        )
        expose_input_quant_key(layer, self.kernel)"""
assert f2_old in ftxt, "FlanOnlineMxfp8LinearMethod hook not found"
ftxt = ftxt.replace(f2_old, f2_new, 1)

f3_old = """@triton.jit
def _e2m1_dequant(nib):
    sign = tl.where((nib & 8) != 0, -1.0, 1.0)
    exp = (nib >> 1) & 3
    mant = (nib & 1).to(tl.float32)
    val = tl.where(exp == 0, mant * 0.5, (1.0 + mant * 0.5) * tl.exp2((exp - 1).to(tl.float32)))
    return sign * val"""
f3_new = """@triton.jit
def _e2m1_dequant(nib):
    n = nib.to(tl.int32)
    m = n & 7
    mag = tl.where(m <= 1, m * 0x3F000000, (m + 252) << 22)
    bits = mag | ((n & 8) << 28)
    return bits.to(tl.float32, bitcast=True)"""
if f3_old in ftxt:
    ftxt = ftxt.replace(f3_old, f3_new, 1)
    print("Patched zero-SFU _e2m1_dequant")
flan_py.write_text(ftxt)
print("Patched", flan_py)

# 5. Patch wide_residual.py: gate fused MXFP8 quant on M > FLAN_ML5_FAST_MXFP8_MAX_M
wr_py = vllm_root / "models/mistral/mistral_large5/nvidia/wide_residual.py"
wtxt = wr_py.read_text()
w_old = """    quantize = [
        r.linear is not None
        and weight.dtype == torch.bfloat16
        and weight.shape[0] % 128 == 0
        and get_input_quant_key(r.linear) == kMxfp8Dynamic
        for r in reads
    ]"""
w_new = """    import os as _os
    _fast_gemv_max_m = (
        int(_os.environ.get("FLAN_ML5_FAST_MXFP8_MAX_M", "8"))
        if _os.environ.get("FLAN_ML5_FAST_MXFP8_GEMV", "0") == "1"
        else 0
    )
    _allow_fused_quant = streams.shape[0] > _fast_gemv_max_m
    quantize = [
        _allow_fused_quant
        and r.linear is not None
        and weight.dtype == torch.bfloat16
        and weight.shape[0] % 128 == 0
        and get_input_quant_key(r.linear) == kMxfp8Dynamic
        for r in reads
    ]"""
assert w_old in wtxt, "wide_residual quantize hunk not found"
wtxt = wtxt.replace(w_old, w_new, 1)
wr_py.write_text(wtxt)
print("Patched", wr_py)
