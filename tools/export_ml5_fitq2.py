#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Export abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw + BreadChonk v3 LoRA
into a self-contained vLLM Mistral-format directory for 2x RTX 5090 (TP2):

Outputs in `--out-dir`:
  - params.json (stock Mistral params with quantization=null for online MXFP8 + FITQ2)
  - tekken.json, tokenizer.json
  - consolidated-00001-of-0000N.safetensors + consolidated.safetensors.index.json
      All non-expert weights reconstructed to BF16 (with dead-neuron output_mask applied
      and chleba/breadchonk-nano-95b-lora v3.0 rsLoRA merged in FP32 onto all 88 DSA+shared targets).
  - fitq2-shards/L{NN:02d}-fitq2.safetensors (all 29 MoE layers: L03..L37 + MTP L40)
      Pre-packed TP2 output-major FITQ 2.0 pools for zero-copy boot + coalesced SM120 decode:
        w1_code, w2_code      : int32 [512]        (code_id in {3=fq2p5, 4=fq3, 5=fq3p5, 6=fq4})
        w1_tp0_pool, w1_tp1_pool : int32 [...]     (output_major [N_local/16, K/16, W] per expert)
        w1_tp_offsets         : int64 [512]        (word offset in w1_tp{rank}_pool)
        w1_srow_u             : float32 [512, 4096] (s_row * unit pre-multiplied in FP32)
        w1_suh                : float16 [768] or [512, 768]
        w1_svh                : float16 [512, 4096] (svh * output_mask already folded in)
        w2_tp0_pool, w2_tp1_pool : int32 [...]     (output_major [H/16, N_local/16, W] per expert)
        w2_tp_offsets         : int64 [512]
        w2_srow_u             : float32 [512, 768]
        w2_suh                : float16 [512, 4096]
        w2_svh                : float16 [512, 768]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def load_fitq2_loader_module(fitq2_dir: Path):
    loader_path = fitq2_dir / "mistral5_fitq2_loader.py"
    spec = importlib.util.spec_from_file_location("mistral5_fitq2_loader", str(loader_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mistral5_fitq2_loader"] = mod
    spec.loader.exec_module(mod)
    return mod


def build_sublayer_maps(pattern: str) -> tuple[list[int], dict[int, int]]:
    """Return (sublayer_to_block, block_to_mixer_sublayer)."""
    sub_to_blk: list[int] = []
    blk_to_mixer: dict[int, int] = {}
    blk = -1
    for idx, ch in enumerate(pattern):
        if ch in ("M", "*"):
            blk += 1
            blk_to_mixer[blk] = idx
        sub_to_blk.append(blk)
    return sub_to_blk, blk_to_mixer


def load_breadchonk_deltas(
    lora_dir: Path, sub_to_blk: list[int]
) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
    """Map target Mistral consolidated name (without .weight) -> (lora_A, lora_B, scale)."""
    cfg = json.loads((lora_dir / "adapter_config.json").read_text())
    default_r = int(cfg["r"])
    default_alpha = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    rank_pat = cfg.get("rank_pattern") or {}
    alpha_pat = cfg.get("alpha_pattern") or {}

    raw_a: dict[str, torch.Tensor] = {}
    raw_b: dict[str, torch.Tensor] = {}
    with safe_open(str(lora_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            stem = k.removeprefix("base_model.model.")
            if stem.endswith(".lora_A.weight"):
                raw_a[stem.removesuffix(".lora_A.weight")] = f.get_tensor(k).float()
            elif stem.endswith(".lora_B.weight"):
                raw_b[stem.removesuffix(".lora_B.weight")] = f.get_tensor(k).float()
            else:
                raise ValueError(f"Unexpected LoRA key: {k}")

    assert set(raw_a.keys()) == set(raw_b.keys()), "Mismatched lora_A/lora_B keys"
    out: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    for target in sorted(raw_a.keys()):
        # e.g. layers.5.attention.wq or layers.5.shared_experts.w1
        parts = target.split(".")
        assert parts[0] == "layers", f"Unexpected LoRA target: {target}"
        sub_idx = int(parts[1])
        blk = sub_to_blk[sub_idx]
        r = int(rank_pat.get(target, default_r))
        alpha = float(alpha_pat.get(target, default_alpha))
        scale = alpha / math.sqrt(r) if use_rslora else alpha / float(r)
        # Canonical key is indexed by logical block so it matches cleanly regardless of sublayer alias
        rest = ".".join(parts[2:])
        out[f"blk.{blk}.{rest}"] = (raw_a[target], raw_b[target], scale)
    return out


def map_non_expert_key(
    stem: str, blk_to_mixer: dict[int, int]
) -> tuple[str, str | None] | list[tuple[str, str | None]] | None:
    """Map a Fitq2ManifestReader record stem -> (mistral_consolidated_key, lora_lookup_key)."""
    # Global text weights
    if stem == "model.language_model.embed_tokens.weight":
        return ("tok_embeddings.weight", None)
    if stem == "model.language_model.norm.weight":
        return ("norm.weight", None)
    if stem == "lm_head":
        return ("output.weight", None)
    if stem == "model.language_model.wide_residual_readout.read_logit":
        return ("wide_residual_readout.read_logit", None)

    # Vision tower
    if stem == "model.vision_tower.patch_conv.weight":
        return ("mm_embeddings.vision_encoder.patch_conv.weight", None)
    if stem == "model.vision_tower.ln_pre.weight":
        return ("mm_embeddings.vision_encoder.ln_pre.weight", None)
    if stem.startswith("model.vision_tower.layers."):
        parts = stem.split(".")
        li = int(parts[3])
        rest = ".".join(parts[4:])
        vmap = {
            "attention_norm.weight": "attention_norm.weight",
            "ffn_norm.weight": "ffn_norm.weight",
            "attention.q_proj": "attention.wq.weight",
            "attention.k_proj": "attention.wk.weight",
            "attention.v_proj": "attention.wv.weight",
            "attention.o_proj": "attention.wo.weight",
            "feed_forward.w1": "feed_forward.w1.weight",
            "feed_forward.w2": "feed_forward.w2.weight",
            "feed_forward.w3": "feed_forward.w3.weight",
        }
        assert rest in vmap, f"Unmapped vision key: {stem}"
        return (f"mm_embeddings.vision_encoder.transformer.layers.{li}.{vmap[rest]}", None)

    # Multimodal projector
    if stem == "model.multi_modal_projector.patch_merger.weight":
        return ("mm_embeddings.patch_merger.merging_layer.weight", None)
    if stem == "model.multi_modal_projector.pre_mm_projector_norm.weight":
        return ("mm_embeddings.pre_mm_projector_norm.weight", None)
    if stem == "model.multi_modal_projector.w_in":
        return ("mm_embeddings.vision_language_projection.0.weight", None)
    if stem == "model.multi_modal_projector.w_out":
        return ("mm_embeddings.vision_language_projection.2.weight", None)

    # MTP non-expert weights
    if stem == "mtp.fc.weight":
        return ("mtp_linear.weight", None)
    if stem == "mtp.norm.weight":
        return ("mtp_norm.weight", None)
    if stem == "mtp.pre_fc_norm_embedding.weight":
        return ("mtp_norm_e.weight", None)
    if stem == "mtp.pre_fc_norm_hidden.weight":
        return ("mtp_norm_h.weight", None)
    if stem.startswith("mtp.layers."):
        parts = stem.split(".")
        li = int(parts[2])
        rest = ".".join(parts[3:])
        mtp_map = {
            "attention_norm.weight": "attention_norm.weight",
            "ffn_norm.weight": "ffn_norm.weight",
            "mixer.q_proj.weight": "attention.wq.weight",
            "mixer.k_proj.weight": "attention.wk.weight",
            "mixer.v_proj.weight": "attention.wv.weight",
            "mixer.o_proj.weight": "attention.wo.weight",
            "mixer.indexer_k_norm.weight": "attention.indexer.k_norm.weight",
            "mixer.indexer_k_norm.bias": "attention.indexer.k_norm.bias",
            "mixer.indexer_q_input_norm.weight": "attention.indexer.q_input_norm.weight",
            "mixer.indexer_q_input_norm.bias": "attention.indexer.q_input_norm.bias",
            "mixer.indexer_weights_proj.weight": "attention.indexer.weights_proj.weight",
            "mixer.indexer_wk.weight": "attention.indexer.wk.weight",
            "mixer.indexer_wq_b.weight": "attention.indexer.wq_b.weight",
            "ffn.gate.weight": "gate.weight",
            "ffn.router_biases": "router_biases",
            "ffn.routed_expert_down_proj.weight": "routed_expert_down_proj.weight",
            "ffn.routed_expert_norm.weight": "routed_expert_norm.weight",
            "ffn.routed_expert_up_proj.weight": "routed_expert_up_proj.weight",
            "ffn.shortcut_moe_pre_norm.weight": "shortcut_moe_pre_norm.weight",
            "ffn.shared_w1.weight": "shared_experts.w1.weight",
            "ffn.shared_w2.weight": "shared_experts.w2.weight",
        }
        assert rest in mtp_map, f"Unmapped MTP key: {stem}"
        return (f"mtp_layers.{li}.{mtp_map[rest]}", None)

    # Language model layers
    if stem.startswith("model.language_model.layers."):
        parts = stem.split(".")
        blk = int(parts[3])
        sm = blk_to_mixer[blk]
        rest = ".".join(parts[4:])
        if rest == "mixer.conv1d.weight":
            # Special split handled by caller
            return ("__SPLIT_CONV1D__" + f"layers.{sm}.attention", None)
        lmap: dict[str, tuple[str, str | None]] = {
            "attention_connection.reader.read_logit": ("attention_connection.reader.read_logit", None),
            "attention_connection.writer.retention_logit": ("attention_connection.writer.retention_logit", None),
            "attention_connection.writer.write_logit": ("attention_connection.writer.write_logit", None),
            "ffn_connection.reader.read_logit": ("ffn_connection.reader.read_logit", None),
            "ffn_connection.writer.retention_logit": ("ffn_connection.writer.retention_logit", None),
            "ffn_connection.writer.write_logit": ("ffn_connection.writer.write_logit", None),
            "attention_norm.weight": ("attention_norm.weight", None),
            "ffn_norm.weight": ("ffn_norm.weight", None),
            # GDP / DSA mixer
            "mixer.A_log": ("attention.decay.A_log", None),
            "mixer.dt_bias": ("attention.decay.dt_bias", None),
            "mixer.beta_proj.weight": ("attention.w_beta.weight", None),
            "mixer.decay_proj.weight": ("attention.w_decay.weight", None),
            "mixer.o_norm.weight": ("attention.o_norm.weight", None),
            "mixer.q_proj": ("attention.wq.weight", f"blk.{blk}.attention.wq"),
            "mixer.k_proj": ("attention.wk.weight", f"blk.{blk}.attention.wk"),
            "mixer.v_proj": ("attention.wv.weight", f"blk.{blk}.attention.wv"),
            "mixer.o_gate_proj": ("attention.wo_gate.weight", None),
            "mixer.o_proj": ("attention.wo.weight", f"blk.{blk}.attention.wo"),
            # DSA indexer
            "mixer.indexer_k_norm.weight": ("attention.indexer.k_norm.weight", None),
            "mixer.indexer_k_norm.bias": ("attention.indexer.k_norm.bias", None),
            "mixer.indexer_q_input_norm.weight": ("attention.indexer.q_input_norm.weight", None),
            "mixer.indexer_q_input_norm.bias": ("attention.indexer.q_input_norm.bias", None),
            "mixer.indexer_weights_proj.weight": ("attention.indexer.weights_proj.weight", None),
            "mixer.indexer_wk.weight": ("attention.indexer.wk.weight", None),
            "mixer.indexer_wq_b.weight": ("attention.indexer.wq_b.weight", None),
            # Dense FFN
            "ffn.w1": ("feed_forward.w1.weight", None),
            "ffn.w2": ("feed_forward.w2.weight", None),
            # MoE non-expert FFN
            "ffn.gate.weight": ("gate.weight", None),
            "ffn.router_biases": ("router_biases", None),
            "ffn.routed_expert_down_proj": ("routed_expert_down_proj.weight", None),
            "ffn.routed_expert_norm.weight": ("routed_expert_norm.weight", None),
            "ffn.routed_expert_up_proj": ("routed_expert_up_proj.weight", None),
            "ffn.shortcut_moe_pre_norm.weight": ("shortcut_moe_pre_norm.weight", None),
            "ffn.shortcut_moe_reader.read_logit": ("shortcut_moe_reader.read_logit", None),
            "ffn.shared_w1": ("shared_experts.w1.weight", f"blk.{blk}.shared_experts.w1"),
            "ffn.shared_w2": ("shared_experts.w2.weight", f"blk.{blk}.shared_experts.w2"),
        }
        assert rest in lmap, f"Unmapped layer key: {stem}"
        sub, lkey = lmap[rest]
        return (f"layers.{sm}.{sub}", lkey)

    raise ValueError(f"Unmapped manifest key: {stem}")


NAME_TO_COMPACT_CODE = {
    "fq2p5": 3,
    "fq3": 4,
    "fq3p5": 5,
    "fq4": 6,
}


def pack_moe_layer_fitq2(
    reader: Any,
    layer_idx: int,
    prefix: str,
    num_experts: int,
    out_path: Path,
) -> dict[str, Any]:
    """Pack one MoE layer (512 experts) into TP2 output-major FITQ 2.0 shard."""
    # Pre-check shapes from expert 0
    rec0_w1 = reader.records[f"{prefix}.experts.0.w1"]
    rec0_w2 = reader.records[f"{prefix}.experts.0.w2"]
    N, H = int(rec0_w1.shape[0]), int(rec0_w1.shape[1])  # 4096, 768
    H2, N2 = int(rec0_w2.shape[0]), int(rec0_w2.shape[1])
    assert (N, H) == (N2, H2) and N % 256 == 0 and H % 128 == 0
    n_local = N // 2
    tn_local = n_local // 16  # 128

    w1_codes = torch.empty((num_experts,), dtype=torch.int32)
    w2_codes = torch.empty((num_experts,), dtype=torch.int32)
    w1_offsets = torch.empty((num_experts,), dtype=torch.int64)
    w2_offsets = torch.empty((num_experts,), dtype=torch.int64)
    w1_srow_u = torch.empty((num_experts, N), dtype=torch.float32)
    w2_srow_u = torch.empty((num_experts, H), dtype=torch.float32)
    w1_svh = torch.empty((num_experts, N), dtype=torch.float16)
    w2_suh = torch.empty((num_experts, N), dtype=torch.float16)
    w2_svh = torch.empty((num_experts, H), dtype=torch.float16)

    # Check if w1 sign_in is shared across all experts
    sign_in_set = {reader.records[f"{prefix}.experts.{e}.w1"].sign_in for e in range(num_experts)}
    shared_w1_suh = len(sign_in_set) == 1
    w1_suh = (
        torch.empty((H,), dtype=torch.float16)
        if shared_w1_suh
        else torch.empty((num_experts, H), dtype=torch.float16)
    )

    w1_tp0_chunks: list[torch.Tensor] = []
    w1_tp1_chunks: list[torch.Tensor] = []
    w2_tp0_chunks: list[torch.Tensor] = []
    w2_tp1_chunks: list[torch.Tensor] = []
    w1_cursor = 0
    w2_cursor = 0
    code_hist: dict[int, int] = {}

    for e in range(num_experts):
        # W1: raw input_major [K/16, N/16, W_words] -> TP slice on dim 1 -> permute to output_major [N_local/16, K/16, W]
        p1, suh1, svh1, srow1, spec1, unit1 = reader.load_linear_components(f"{prefix}.experts.{e}.w1")
        assert spec1.name in NAME_TO_COMPACT_CODE, f"L{layer_idx} e{e} w1 unsupported code {spec1.name}"
        cid1 = NAME_TO_COMPACT_CODE[spec1.name]
        u1 = spec1.unit_f32 if unit1 is None else float(unit1)
        if p1.dtype in (torch.int16, torch.uint16):
            u32_1 = p1.contiguous().view(torch.int32)
        else:
            u32_1 = p1.contiguous().to(torch.int32)
        # [K/16=48, N/16=256, W]
        assert u32_1.shape == (H // 16, N // 16, spec1.words_u32), (
            f"L{layer_idx} e{e} w1 shape {tuple(u32_1.shape)} != {(H // 16, N // 16, spec1.words_u32)}"
        )
        # Output-major [N_local/16, K/16, W] for contiguous K-loop per warp
        tp0_1 = u32_1[:, :tn_local, :].permute(1, 0, 2).contiguous().reshape(-1)
        tp1_1 = u32_1[:, tn_local:, :].permute(1, 0, 2).contiguous().reshape(-1)
        w1_codes[e] = cid1
        w1_offsets[e] = w1_cursor
        w1_tp0_chunks.append(tp0_1)
        w1_tp1_chunks.append(tp1_1)
        w1_cursor += int(tp0_1.numel())
        w1_srow_u[e].copy_(srow1.float() * u1)
        w1_svh[e].copy_(svh1)
        if shared_w1_suh:
            if e == 0:
                w1_suh.copy_(suh1)
        else:
            w1_suh[e].copy_(suh1)

        # W2: raw input_major [N/16, H/16, W_words] -> TP slice on dim 0 -> permute to output_major [H/16, N_local/16, W]
        p2, suh2, svh2, srow2, spec2, unit2 = reader.load_linear_components(f"{prefix}.experts.{e}.w2")
        assert spec2.name in NAME_TO_COMPACT_CODE, f"L{layer_idx} e{e} w2 unsupported code {spec2.name}"
        cid2 = NAME_TO_COMPACT_CODE[spec2.name]
        u2 = spec2.unit_f32 if unit2 is None else float(unit2)
        if p2.dtype in (torch.int16, torch.uint16):
            u32_2 = p2.contiguous().view(torch.int32)
        else:
            u32_2 = p2.contiguous().to(torch.int32)
        assert u32_2.shape == (N // 16, H // 16, spec2.words_u32), (
            f"L{layer_idx} e{e} w2 shape {tuple(u32_2.shape)} != {(N // 16, H // 16, spec2.words_u32)}"
        )
        tp0_2 = u32_2[:tn_local, :, :].permute(1, 0, 2).contiguous().reshape(-1)
        tp1_2 = u32_2[tn_local:, :, :].permute(1, 0, 2).contiguous().reshape(-1)
        w2_codes[e] = cid2
        w2_offsets[e] = w2_cursor
        w2_tp0_chunks.append(tp0_2)
        w2_tp1_chunks.append(tp1_2)
        w2_cursor += int(tp0_2.numel())
        w2_srow_u[e].copy_(srow2.float() * u2)
        w2_suh[e].copy_(suh2)
        w2_svh[e].copy_(svh2)

        code_hist[cid1] = code_hist.get(cid1, 0) + 1

    assert torch.isfinite(w1_srow_u).all() and torch.isfinite(w2_srow_u).all()
    w1_tp0_pool = torch.cat(w1_tp0_chunks)
    w1_tp1_pool = torch.cat(w1_tp1_chunks)
    w2_tp0_pool = torch.cat(w2_tp0_chunks)
    w2_tp1_pool = torch.cat(w2_tp1_chunks)

    tmp_path = out_path.with_suffix(".safetensors.tmp")
    save_file(
        {
            "w1_code": w1_codes,
            "w2_code": w2_codes,
            "w1_tp_offsets": w1_offsets,
            "w2_tp_offsets": w2_offsets,
            "w1_tp0_pool": w1_tp0_pool,
            "w1_tp1_pool": w1_tp1_pool,
            "w2_tp0_pool": w2_tp0_pool,
            "w2_tp1_pool": w2_tp1_pool,
            "w1_srow_u": w1_srow_u,
            "w2_srow_u": w2_srow_u,
            "w1_suh": w1_suh,
            "w1_svh": w1_svh,
            "w2_suh": w2_suh,
            "w2_svh": w2_svh,
        },
        str(tmp_path),
        metadata={
            "format": "fitq2_tp2_outmajor",
            "layer": str(layer_idx),
            "num_experts": str(num_experts),
            "hidden_size": str(H),
            "intermediate_size": str(N),
            "rot_in": "128",
            "rot_out": "128",
            "shared_w1_suh": "1" if shared_w1_suh else "0",
        },
    )
    tmp_path.replace(out_path)
    return {
        "layer": layer_idx,
        "bytes": out_path.stat().st_size,
        "w1_words_per_rank": w1_cursor,
        "w2_words_per_rank": w2_cursor,
        "shared_w1_suh": shared_w1_suh,
        "code_hist": code_hist,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fitq2-dir", type=Path, required=True)
    ap.add_argument("--meta-dir", type=Path, required=True)
    ap.add_argument("--lora-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--skip-non-experts", action="store_true")
    ap.add_argument("--skip-experts", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-shard-gb", type=float, default=4.5)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = args.out_dir / "fitq2-shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    mod = load_fitq2_loader_module(args.fitq2_dir)
    reader = mod.Fitq2ManifestReader(args.fitq2_dir)

    # Cache open safetensors handles per (shard_path, framework) to avoid re-parsing
    # multi-MB JSON headers 60,000 times (~25x faster MoE export!).
    _open_handles: dict[tuple[Path, str], Any] = {}

    def _fast_read(key: str, *, use_torch: bool = False) -> Any:
        sp = reader._key_to_shard.get(key)
        if sp is None:
            raise KeyError(f"Shard missing tensor key {key!r} in {reader.root}")
        fw = "pt" if use_torch else "numpy"
        ck = (sp, fw)
        h = _open_handles.get(ck)
        if h is None:
            h = safe_open(str(sp), framework=fw, device="cpu")
            _open_handles[ck] = h
        return h.get_tensor(key)

    reader._read_key_numpy_or_torch = _fast_read

    # 1. Write params.json (quantization=null -> clean BF16 trunk + online MXFP8 + FITQ2 MoE) & tokenizers
    params = json.loads((args.meta_dir / "params.json").read_text())
    sub_to_blk, blk_to_mixer = build_sublayer_maps(params["hybrid_layer_pattern"])
    params_out = dict(params)
    params_out["quantization"] = None
    (args.out_dir / "params.json").write_text(json.dumps(params_out, indent=2) + "\n")
    for fn in ("tekken.json", "tokenizer.json"):
        src = args.meta_dir / fn
        if src.is_file():
            shutil.copy2(src, args.out_dir / fn)
        elif (args.fitq2_dir / fn).is_file():
            shutil.copy2(args.fitq2_dir / fn, args.out_dir / fn)
    print(f"[{time.time()-t0:5.1f}s] Wrote params.json + tokenizer files", flush=True)

    # 2. Export all non-expert weights to Mistral consolidated BF16 safetensors (+ BreadChonk v3 LoRA merge)
    if not args.skip_non_experts:
        lora_deltas = load_breadchonk_deltas(args.lora_dir, sub_to_blk) if args.lora_dir else {}
        matched_lora: set[str] = set()
        lora_rel_norms: list[float] = []

        # Collect all non-expert, non-sign, non-output_mask records
        # (Note: Fitq2ManifestReader already popped *.pre_mask -> stem and kept *.output_mask as exact)
        non_exp_stems = sorted(
            stem
            for stem, rec in reader.records.items()
            if rec.kind != "signs"
            and not stem.endswith(".output_mask")
            and ".experts." not in stem
        )
        print(f"[{time.time()-t0:5.1f}s] Reconstructing {len(non_exp_stems)} non-expert tensors...", flush=True)

        max_shard_bytes = int(args.max_shard_gb * (1024**3))
        cur_tensors: dict[str, torch.Tensor] = {}
        cur_bytes = 0
        shard_files: list[tuple[str, list[str]]] = []
        total_bytes = 0

        def flush_shard() -> None:
            nonlocal cur_tensors, cur_bytes
            if not cur_tensors:
                return
            idx = len(shard_files) + 1
            tmp_name = f".consolidated-tmp-{idx:05d}.safetensors"
            save_file(cur_tensors, str(args.out_dir / tmp_name), metadata={"format": "pt"})
            shard_files.append((tmp_name, list(cur_tensors.keys())))
            print(
                f"[{time.time()-t0:5.1f}s] Flushed non-expert shard {idx} "
                f"({len(cur_tensors)} tensors, {cur_bytes / 1e9:.2f} GB)",
                flush=True,
            )
            cur_tensors = {}
            cur_bytes = 0

        def emit(name: str, tensor: torch.Tensor) -> None:
            nonlocal cur_bytes, total_bytes
            t = tensor.contiguous()
            nbytes = t.numel() * t.element_size()
            if cur_bytes > 0 and cur_bytes + nbytes > max_shard_bytes:
                flush_shard()
            assert name not in cur_tensors, f"Duplicate output key: {name}"
            cur_tensors[name] = t
            cur_bytes += nbytes
            total_bytes += nbytes

        for i, stem in enumerate(non_exp_stems):
            rec = reader.records[stem]
            mapped = map_non_expert_key(stem, blk_to_mixer)
            assert mapped is not None
            out_name, lora_key = mapped

            if rec.kind == "exact":
                w = reader.load_exact_tensor(stem)
                if w.dtype == torch.float16:
                    w = w.to(torch.bfloat16)
                if out_name.startswith("__SPLIT_CONV1D__"):
                    base_p = out_name.removeprefix("__SPLIT_CONV1D__")
                    assert tuple(w.shape) == (16896, 1, 4), f"Unexpected conv1d shape {w.shape}"
                    w2d = w.squeeze(1)
                    emit(f"{base_p}.q_conv1d.weight", w2d[0:3072])
                    emit(f"{base_p}.k_conv1d.weight", w2d[3072:12288])
                    emit(f"{base_p}.v_conv1d.weight", w2d[12288:16896])
                    continue
            else:
                payload, suh, svh, srow, spec, unit = reader.load_linear_components(stem)
                w_f32 = mod.reconstruct_fitq2_tiles_torch(
                    payload,
                    spec.code_id,
                    srow=srow,
                    suh=suh,
                    svh=svh,
                    unit=unit,
                    apply_hadamard=True,
                    out_dtype=torch.float32,
                )
                if lora_key is not None and lora_key in lora_deltas:
                    la, lb, scale = lora_deltas[lora_key]
                    delta = (lb @ la) * scale
                    assert delta.shape == w_f32.shape, (
                        f"LoRA shape mismatch for {lora_key}: {delta.shape} vs {w_f32.shape}"
                    )
                    rel = float(delta.norm() / w_f32.norm().clamp(min=1e-12))
                    lora_rel_norms.append(rel)
                    w_f32 = w_f32 + delta
                    matched_lora.add(lora_key)
                w = w_f32.to(torch.bfloat16)

            emit(out_name, w)
            if (i + 1) % 200 == 0:
                print(f"[{time.time()-t0:5.1f}s]   non-experts: {i+1}/{len(non_exp_stems)}", flush=True)

        flush_shard()

        if args.lora_dir is not None:
            missing = sorted(set(lora_deltas.keys()) - matched_lora)
            assert not missing, f"Unmatched BreadChonk LoRA keys ({len(missing)}): {missing[:10]}"
            print(
                f"[{time.time()-t0:5.1f}s] BreadChonk v3 rsLoRA merged cleanly: "
                f"{len(matched_lora)}/{len(lora_deltas)} targets, "
                f"rel-norm min={min(lora_rel_norms):.4f} med={float(np.median(lora_rel_norms)):.4f} "
                f"max={max(lora_rel_norms):.4f}",
                flush=True,
            )

        # Finalize shard filenames and write consolidated.safetensors.index.json
        n_shards = len(shard_files)
        weight_map: dict[str, str] = {}
        for idx, (tmp_name, keys) in enumerate(shard_files, 1):
            final_name = f"consolidated-{idx:05d}-of-{n_shards:05d}.safetensors"
            (args.out_dir / tmp_name).replace(args.out_dir / final_name)
            for k in keys:
                weight_map[k] = final_name
        index_obj = {
            "metadata": {"total_size": total_bytes},
            "weight_map": weight_map,
        }
        (args.out_dir / "consolidated.safetensors.index.json").write_text(
            json.dumps(index_obj, indent=2) + "\n"
        )
        print(
            f"[{time.time()-t0:5.1f}s] Non-expert export done: {len(weight_map)} tensors "
            f"across {n_shards} shards ({total_bytes / 1e9:.2f} GB)",
            flush=True,
        )

    # 3. Export all 29 MoE layers (28 main L03..L37 + MTP L40) to TP2 output-major FITQ 2.0 shards
    if not args.skip_experts:
        moe_layers: list[tuple[int, str]] = []
        main_layers = sorted(
            {
                int(k.split(".")[3])
                for k in reader.records
                if k.startswith("model.language_model.layers.") and k.endswith(".ffn.experts.0.w2")
            }
        )
        for L in main_layers:
            moe_layers.append((L, f"model.language_model.layers.{L}.ffn"))
        if "mtp.layers.0.ffn.experts.0.w2" in reader.records:
            moe_layers.append((40, "mtp.layers.0.ffn"))
        print(
            f"[{time.time()-t0:5.1f}s] Packing {len(moe_layers)} FITQ 2.0 MoE layers "
            f"({[L for L, _ in moe_layers]})...",
            flush=True,
        )

        total_moe_bytes = 0
        for L, pref in moe_layers:
            out_p = shards_dir / f"L{L:02d}-fitq2.safetensors"
            if args.resume and out_p.is_file():
                sz = out_p.stat().st_size
                total_moe_bytes += sz
                print(f"[{time.time()-t0:5.1f}s]   L{L:02d} -> {out_p.name} (cached {sz / 1e9:.3f} GB)", flush=True)
                continue
            info = pack_moe_layer_fitq2(reader, L, pref, 512, out_p)
            total_moe_bytes += info["bytes"]
            print(
                f"[{time.time()-t0:5.1f}s]   L{L:02d} -> {out_p.name} "
                f"({info['bytes'] / 1e9:.3f} GB, shared_suh={info['shared_w1_suh']}, "
                f"codes={info['code_hist']})",
                flush=True,
            )
        print(
            f"[{time.time()-t0:5.1f}s] All {len(moe_layers)} MoE shards done: "
            f"{total_moe_bytes / 1e9:.2f} GB total ({total_moe_bytes / 2 / 1e9:.2f} GB/GPU)",
            flush=True,
        )


if __name__ == "__main__":
    main()
