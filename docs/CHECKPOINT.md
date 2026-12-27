# Preparing and switching checkpoints

By default, this recipe serves an exported Mistral-format checkpoint (`~47 GB` on disk: `12.6 GB` BF16 non-expert trunk + `34 GB` pre-packed TP=2 FITQ 2.0 routed-expert shards) assembled from three pinned Hugging Face repositories:

- FITQ 2.0 3.15 bpw quantized weights: [abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw) at commit `5635400964cc8f278d1d2ea9c03d441e66a5d241`
- Mistral format metadata (`params.json`, `tekken.json`): [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) at commit `001e8a39c5a0559a4da5683056bcc5547f0a2a18`
- BreadChonk v3 rsLoRA adapter: [chleba/breadchonk-nano-95b-lora](https://huggingface.co/chleba/breadchonk-nano-95b-lora) at commit `65b79484bf5e30dfce7974b56f739c64711433ff`

## Download and export

Copy `scripts/host.env.example` to `scripts/host.env`, set `RAW_FITQ2_DIR`, `RAW_META_DIR`, `RAW_LORA_DIR`, and `MODEL_DIR`, then run `scripts/fetch.sh`:

```sh
cp scripts/host.env.example scripts/host.env
. scripts/host.env
scripts/fetch.sh
```

`scripts/fetch.sh` downloads the pinned revisions via `hf download` and runs [tools/export_ml5_fitq2.py](../tools/export_ml5_fitq2.py), which:

1. Writes `params.json` with `"quantization": null` alongside `tekken.json` and `tokenizer.json`.
2. Reconstructs all non-expert trunk weights (DSA attention, Gated DeltaNet layers, shared experts, Pixtral vision encoder, `embed_tokens`, `lm_head`, and MTP head) to BF16 with dead-neuron `output_mask` folded in, and merges the BreadChonk v3 rsLoRA deltas in FP32 onto all 88 DSA and shared-expert targets into `consolidated-00001-of-00003.safetensors` through `consolidated-00003-of-00003.safetensors` (`12.6 GB`).
3. Pre-packs all 29 MoE layers (`L03`–`L37` plus MTP `L40`) into TP=2 output-major FITQ 2.0 pools (`w1_tp0_pool`, `w1_tp1_pool`, `w2_tp0_pool`, `w2_tp1_pool`, per-expert `code_id` in `{fq2p5, fq3, fq3p5, fq4}`, FP32 `s_row * unit`, and FP16 Hadamard signs with `output_mask` folded into `w1_svh`) under `MODEL_DIR/fitq2-shards/` (`34 GB`).

Passing `FETCH_ONLY=1 scripts/fetch.sh` downloads the upstream repositories without running the exporter. Adding `--resume` to `tools/export_ml5_fitq2.py` resumes an interrupted shard export.

## Serving without BreadChonk v3

To export the base FITQ 2.0 3.15 bpw checkpoint without merging BreadChonk v3 (`0.0149` KL against stock MXFP4 vs `0.0182` with BreadChonk v3; [base FITQ 2.0 KL](../bench/results/20261226T223643Z-nemochonk-r2-fitq2/kl.json)), omit `--lora-dir`:

```sh
python3 tools/export_ml5_fitq2.py \
  --fitq2-dir "$RAW_FITQ2_DIR" \
  --meta-dir "$RAW_META_DIR" \
  --out-dir /models/nemochonk-nano-fitq2-base
```

Then point `MODEL_DIR` in `scripts/host.env` at `/models/nemochonk-nano-fitq2-base`.
