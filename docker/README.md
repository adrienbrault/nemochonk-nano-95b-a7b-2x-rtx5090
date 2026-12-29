<!-- SPDX-License-Identifier: MIT -->

# Docker build and SM120 overlays

`docker/Dockerfile` builds the serving image in ordered stages on top of the pinned vLLM nightly base (`vllm/vllm-openai@sha256:962500dbd74500dcedbb3fa25ade51912e33fe06794fb2dc58b2432acf5ae344`) and Mistral's vLLM preview tree (`mistral/Mistral5-NemoChonk-Preview@16916ca8d880553d3fa46e40715654c1b6d2f2c3`). Every stage checks its source inputs against `docker/SHA256SUMS` before compiling or patching.

## Prebuilt image (GHCR)

The qualified `r20-waveb14` image is published to GHCR under both `:2026-12-29-r20-waveb14` and `:latest` ([publish record](../bench/results/20261229T050759Z-nemochonk-r20-waveb14/publish.json)):

```sh
docker pull ghcr.io/adrienbrault/nemochonk-nano-95b-a7b-2x-rtx5090@sha256:4ac51a8e330098da11308feecb6dd82bfa5008ae34353d339d1ea38e680f64f1
```

## Build from source

```sh
docker build --target r20-waveb14 -t nemochonk-vllm:r20-waveb14 docker/
```

To build earlier rollback targets (`r19-waveb13`, `r18-waveb12`, `r17-waveb11`, or the pre-Wave-B `r2-fitq2` baseline):

```sh
docker build --target r19-waveb13 -t nemochonk-vllm:r19-waveb13 docker/
docker build --target r18-waveb12 -t nemochonk-vllm:r18-waveb12 docker/
docker build --target r17-waveb11 -t nemochonk-vllm:r17-waveb11 docker/
docker build --target r2-fitq2 -t nemochonk-vllm:r2-fitq2 docker/
```

## Stages

| Target | Built extensions and runtime patches |
| --- | --- |
| `day0` | Pinned vLLM nightly base + Mistral 5 NemoChonk vLLM plugin (`16916ca8d`) + `mistral_common[image]>=2.0.0rc1`, `fastsafetensors`, `meteorjson` + `flan_ml5_1m.py` (online MXFP8, CPU UVA embeddings, 288B NVFP4 KV cache) + `patch-sm120.py` |
| `r2-fitq2` | Adds FITQ 2.0 MoE kernel (`_flan_fitq2_ml5_C`) and `patch-fitq2.py` for mixed `fq2p5`/`fq3`/`fq3p5`/`fq4` routed experts + BreadChonk v3 + MTP `s125` `fq3` |
| `r4-waveb1` | Wave B1 runtime patches (`patch-waveb1.py`) |
| `r5-waveb2` | Compiles SM120 (`sm_120a`) FITQ 2.0 v2 (`fitq2_ml5_moe_v2.cu`), zero-materialization grouped TC FITQ 2.0 prefill (`fitq2_ml5_prefill_tc.cu`), small-M MXFP8 TC (`mxfp8_smallm_sm120.cu`), and applies `patch-waveb2.py` (fused MTP=3 CUDA graph, Tekken-Latin draft shortlist, 32 MiB NVFP4 prefill workspace) |
| `r6-waveb3` | Pointer-preserving vLLM Level 2 sleep/wake (`patch-sleep-l2.py`) |
| `r7-waveb4` | Adds opt-in MXFP8 `lm_head` probe (`patch-mxfp8-lmhead.py`, disabled by default) and Wave B4 runtime patches (`patch-waveb4.py`: high-priority MoE overlap stream, greedy target local-argmax, TP2 PCIe bulk IPC wiring, GDP zero-copy) |
| `r11-waveb5` | Compiles `fitq2_ml5_moe_v3.cu`, `mxfp8_smallm_sm120.cu`, `pcie_tp2_bulk_ar.cu`, `bf16_router_topk_sm120.cu`, reapplies hardened `patch-sleep-l2.py` and `patch-waveb5.py` (BF16 router+topk, local-shard grammar bitmask, Green Context 144, prefill MoE overlap, fused C++ distributed stochastic MTP sampler, post-wake Pixtral vision fix) |
| `r12-waveb6` | Recompiles `_flan_mxfp8_smallm_C` (`kSafeScale`, 2-warp `M=1` GEMV, XOR-swizzled `BM=32/64`, 8 MiB Split-K pool) and `_flan_pcie_tp2_bulk_C` (4-subslot pipelined BF16 TP=2 PCIe AR), and applies `patch-waveb6.py` (SM120 PTX NVFP4 KV dequant, single-pass bit-packed Sparse-MQA prefill gather past 32K, atomic MTP L40 cache-only prefill, fail-closed L2 wake scale certification) |
| `r13-waveb7` | Adds `_flan_fp8_mqa_4h_C` (persistent 4H FP8 MQA sparse indexer) and `_flan_topk_per_row_C` (hybrid Split-K/streaming per-row sparse top-k), updates `_flan_mxfp8_smallm_C`, `_flan_pcie_tp2_bulk_C`, `_flan_fitq2_prefill_tc_C` (`ptxas` `cutlass` rename), and applies `patch-waveb7.py` |
| `r14-waveb8` | Adds `_flan_gdp_prefill_C` (fused Householder expand + decay + L2-norm), updates `_flan_mxfp8_smallm_C` (transpose-free W8A16 TC) and `_flan_pcie_tp2_bulk_C` (256-bin distributed radix `top_p`/`min_p`/`top_k` sampler + pipelined `all_gather_i32`), and applies `patch-waveb8.py` (TP=2 query-sharded indexer, MTP draft top-k reuse, fused GDP prefill) |
| `r15-waveb9` | Adds `_flan_bf12_csr_lm_head_C` (bit-exact SM120 BF12+CSR `lm_head`, `-191.2 MiB`/GPU, `1.35–1.41×`) and `_flan_sparse_mqa_nvfp4_C` (native NVFP4 Sparse-MQA CUDA, zero DtoH syncs), upgrades `_flan_pcie_tp2_bulk_C` (zero-SM Copy-Engine PCIe DMA BF12-wire AllReduce, delta-hist tail sampler), `_flan_fitq2_prefill_tc_C` (3-CTA/SM 4-tile prefetch + 16-CTA routing), and `_flan_mxfp8_smallm_C` (`M<=4` reg-direct GEMV), and applies `patch-waveb9.py` |
| `r16-waveb10` | Upgrades `_flan_fp8_mqa_4h_C` (1-pass streaming fused 4H indexer + top-2048 prefill, `-209.5 MiB`/GPU), `_flan_pcie_tp2_bulk_C` (fused BF12 AR + BF16 `S=3` wide-residual + RMSNorm + MXFP8 across 72/72 sites), `_flan_fitq2_ml5_v3_C` (4-CTA/SM), `_flan_mxfp8_smallm_C` & `_flan_bf16_router_C` (`v8.b32`), `_flan_gdp_prefill_C` (`NH=3` `compact_q`), and applies `patch-waveb10.py` (`chunk=3072`, `WS_ROWS=1`) |
| `r17-waveb11` | Upgrades `_flan_mxfp8_smallm_C` (`v8.b32` `BM=16/32/64`, zero Split-K), `_flan_pcie_tp2_bulk_C` (async prefill CE-DMA Pair A/B, uncapped `dma2_bf12_unpack`, `3×21`-bit packed `all_gather_i32`, fused routed-MoE AR+RMSNorm), `_flan_fp8_mqa_4h_C` (K-parallel 3-stage overflow fixup + 1-wave 128T `slab_prune`), `_flan_bf16_router_C`, and applies `patch-waveb11.py` (per-device CUTLASS `mm_mxfp8` autotuner across all 209 prefill GEMMs, Green-144/128, `reasoning_history=all` verified N13) |
| `r18-waveb12` | Upgrades 7 SM120 extensions (0 spills): single-kernel persistent fused FITQ 2.0 v3 decode (`61` regs, 4-stage K-ring + PDL), FITQ 2.0 B12 prefill TC (B-decode-before-A-wait + 8-bit `mb_mask` + 3-buf retired-slab epilogue), Sparse-MQA PTX 9.2 BF16x2 direct dequant, fused GDP prefill `5A` (`conv1d+expand+L2norm`) & `5B+` (`kkt+inv+wu`), PCIe TP2 `BUF_MIB=16` 2-slot FIFO async CE-DMA + 2-microbatch ping-pong + fused decode MTP AR+RMSNorm, and applies `patch-waveb12.py` |
| `r19-waveb13` | Adds `_flan_fp8_mqa_4h_paged_C` (direct paged 4H FP8 indexer prefill with single-barrier 3-stage `cp.async` + `ldmatrix.x4` and `L<=2048` short-context bypass, `+216 MiB`/GPU free VRAM), upgrades `_flan_sparse_mqa_nvfp4_C` (Packed-K `29 KiB` SMEM, 3 CTAs/SM prefill-only), `_flan_fitq2_ml5_v3_C` (direct FP32 -> `ar_f32_to_bf16_rmsnorm`), `_flan_mxfp8_smallm_C` (PTX 9.2 `cvt.rn.bf16x2.e4m3x2` + Track 4 epilogue direct peer-store), and `_flan_pcie_tp2_bulk_C`, and applies `patch-waveb13.py` (indexer-before-QKV + overlapped local-shard AG, replicated CPU-pinned embedding, fused MTP MoE AR+RMSNorm) |
| `r20-waveb14` | Final served stage: recompiles `_flan_pcie_tp2_bulk_C` (189 entries, 0 spills) with Aux Slot 1 (`+4 MiB` offset in existing `16 MiB` workspace, `0 B` extra VRAM) and applies `patch-waveb14.py` to reach 72/72 (100%) fused MXFP8 epilogue direct peer-store coverage (all 28 MoE `shared_experts.w2 -> wide_norm` calls + Dynamo-safe `mistral_large5_attn_only_tail` across all 8 attention-only GDN layers) |

## Files kept byte-identical to measured builds

`docker/flan_ml5_1m.py`, `docker/csrc/*.cu`, and `docker/patches/*.py` are kept byte for byte as compiled into the measured `r20-waveb14` image (`sha256:4ac51a8e330098da11308feecb6dd82bfa5008ae34353d339d1ea38e680f64f1`) and verified against `docker/SHA256SUMS`. Every `FLAN_ML5_*` environment switch baked into those measured overlays is documented in [docs/CONFIGURATION.md](../docs/CONFIGURATION.md).
