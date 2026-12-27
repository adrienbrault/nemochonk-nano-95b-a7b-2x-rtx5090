<!-- SPDX-License-Identifier: MIT -->

# Docker build and SM120 overlays

`docker/Dockerfile` builds the serving image in ordered stages on top of the pinned vLLM nightly base (`vllm/vllm-openai@sha256:962500dbd74500dcedbb3fa25ade51912e33fe06794fb2dc58b2432acf5ae344`) and Mistral's vLLM preview tree (`mistral/Mistral5-NemoChonk-Preview@16916ca8d880553d3fa46e40715654c1b6d2f2c3`). Every stage checks its source inputs against `docker/SHA256SUMS` before compiling or patching.

## Prebuilt image (GHCR)

The qualified `r12-waveb6` image is published to GHCR under both `:2026-12-27-r12-waveb6` and `:latest` ([publish record](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/publish.json)):

```sh
docker pull ghcr.io/adrienbrault/nemochonk-nano-95b-a7b-2x-rtx5090@sha256:9d083820f7349e0d94344f2d283d23f35798c08e3b38134187ddf444de4bec44
```

## Build from source

```sh
docker build --target r12-waveb6 -t nemochonk-vllm:r12-waveb6 docker/
```

To build earlier rollback targets (`r11-waveb5` or the pre-Wave-B `r2-fitq2` baseline):

```sh
docker build --target r11-waveb5 -t nemochonk-vllm:r11-waveb5 docker/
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
| `r11-waveb5` | Compiles all four `sm_120a` `-std=c++20` extensions (`fitq2_ml5_moe_v3.cu`, `mxfp8_smallm_sm120.cu`, `pcie_tp2_bulk_ar.cu`, `bf16_router_topk_sm120.cu`), reapplies hardened `patch-sleep-l2.py` and `patch-waveb5.py` (BF16 router+topk, local-shard grammar bitmask, Green Context 144, prefill MoE overlap, fused C++ distributed stochastic MTP sampler, post-wake Pixtral vision fix) |
| `r12-waveb6` | Final served stage: recompiles upgraded `_flan_mxfp8_smallm_C` (36 kernels, 0 spills: `kSafeScale` certification, 2-warp `M=1` GEMV, XOR-swizzled `BM=32/64`, 8 MiB stream/capture-disjoint Split-K pool) and `_flan_pcie_tp2_bulk_C` (41 kernels, 0 spills: 4-subslot pipelined bit-exact BF16 TP=2 PCIe AR), and applies `patch-waveb6.py` (SM120 PTX `cvt.rn.f16x2.e2m1x2` NVFP4 KV dequant, single-pass bit-packed unique-row BF16 Sparse-MQA prefill gather past 32K, MTP L40 atomic cache-only prefill, fail-closed L2 wake scale certification) |

## Files kept byte-identical to measured builds

`docker/flan_ml5_1m.py`, `docker/csrc/*.cu`, and `docker/patches/*.py` are kept byte for byte as compiled into the measured `r12-waveb6` image (`sha256:9d083820f7349e0d94344f2d283d23f35798c08e3b38134187ddf444de4bec44`) and verified against `docker/SHA256SUMS`. Every `FLAN_ML5_*` environment switch baked into those measured overlays is documented in [docs/CONFIGURATION.md](../docs/CONFIGURATION.md).
