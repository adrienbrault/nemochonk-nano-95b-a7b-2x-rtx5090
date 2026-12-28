# Configuration

This page documents served release `r17-waveb11` (`ghcr.io/adrienbrault/nemochonk-nano-95b-a7b-2x-rtx5090@sha256:79edfc866a0fcbdad016bdcfa4035697149232249572215317b02fd369e24d4d`, tags `:2026-12-28-r17-waveb11` and `:latest`), launched by [scripts/serve.sh](../scripts/serve.sh) and validated offline by [scripts/profile.json](../scripts/profile.json).

## Served vLLM CLI flags

| Flag | Served value | Reason | Evidence |
| --- | --- | --- | --- |
| `--served-model-name` | `nemochonk-nano-95b-a7b` | Public OpenAI model identifier | [Gate](../bench/results/20261228T010311Z-nemochonk-r16-waveb10/gate.json) |
| `--tokenizer-mode` / `--config-format` / `--load-format` | `mistral` | Loads native Mistral Tekken tokenizer, `params.json`, and consolidated safetensors trunk | [Boot audit](../bench/results/20261228T010311Z-nemochonk-r16-waveb10/boot-audit.json) |
| `--tensor-parallel-size` | `2` | Splits weights and KV cache across two 32 GB RTX 5090 cards | [Boot audit](../bench/results/20261228T010311Z-nemochonk-r16-waveb10/boot-audit.json) |
| `--max-model-len` | `1048576` | Full 1M context window (`1,032,192` advertised to clients + `16,384` margin) | [Qualify](../bench/results/20261228T010311Z-nemochonk-r16-waveb10/qualify.json) |
| `--max-num-seqs` | `16` | Caps concurrent active sequences at 16 agents | [Qualify](../bench/results/20261228T010311Z-nemochonk-r16-waveb10/qualify.json) |
| `--kv-cache-memory-bytes` | `6800000000` | Fixes KV allocation at `6.33 GiB`/GPU (`1,756,794` NVFP4 KV tokens) so 1M prefills retain `1,460 / 1,460 MiB` free VRAM per GPU | [Gate](../bench/results/20261228T010311Z-nemochonk-r16-waveb10/gate.json) |
| `--no-enable-extensible-kv-cache` | enabled | Required alongside fixed KV allocation and pointer-preserving Level 2 sleep/wake | [Boot audit](../bench/results/20261228T010311Z-nemochonk-r16-waveb10/boot-audit.json) |
| `--max-num-batched-tokens` | `3072` | Unified prefill chunk size matching FITQ2 prefill `chunk=3072` and Green-96/128 while keeping 15 decode streams at `147 ms` p99 gap beside a 33.1K cold prefill | [Gate](../bench/results/20261228T010311Z-nemochonk-r16-waveb10/gate.json) |
| `--kernel-config` | `{"sparse_indexer_topk_backend":"per_row"}` | Routes sparse-indexer top-k through 1-pass streaming fused SM120 4H MQA + exact top-2048 (`>=49,152` KV) and hybrid per-row top-k (`_flan_fp8_mqa_4h_C` / `_flan_topk_per_row_C`), reaching `17,803 tok/s` at 128K and `15,403 tok/s` at 1M | [Qualify](../bench/results/20261228T010311Z-nemochonk-r16-waveb10/qualify.json) |
| `--compilation-config` | `{"cudagraph_capture_sizes":[1,2,4,8,16,32,64]}` | Captures CUDA graphs up to `16 × (1 + 3) = 64` verify tokens (`0.52 GiB`/GPU, `1 s` capture) | [Boot audit](../bench/results/20261228T010311Z-nemochonk-r16-waveb10/boot-audit.json) |
| `--speculative-config` | `{"method":"mtp","num_speculative_tokens":3}` | Native 3-step MTP speculative decoding (mean `2.03–2.64` tokens/step across floor cells at `T=1.0, top_p=0.95`) | [Qualify](../bench/results/20261228T010311Z-nemochonk-r16-waveb10/qualify.json) |
| `--limit-mm-per-prompt` | `{"image":256}` | Enables Pixtral vision up to 256 images per prompt (33-screenshot history and 16-image ingest verified) | [Gate](../bench/results/20261228T010311Z-nemochonk-r16-waveb10/gate.json) |
| `--reasoning-parser` / `--tool-call-parser` / `--enable-auto-tool-choice` | `mistral` | Separates `[THINK]` reasoning blocks and parses Mistral tool calls | [Gate](../bench/results/20261228T010311Z-nemochonk-r16-waveb10/gate.json) |
| `--disable-custom-all-reduce` | enabled | Routes TP=2 collectives through SM120 fused PCIe-IPC & CE-DMA BF12-wire AllReduce + wide-residual kernels instead of vLLM custom all-reduce | [Qualify](../bench/results/20261228T010311Z-nemochonk-r16-waveb10/qualify.json) |
| `--enable-prefix-caching` / `--enable-prompt-tokens-details` | enabled | Reuses prefix KV blocks and reports `cached_tokens` in OpenAI usage | [Gate](../bench/results/20261228T010311Z-nemochonk-r16-waveb10/gate.json) |
| `--async-scheduling` / `--enable-chunked-prefill` | enabled | Overlaps scheduler prep with GPU steps and interleaves prefills with decodes | [Qualify](../bench/results/20261228T010311Z-nemochonk-r16-waveb10/qualify.json) |
| `--enable-sleep-mode` | enabled | Enables `/sleep?level=2` (`0.23 s`, `~2.26 GiB`/GPU residual) and `/wake_up` (`10.7 s` reload) | [KL post-wake](../bench/results/20261228T010311Z-nemochonk-r16-waveb10/kl-postwake.json) |
| `--enable-batch-sharded-sampling` | enabled | Shards vocabulary sampling across TP=2 ranks using zero-fallback 256-bin distributed radix `top_p`/`min_p`/`top_k` sampling with delta-hist tail | [Qualify](../bench/results/20261228T010311Z-nemochonk-r16-waveb10/qualify.json) |

## Environment variables

The measured overlay image (`r16-waveb10`) keeps the `FLAN_ML5_*` environment variable names compiled into `docker/flan_ml5_1m.py` and `docker/patches/*.py` so the build matches the qualified digest byte for byte.

### Precision, memory layout, and KV cache

| Variable | Served value | Purpose |
| --- | --- | --- |
| `FLAN_ML5_FITQ_DIR` | `/fitq-shards` | Mount path holding all 29 pre-packed TP=2 FITQ 2.0 MoE layer shards (`L03..L37` + MTP `L40`) |
| `FLAN_ML5_ONLINE_MXFP8_TRUNK` | `1` | Quantizes dense attention, shared-expert and GDP trunk weights to MXFP8 on load |
| `FLAN_ML5_ONLINE_MXFP8_GDP` | `1` | Keeps Gated DeltaNet projections in MXFP8 |
| `FLAN_ML5_ONLINE_MXFP8_VISION` | `1` | Quantizes the Pixtral vision encoder to MXFP8 on load |
| `FLAN_ML5_ONLINE_MXFP8_LM_HEAD` / `BF12_LM_HEAD` | `0` / `1` | Replaces raw BF16 `lm_head` with 100% bit-exact SM120 BF12+CSR (`_flan_bf12_csr_lm_head_C`: `-191.2 MiB`/GPU, `1.35–1.41×` faster vs cuBLAS, pointer-preserving L2 wake; avoids MXFP8 `lm_head` KL regression to `0.0201`) |
| `FLAN_ML5_CPU_EMBED` | `1` | Places `embed_tokens` in pinned host RAM (`~2.0 GiB`, zero-copy CUDA UVA lookup) |
| `FLAN_ML5_NVFP4_KV` | `1` | Enables 288-byte NVFP4 sparse-MQA KV cache with FP8 indexer |
| `FLAN_ML5_NVFP4_PREFILL_WS_ROWS` | `1` | Routes 100% of prefill and mixed tokens through native SM120 NVFP4 Sparse-MQA CUDA (`-32 MiB`/GPU, zero Triton fallback) |
| `FLAN_ML5_NVFP4_PTX_DEQUANT` | `1` | Uses SM120 inline PTX `cvt.rn.f16x2.e2m1x2` for bit-exact NVFP4 KV dequantization |
| `FLAN_ML5_SPARSE_MQA_NVFP4_CUDA` / `NVFP4_PREFILL_COMPACT` | `1` / `0` | Native SM120 NVFP4 Sparse-MQA CUDA kernel (`_flan_sparse_mqa_nvfp4_C`), eliminating Triton prefill compaction and all 21 DtoH syncs |
| `FLAN_ML5_SKIP_VISION_WS_LINEAR` | `1` | Frees unused vision workspace allocations during text steps |
| `FLAN_ML5_VRAM_CAP_FRAC` | `0` | Disables legacy dynamic cap in favor of explicit `--kv-cache-memory-bytes 6800000000` |
| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` | `256` | Bounds sparse-indexer logit workspace during long prefills |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | Reduces VRAM fragmentation across long prefills and sleep/wake cycles |

### SM120 kernels, collectives, overlap, and MTP

| Variable | Served value | Purpose |
| --- | --- | --- |
| `FLAN_ML5_FITQ2_V3` / `V3_MIN_M` / `V3_TC_MIN_M` | `1` / `4` / `4` | Enables 4-CTA/SM non-persistent swap-AB `m16n8k16` SM120 FITQ 2.0 v3 decode TC kernels from `M>=4` (`_flan_fitq2_ml5_v3_C`; v2 8-way unrolled handles `M=1` MTP draft) |
| `FLAN_ML5_FITQ2_V3_SIDE_MAX_CTAS` | `0` | Uncapped side-stream CTAs (Green Context handles SM partitioning) |
| `FLAN_ML5_FITQ2_PREFILL_TC` / `PREFILL_CHUNK` | `1` / `3072` | Zero-materialization 3-CTA/SM 3-stage `cp.async` 4-tile prefetch + 16-CTA parallel-routing SM120 TC FITQ 2.0 prefill (`_flan_fitq2_prefill_tc_C`) with unified `3072`-token chunking |
| `FLAN_ML5_FAST_MXFP8_GEMV` / `MXFP8_TC` / `TC_MODE` / `SAFE_SCALES` / `MAX_M` / `LARGE_M_MAX_ELEMS` / `MXFP8_AUTOTUNE` | `1` / `1` / `w8a16` / `1` / `64` / `18874368` / `1` | Transpose-free 256-bit `v8.b32` SM120 W8A16 small-M MXFP8 TC (`_flan_mxfp8_smallm_C`: `BM=8/16/32/64`, zero Split-K on served shapes, `kSafeScale` certification) plus per-device FlashInfer CUTLASS `mm_mxfp8` autotuning across all 209 prefill GEMMs (`-27.0 ms`/chunk, cached per rank) |
| `FLAN_ML5_INDEXER_NATIVE_NEXT_N` / `4H_SM120` / `PREFILL_SM120` / `FUSED_TOPK` / `MIN_KV` / `TP2_SHARD` | `1` / `1` / `1` / `1` / `49152` / `1` | Persistent 4-head FP8 MQA sparse indexer (`_flan_fp8_mqa_4h_C`) with 1-pass streaming fused indexer + exact top-2048 prefill (`>=49,152` KV, zero `out_logits` allocation, `-209.5 MiB`/GPU) and TP=2 query sharding over pipelined PCIe IPC `all_gather_i32` |
| `FLAN_ML5_TOPK_SM120` | `1` | Hybrid Split-K/streaming SM120 per-row sparse top-k (`_flan_topk_per_row_C`) with persistent raw `cudaMalloc` Split-K workspace and self-resetting `arrived[]` |
| `FLAN_ML5_FAST_FP32_GATE` / `BF16_GATE_SM120` / `FUSED_ROUTER_TOPK` | `1` / `1` / `1` | Native SM120 BF16 router GEMM + fused sigmoid-bias top-k (`_flan_bf16_router_C`) |
| `FLAN_ML5_FUSED_MTP_GRAPH` / `MTP_CACHE_ONLY_PREFILL` / `MTP_PREFILL_REUSE_EMBED` / `MTP_REUSE_DRAFT_TOPK` | `1` / `1` / `1` / `1` | Captures all 3 MTP drafts in one CUDA graph, skips attention/MoE on `skip_sample=True` prefill chunks on layer 40, reuses target HBM embeddings, and reuses step-0 draft top-k on MTP draft steps 1 & 2 |
| `FLAN_ML5_MTP_LOCAL_ARGMAX` | `1` | Computes rank-local argmax before a 1-CTA IPC exchange instead of gathering full draft logits |
| `FLAN_ML5_MTP_DRAFT_SHORTLIST_MODE` / `V` / `MXFP8` / `W8A8` | `latin` / `65536` / `1` / `0` | Restricts MTP draft head to 65,536 Tekken-Latin tokens in MXFP8 (`102.2 MiB`/rank) with bit-exact BF12+CSR target verification |
| `FLAN_ML5_TARGET_GREEDY_LOCAL_ARGMAX` | `1` | Rank-local greedy target verification over IPC |
| `FLAN_ML5_TARGET_DIST_STOCHASTIC` / `SYNC_MIN_REQS` / `TAIL_FAST_DELTA` | `1` / `1` / `1` | Zero-fallback zero-D2H-sync bit-exact 256-bin distributed radix `top_p`/`min_p`/`top_k` + MTP rejection sampler across TP=2 with delta-hist tail (`_flan_pcie_tp2_bulk_C`), TP-identical `all_unseeded` PRNG, and `any_explicit_seed()` eligibility fix |
| `FLAN_ML5_LOCAL_GRAMMAR_MASK` | `1` | Coalesced 256-word local-shard grammar bitmask without all-gathering full logits |
| `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC` / `NCCL_P2P_LEVEL` | `1` / `SYS` | Enables FlashInfer PCIe IPC collectives on RTX 5090 (no NVLink) |
| `FLAN_ML5_PCIE_BULK_AR` / `MIN_ELEMS` / `PREFER_OVER_FI` / `PREFER_OVER_FI_ELEMS` / `PREFILL_BLOCKS` | `1` / `49152` / `1` / `49152` / auto (`26/48/64`) | Custom SM120 4-subslot chunk-pipelined bit-exact TP=2 PCIe Gen5 bulk IPC collectives + `all_gather_i32` (`_flan_pcie_tp2_bulk_C`), preferred over FlashInfer from `49,152` elements |
| `FLAN_ML5_PCIE_BULK_AR_DMA_BF12` / `DMA_BF12_MIN_ELEMS` / `PCIE_FUSED_AR_WIDE` / `FUSED_ROUTED_AR_NORM` / `ASYNC_PREFILL_DMA` / `PACKED_AG` / `DMA_UNPACK_WIDE_MAX_CTAS` | `1` / `786432` / `1` / `1` / `1` / `1` / `256` | Zero-SM Copy-Engine PCIe DMA + bit-exact BF12-wire AllReduce (`32.4 GB/s` effective), async cross-sublayer prefill CE-DMA Pair A & Pair B, uncapped 2-CTA/SM `dma2_bf12_unpack`, `3×21`-bit packed `all_gather_i32` (`-33%` wire), and fused decode routed-MoE AR+RMSNorm (`0 ULP`) |
| `VLLM_MISTRAL_ROUTED_MOE_OVERLAP` / `FLAN_ML5_PREFILL_MOE_OVERLAP` | `1` / `1` | Overlaps routed MoE execution with dense projections during decode and prefill |
| `FLAN_ML5_MOE_OVERLAP_HIGH_PRIO_SIDE` / `MAX_TOKENS` / `SIDE_AR_MAX_TOKENS` | `1` / `64` / `16` | High-priority side stream for overlapped routed MoE up to 64 tokens |
| `FLAN_ML5_MOE_OVERLAP_GREEN_SM_COUNT` / `PREFILL_GREEN_SM_COUNT` / `GREEN_MIN_TOKENS` / `PREFILL_GREEN_MIN_TOKENS` / `PREFILL_SIDE_EPILOGUE` | `144` / `128` / `16` / `129` / `0` | Rebalanced CUDA Green Context SM split (`144` side SMs on decode, `128` side SMs on eager prefill `>=129` tokens) |
| `FLAN_ML5_GDP_ZERO_COPY` / `MAX_GEMV_BATCH` / `PREFILL_FUSED` / `PREFILL_ODD_O` | `1` / `4` / `1` / `1` | Fused SM120 GDP prefill (`_flan_gdp_prefill_C`: Householder `NH=3` `compact_q` expand + `compute_log_decay` + `sigmoid` + Q/K L2-norm), generalized `chunk_fwd_kernel_o_last_step`, eager `gate_out` skip, and decode GEMV through `M=4` |
| `VLLM_SERVER_DEV_MODE` | `1` | Exposes `/sleep`, `/wake_up`, and `/is_sleeping` on loopback `127.0.0.1:18022` |
| `DO_NOT_TRACK` / `VLLM_NO_USAGE_STATS` / `VLLM_DO_NOT_TRACK` / `HF_HUB_DISABLE_TELEMETRY` | `1` | Disables all telemetry in vLLM and Hugging Face Hub |

## How the model, KV pool, and slots fit in memory

Measured on two RTX 5090 cards (`32,607 MiB` = `31.84 GiB` visible per card, `63.69 GiB` total) and a 64 GB DDR5 host (`60.4 GiB` visible):

| Allocation | Per GPU | Two GPUs | Host RAM | Notes |
| --- | ---: | ---: | ---: | --- |
| Loaded weights (FITQ 2.0 3.15 bpw + online MXFP8 + BF12+CSR `lm_head` + MTP shortlist) | `20.52 GiB` | `41.04 GiB` | `~2.0 GiB` | BF12+CSR `lm_head` saves `191.2 MiB`/GPU; `embed_tokens` stays in pinned host RAM via CUDA UVA |
| NVFP4 KV cache + FP8 sparse indexer (`1,756,794` tokens, `6.80 GB` cap) | `6.33 GiB` | `12.66 GiB` | — | `1.68×` the `1,048,576`-token window, shared across 16 slots; includes `0.02 GiB` encoder cache |
| Captured CUDA graphs (`[1, 2, 4, 8, 16, 32, 64]`) | `0.50 GiB` | `1.00 GiB` | — | Captured in `1 s` |
| Activations, NCCL/IPC scratch, and headroom | `4.49 GiB` | `8.99 GiB` | `~15.3 GiB` | Lowest free VRAM across 84 samples during the 1M deep prefill: `1,342 / 1,344 MiB`/GPU; `44,088 MiB` (`43.1 GiB`) host RAM remained available (`0` swap growth) |

## Level 2 sleep and wake

`r17-waveb11` keeps pointer-preserving vLLM Level 2 sleep (`POST http://127.0.0.1:18022/sleep?level=2`) and 3-step wake (`POST /wake_up?tags=weights`, `POST /collective_rpc {"method":"reload_weights"}`, `POST /wake_up?tags=kv_cache`). Sleep releases weight and KV allocations in `0.24 s`, leaving `~2.26 GiB`/GPU of CUDA runtime/graph virtual address reservations while freeing `~29.1 GiB`/GPU. Wake reloads trunk weights, FITQ 2.0 shards, bit-exact BF12+CSR `lm_head`, and MTP shortlist directly into their original device pointers in `14.9 s` without recapturing CUDA graphs, re-certifying `kSafeScale` weights/scales fail-closed on reload (verified across a `26 GiB`/GPU `0xAB` VRAM overwrite). Post-wake KL against stock MXFP4 holds at `0.0188` nats (`95.07%` top-1, `code 0.0093`, `0/923` high-confidence flips; [KL post-wake](../bench/results/20261228T093614Z-nemochonk-r17-waveb11/kl-postwake.json)).

## Rollback

To roll back to `r14-waveb8` (`sha256:cfd6de2ed795ba23de0eee98e76509bc1e77dad1a74a838ef3037e6c5cb33afd`):

```sh
docker pull ghcr.io/adrienbrault/nemochonk-nano-95b-a7b-2x-rtx5090@sha256:cfd6de2ed795ba23de0eee98e76509bc1e77dad1a74a838ef3037e6c5cb33afd
export NEMOCHONK_IMAGE_DIGEST=sha256:cfd6de2ed795ba23de0eee98e76509bc1e77dad1a74a838ef3037e6c5cb33afd
```

To roll back to `r13-waveb7` (`sha256:3ee59c302c5a2e21cd4fed6a5ff8c4a5c220ea5d3d7cc1f4b5aa424cf233c6d6`):

```sh
docker pull ghcr.io/adrienbrault/nemochonk-nano-95b-a7b-2x-rtx5090@sha256:3ee59c302c5a2e21cd4fed6a5ff8c4a5c220ea5d3d7cc1f4b5aa424cf233c6d6
export NEMOCHONK_IMAGE_DIGEST=sha256:3ee59c302c5a2e21cd4fed6a5ff8c4a5c220ea5d3d7cc1f4b5aa424cf233c6d6
```

To roll back to `r12-waveb6` (`sha256:9d083820f7349e0d94344f2d283d23f35798c08e3b38134187ddf444de4bec44`):

```sh
docker pull ghcr.io/adrienbrault/nemochonk-nano-95b-a7b-2x-rtx5090@sha256:9d083820f7349e0d94344f2d283d23f35798c08e3b38134187ddf444de4bec44
export NEMOCHONK_IMAGE_DIGEST=sha256:9d083820f7349e0d94344f2d283d23f35798c08e3b38134187ddf444de4bec44
```

Or to roll back to the pre-Wave-B FITQ 2.0 baseline (`r2-fitq2`):

```sh
docker build --target r2-fitq2 -t nemochonk-vllm:r2-fitq2 docker/
export NEMOCHONK_IMAGE=$(docker image inspect -f '{{.Id}}' nemochonk-vllm:r2-fitq2)
```

Then remove the Wave B2–B9 environment variables (`FLAN_ML5_BF12_LM_HEAD`, `FLAN_ML5_SPARSE_MQA_NVFP4_CUDA`, `FLAN_ML5_TAIL_FAST_DELTA`, `FLAN_ML5_FITQ2_V3`, `FLAN_ML5_FITQ2_PREFILL_TC`, `FLAN_ML5_MXFP8_TC`, `FLAN_ML5_MXFP8_SAFE_SCALES`, `FLAN_ML5_NVFP4_PTX_DEQUANT`, `FLAN_ML5_NVFP4_PREFILL_COMPACT*`, `FLAN_ML5_MTP_CACHE_ONLY_PREFILL`, `FLAN_ML5_BF16_GATE_SM120`, `FLAN_ML5_FUSED_ROUTER_TOPK`, `FLAN_ML5_PCIE_BULK_*`, `FLAN_ML5_TARGET_DIST_STOCHASTIC`, `FLAN_ML5_LOCAL_GRAMMAR_MASK`, `FLAN_ML5_MOE_OVERLAP_GREEN_*`, `FLAN_ML5_PREFILL_MOE_OVERLAP`, `FLAN_ML5_PREFILL_GREEN_*`, `FLAN_ML5_GDP_PREFILL_*`, `FLAN_ML5_INDEXER_*`, `FLAN_ML5_TOPK_SM120`) and `--enable-sleep-mode` from the launch command.
