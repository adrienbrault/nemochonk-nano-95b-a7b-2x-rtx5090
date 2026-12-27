# Configuration

This page documents served release `r14-waveb8` (`ghcr.io/adrienbrault/nemochonk-nano-95b-a7b-2x-rtx5090@sha256:cfd6de2ed795ba23de0eee98e76509bc1e77dad1a74a838ef3037e6c5cb33afd`, tags `:2026-12-27-r14-waveb8` and `:latest`; [publish record](../bench/results/20261227T180735Z-nemochonk-r14-waveb8/publish.json)), launched by [scripts/serve.sh](../scripts/serve.sh) and validated offline by [scripts/profile.json](../scripts/profile.json).

## Served vLLM CLI flags

| Flag | Served value | Reason | Evidence |
| --- | --- | --- | --- |
| `--served-model-name` | `nemochonk-nano-95b-a7b` | Public OpenAI model identifier | [Gate](../bench/results/20261227T180735Z-nemochonk-r14-waveb8/gate.json) |
| `--tokenizer-mode` / `--config-format` / `--load-format` | `mistral` | Loads native Mistral Tekken tokenizer, `params.json`, and consolidated safetensors trunk | [Boot audit](../bench/results/20261227T180735Z-nemochonk-r14-waveb8/boot-audit.json) |
| `--tensor-parallel-size` | `2` | Splits weights and KV cache across two 32 GB RTX 5090 cards | [Boot audit](../bench/results/20261227T180735Z-nemochonk-r14-waveb8/boot-audit.json) |
| `--max-model-len` | `1048576` | Full 1M context window (`1,032,192` advertised to clients + `16,384` margin) | [Qualify](../bench/results/20261227T180735Z-nemochonk-r14-waveb8/qualify.json) |
| `--max-num-seqs` | `16` | Caps concurrent active sequences at 16 agents | [Qualify](../bench/results/20261227T180735Z-nemochonk-r14-waveb8/qualify.json) |
| `--kv-cache-memory-bytes` | `6800000000` | Fixes KV allocation at `6.33 GiB`/GPU (`1,756,794` NVFP4 KV tokens) so 1M prefills retain `1,364 MiB` free VRAM per GPU (`2,724 MiB` across the 1M ramp) | [Gate](../bench/results/20261227T180735Z-nemochonk-r14-waveb8/gate.json) |
| `--no-enable-extensible-kv-cache` | enabled | Required alongside fixed KV allocation and pointer-preserving Level 2 sleep/wake | [Boot audit](../bench/results/20261227T180735Z-nemochonk-r14-waveb8/boot-audit.json) |
| `--max-num-batched-tokens` | `2048` | Bounds prefill chunk size so 15 concurrent decodes stay responsive beside long cold prefills (`128 ms` p99 gap) | [Gate](../bench/results/20261227T180735Z-nemochonk-r14-waveb8/gate.json) |
| `--kernel-config` | `{"sparse_indexer_topk_backend":"per_row"}` | Routes sparse-indexer top-k through TP=2 query-sharded SM120 4H MQA + hybrid Split-K/streaming per-row top-k (`_flan_topk_per_row_C`), lifting 512K prefill to `12,711 tok/s` and 1M prefill `+35.9%` to `10,398 tok/s` | [Qualify](../bench/results/20261227T180735Z-nemochonk-r14-waveb8/qualify.json) |
| `--compilation-config` | `{"cudagraph_capture_sizes":[1,2,4,8,16,32,64]}` | Captures CUDA graphs up to `16 × (1 + 3) = 64` verify tokens (`0.63 GiB`/GPU, `1 s` capture) | [Boot audit](../bench/results/20261227T180735Z-nemochonk-r14-waveb8/boot-audit.json) |
| `--speculative-config` | `{"method":"mtp","num_speculative_tokens":3}` | Native 3-step MTP speculative decoding (mean `2.19–2.49` tokens/step across floor cells at `T=1.0, top_p=0.95`) | [Qualify](../bench/results/20261227T180735Z-nemochonk-r14-waveb8/qualify.json) |
| `--limit-mm-per-prompt` | `{"image":256}` | Enables Pixtral vision up to 256 images per prompt (33-screenshot history and 16-image ingest verified) | [Gate](../bench/results/20261227T180735Z-nemochonk-r14-waveb8/gate.json) |
| `--reasoning-parser` / `--tool-call-parser` / `--enable-auto-tool-choice` | `mistral` | Separates `[THINK]` reasoning blocks and parses Mistral tool calls | [Gate](../bench/results/20261227T180735Z-nemochonk-r14-waveb8/gate.json) |
| `--disable-custom-all-reduce` | enabled | Routes TP=2 collectives through FlashInfer PCIe IPC and custom SM120 4-subslot pipelined bulk IPC instead of vLLM custom all-reduce | [Qualify](../bench/results/20261227T180735Z-nemochonk-r14-waveb8/qualify.json) |
| `--enable-prefix-caching` / `--enable-prompt-tokens-details` | enabled | Reuses prefix KV blocks and reports `cached_tokens` in OpenAI usage | [Gate](../bench/results/20261227T180735Z-nemochonk-r14-waveb8/gate.json) |
| `--async-scheduling` / `--enable-chunked-prefill` | enabled | Overlaps scheduler prep with GPU steps and interleaves prefills with decodes | [Qualify](../bench/results/20261227T180735Z-nemochonk-r14-waveb8/qualify.json) |
| `--enable-sleep-mode` | enabled | Enables `/sleep?level=2` (`0.24 s`, `~2.26 GiB`/GPU residual) and `/wake_up` (`10.9 s` reload) | [KL post-wake](../bench/results/20261227T180735Z-nemochonk-r14-waveb8/kl-postwake.json) |
| `--enable-batch-sharded-sampling` | enabled | Shards vocabulary sampling across TP=2 ranks using zero-fallback 256-bin distributed radix `top_p`/`min_p`/`top_k` sampling | [Qualify](../bench/results/20261227T180735Z-nemochonk-r14-waveb8/qualify.json) |

## Environment variables

The measured overlay image (`r14-waveb8`) keeps the `FLAN_ML5_*` environment variable names compiled into `docker/flan_ml5_1m.py` and `docker/patches/*.py` so the build matches the qualified digest byte for byte.

### Precision, memory layout, and KV cache

| Variable | Served value | Purpose |
| --- | --- | --- |
| `FLAN_ML5_FITQ_DIR` | `/fitq-shards` | Mount path holding all 29 pre-packed TP=2 FITQ 2.0 MoE layer shards (`L03..L37` + MTP `L40`) |
| `FLAN_ML5_ONLINE_MXFP8_TRUNK` | `1` | Quantizes dense attention, shared-expert and GDP trunk weights to MXFP8 on load |
| `FLAN_ML5_ONLINE_MXFP8_GDP` | `1` | Keeps Gated DeltaNet projections in MXFP8 |
| `FLAN_ML5_ONLINE_MXFP8_VISION` | `1` | Quantizes the Pixtral vision encoder to MXFP8 on load |
| `FLAN_ML5_ONLINE_MXFP8_LM_HEAD` | `0` | Keeps target `lm_head` in lossless BF16 (`0.0184` KL vs `0.0201` with MXFP8 `lm_head`) |
| `FLAN_ML5_CPU_EMBED` | `1` | Places `embed_tokens` in pinned host RAM (`~2.0 GiB`, zero-copy CUDA UVA lookup) |
| `FLAN_ML5_NVFP4_KV` | `1` | Enables 288-byte NVFP4 sparse-MQA KV cache with FP8 indexer |
| `FLAN_ML5_NVFP4_PREFILL_WS_ROWS` | `32768` | Caps the NVFP4 KV prefill scratch workspace to 32,768 rows (`32 MiB`) |
| `FLAN_ML5_NVFP4_PTX_DEQUANT` | `1` | Uses SM120 inline PTX `cvt.rn.f16x2.e2m1x2` for bit-exact NVFP4 KV dequantization |
| `FLAN_ML5_NVFP4_PREFILL_COMPACT` / `MIN_TOKENS` / `MIN_SUBCHUNK` | `1` / `128` / `512` | Single-pass bit-packed (`214 KiB`) unique-row BF16 Sparse-MQA prefill gather past 32K (tuned to `512`-row subchunks in `r13-waveb7`) |
| `FLAN_ML5_SKIP_VISION_WS_LINEAR` | `1` | Frees unused vision workspace allocations during text steps |
| `FLAN_ML5_VRAM_CAP_FRAC` | `0` | Disables legacy dynamic cap in favor of explicit `--kv-cache-memory-bytes 6800000000` |
| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` | `256` | Bounds sparse-indexer logit workspace during 512K prefills |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | Reduces VRAM fragmentation across long prefills and sleep/wake cycles |

### SM120 kernels, collectives, overlap, and MTP

| Variable | Served value | Purpose |
| --- | --- | --- |
| `FLAN_ML5_FITQ2_V3` / `V3_MIN_M` / `V3_TC_MIN_M` | `1` / `8` / `8` | Enables persistent swap-AB `m16n8k16` SM120 FITQ 2.0 v3 decode TC kernels (`_flan_fitq2_ml5_v3_C`) |
| `FLAN_ML5_FITQ2_V3_SIDE_MAX_CTAS` | `0` | Uncapped side-stream CTAs (Green Context handles SM partitioning) |
| `FLAN_ML5_FITQ2_PREFILL_TC` | `1` | Zero-materialization `ptxas`-tuned `cutlass` grouped SM120 TC FITQ 2.0 prefill (`_flan_fitq2_prefill_tc_C`) |
| `FLAN_ML5_FAST_MXFP8_GEMV` / `MXFP8_TC` / `TC_MODE` / `SAFE_SCALES` / `MAX_M` | `1` / `1` / `w8a16` / `1` / `64` | Lossless transpose-free SM120 W8A16 small-M MXFP8 TC (`_flan_mxfp8_smallm_C`, 0 `SHFL`/`PRMT`, 4× fewer SMEM loads via `LDS.128`, halved scales) with `kSafeScale` certification, `N>=256` guard, 2-warp `M=1` GEMV, XOR-swizzled `BM=32/64`, and 8 MiB Split-K pool |
| `FLAN_ML5_INDEXER_4H_SM120` / `PREFILL_SM120` / `TP2_SHARD` / `PREFILL_MIN` / `DECODE_MIN` | `1` / `1` / `1` / `64` / `16` | Persistent work-balanced SM120 4-head FP8 MQA sparse indexer (`_flan_fp8_mqa_4h_C`) with TP=2 query sharding over pipelined PCIe IPC `all_gather_i32` (`>=64` prefill tokens, `>=16` uniform decode tokens) |
| `FLAN_ML5_TOPK_SM120` | `1` | Hybrid Split-K/streaming SM120 per-row sparse top-k (`_flan_topk_per_row_C`) with persistent raw `cudaMalloc` Split-K workspace and self-resetting `arrived[]` |
| `FLAN_ML5_FAST_FP32_GATE` / `BF16_GATE_SM120` / `FUSED_ROUTER_TOPK` | `1` / `1` / `1` | Native SM120 BF16 router GEMM + fused sigmoid-bias top-k (`_flan_bf16_router_C`) |
| `FLAN_ML5_FUSED_MTP_GRAPH` / `MTP_CACHE_ONLY_PREFILL` / `MTP_PREFILL_REUSE_EMBED` / `MTP_REUSE_DRAFT_TOPK` | `1` / `1` / `1` / `1` | Captures all 3 MTP drafts in one CUDA graph, skips attention/MoE on `skip_sample=True` prefill chunks on layer 40, reuses target HBM embeddings, and reuses step-0 draft top-k on MTP draft steps 1 & 2 (`-3%` step time at 64K+, zero acceptance loss) |
| `FLAN_ML5_MTP_LOCAL_ARGMAX` | `1` | Computes rank-local argmax before a 1-CTA IPC exchange instead of gathering full draft logits |
| `FLAN_ML5_MTP_DRAFT_SHORTLIST_MODE` / `V` / `MXFP8` / `W8A8` | `latin` / `65536` / `1` / `0` | Restricts MTP draft head to 65,536 Tekken-Latin tokens in MXFP8 (`102.2 MiB`/rank) with lossless target verification |
| `FLAN_ML5_TARGET_GREEDY_LOCAL_ARGMAX` | `1` | Rank-local greedy target verification over IPC |
| `FLAN_ML5_TARGET_DIST_STOCHASTIC` / `SYNC_MIN_REQS` | `1` / `1` | Zero-fallback zero-D2H-sync bit-exact 256-bin distributed radix `top_p`/`min_p`/`top_k` + MTP rejection sampler across TP=2 with TP-identical `all_unseeded` PRNG and `any_explicit_seed()` eligibility fix |
| `FLAN_ML5_LOCAL_GRAMMAR_MASK` | `1` | Coalesced 256-word local-shard grammar bitmask without all-gathering full logits |
| `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC` / `NCCL_P2P_LEVEL` | `1` / `SYS` | Enables FlashInfer PCIe IPC collectives on RTX 5090 (no NVLink) |
| `FLAN_ML5_PCIE_BULK_AR` / `PREFER_OVER_FI` / `ELEMS` / `INT8_PREFILL` / `PDL` / `AG` / `A2A` | `1` / `1` / `147456` / `0` / `1` / `1` / `1` | Custom SM120 4-subslot chunk-pipelined bit-exact BF16 TP=2 PCIe Gen5 bulk IPC collectives + `all_gather_i32` (`_flan_pcie_tp2_bulk_C`), preferred over FlashInfer from `M>=48` (`147,456` elements) |
| `VLLM_MISTRAL_ROUTED_MOE_OVERLAP` / `FLAN_ML5_PREFILL_MOE_OVERLAP` | `1` / `1` | Overlaps routed MoE execution with dense projections during decode and prefill |
| `FLAN_ML5_MOE_OVERLAP_HIGH_PRIO_SIDE` / `MAX_TOKENS` / `SIDE_AR_MAX_TOKENS` | `1` / `64` / `16` | High-priority side stream for overlapped routed MoE up to 64 tokens |
| `FLAN_ML5_MOE_OVERLAP_GREEN_SM_COUNT` / `PREFILL_GREEN_SM_COUNT` / `GREEN_MIN_TOKENS` | `128` / `112` / `16` | Rebalanced CUDA Green Context SM split (`128` side SMs on decode, `112` side SMs on eager prefill) so main-stream MXFP8, GDP, and sparse indexer never starve |
| `FLAN_ML5_GDP_ZERO_COPY` / `MAX_GEMV_BATCH` / `PREFILL_FUSED` / `PREFILL_ODD_O` | `1` / `4` / `1` / `1` | Fused SM120 GDP prefill (`_flan_gdp_prefill_C`: Householder-2 expand + `compute_log_decay` + `sigmoid` + Q/K L2-norm), odd-row `chunk_fwd_kernel_o_odd`, eager `gate_out` skip, and decode GEMV through `M=4` |
| `VLLM_SERVER_DEV_MODE` | `1` | Exposes `/sleep`, `/wake_up`, and `/is_sleeping` on loopback `127.0.0.1:18022` |
| `DO_NOT_TRACK` / `VLLM_NO_USAGE_STATS` / `VLLM_DO_NOT_TRACK` / `HF_HUB_DISABLE_TELEMETRY` | `1` | Disables all telemetry in vLLM and Hugging Face Hub |

## How the model, KV pool, and slots fit in memory

Measured on two RTX 5090 cards (`32,607 MiB` = `31.84 GiB` visible per card, `63.69 GiB` total) and a 64 GB DDR5 host (`60.4 GiB` visible):

| Allocation | Per GPU | Two GPUs | Host RAM | Notes |
| --- | ---: | ---: | ---: | --- |
| Loaded weights (FITQ 2.0 3.15 bpw + online MXFP8 + BF16 `lm_head` + MTP shortlist) | `20.70 GiB` | `41.40 GiB` | `~2.0 GiB` | `embed_tokens` stays in pinned host RAM via CUDA UVA |
| NVFP4 KV cache + FP8 sparse indexer (`1,756,794` tokens, `6.80 GB` cap) | `6.33 GiB` | `12.66 GiB` | — | `1.68×` the `1,048,576`-token window, shared across 16 slots; includes `0.02 GiB` encoder cache |
| Captured CUDA graphs (`[1, 2, 4, 8, 16, 32, 64]`) | `0.63 GiB` | `1.26 GiB` | — | Captured in `1 s` |
| Activations, NCCL/IPC scratch, and headroom | `4.18 GiB` | `8.37 GiB` | `~13.4 GiB` | Lowest free VRAM across the 1M prefill-contention gate: `1,364 MiB`/GPU (`1.33 GiB`/GPU; `2,724 MiB` across the 1M ramp); `46,052 MiB` (`45.0 GiB`) host RAM remained available |

## Level 2 sleep and wake

`r14-waveb8` enables pointer-preserving vLLM Level 2 sleep (`POST http://127.0.0.1:18022/sleep?level=2`) and wake (`POST http://127.0.0.1:18022/wake_up`). Sleep releases weight and KV allocations in `~0.24 s`, leaving `~2.26 GiB`/GPU of CUDA runtime/graph virtual address reservations while freeing `~29.1 GiB`/GPU. Wake reloads trunk weights, FITQ 2.0 shards, and MTP shortlist directly into their original device pointers in `~10.9 s` without recapturing CUDA graphs, re-certifying `kSafeScale` weights/scales fail-closed on reload. Post-wake KL against stock MXFP4 holds at `0.0186` nats (`95.43%` top-1, `0/923` high-confidence flips; [KL post-wake](../bench/results/20261227T180735Z-nemochonk-r14-waveb8/kl-postwake.json)).

## Rollback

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

Then remove the Wave B2–B6 environment variables (`FLAN_ML5_FITQ2_V3`, `FLAN_ML5_FITQ2_PREFILL_TC`, `FLAN_ML5_MXFP8_TC`, `FLAN_ML5_MXFP8_SAFE_SCALES`, `FLAN_ML5_NVFP4_PTX_DEQUANT`, `FLAN_ML5_NVFP4_PREFILL_COMPACT*`, `FLAN_ML5_MTP_CACHE_ONLY_PREFILL`, `FLAN_ML5_BF16_GATE_SM120`, `FLAN_ML5_FUSED_ROUTER_TOPK`, `FLAN_ML5_PCIE_BULK_*`, `FLAN_ML5_TARGET_DIST_STOCHASTIC`, `FLAN_ML5_LOCAL_GRAMMAR_MASK`, `FLAN_ML5_MOE_OVERLAP_GREEN_*`, `FLAN_ML5_PREFILL_MOE_OVERLAP`) and `--enable-sleep-mode` from the launch command.
