# Configuration

This page documents served release `r20-waveb14` (`ghcr.io/adrienbrault/nemochonk-nano-95b-a7b-2x-rtx5090@sha256:4ac51a8e330098da11308feecb6dd82bfa5008ae34353d339d1ea38e680f64f1`, tags `:2026-12-29-r20-waveb14` and `:latest`), launched by [scripts/serve.sh](../scripts/serve.sh) and validated offline by [scripts/profile.json](../scripts/profile.json).

## Served vLLM CLI flags

| Flag | Served value | Reason | Evidence |
| --- | --- | --- | --- |
| `--served-model-name` | `nemochonk-nano-95b-a7b` | Public OpenAI model identifier | [Gate](../bench/results/20261229T050759Z-nemochonk-r20-waveb14/gate.json) |
| `--tokenizer-mode` / `--config-format` / `--load-format` | `mistral` | Loads native Mistral Tekken tokenizer, `params.json`, and consolidated safetensors trunk | [Boot audit](../bench/results/20261229T050759Z-nemochonk-r20-waveb14/boot-audit.json) |
| `--tensor-parallel-size` | `2` | Splits weights and KV cache across two 32 GB RTX 5090 cards | [Boot audit](../bench/results/20261229T050759Z-nemochonk-r20-waveb14/boot-audit.json) |
| `--max-model-len` | `1048576` | Full 1M context window (`1,032,192` advertised to clients + `16,384` margin) | [Qualify](../bench/results/20261229T050759Z-nemochonk-r20-waveb14/qualify.json) |
| `--max-num-seqs` | `16` | Caps concurrent active sequences at 16 agents | [Qualify](../bench/results/20261229T050759Z-nemochonk-r20-waveb14/qualify.json) |
| `--kv-cache-memory-bytes` | `6800000000` | Fixes KV allocation at `6.33 GiB`/GPU (`1,756,794` NVFP4 KV tokens) so 1M prefills retain `1,610 / 1,610 MiB` free VRAM per GPU | [Gate](../bench/results/20261229T050759Z-nemochonk-r20-waveb14/gate.json) |
| `--no-enable-extensible-kv-cache` | enabled | Required alongside fixed KV allocation and pointer-preserving Level 2 sleep/wake | [Boot audit](../bench/results/20261229T050759Z-nemochonk-r20-waveb14/boot-audit.json) |
| `--max-num-batched-tokens` | `3072` | Unified prefill chunk size matching FITQ2 prefill `chunk=3072` and Green-144/128 while keeping 15 decode streams at `123 ms` p99 gap beside a 32.8K cold prefill | [Gate](../bench/results/20261229T050759Z-nemochonk-r20-waveb14/gate.json) |
| `--kernel-config` | `{"sparse_indexer_topk_backend":"per_row"}` | Routes sparse-indexer top-k through direct paged 4H FP8 indexer prefill (`_flan_fp8_mqa_4h_paged_C`), fused top-2048 (`_flan_fp8_mqa_4h_C`), and hybrid per-row top-k (`_flan_topk_per_row_C`), reaching `23,188 tok/s` at 128K and `21,159 tok/s` at 1M | [Qualify](../bench/results/20261229T050759Z-nemochonk-r20-waveb14/qualify.json) |
| `--compilation-config` | `{"cudagraph_capture_sizes":[1,2,4,8,16,32,64]}` | Captures CUDA graphs up to `16 × (1 + 3) = 64` verify tokens (`0.42 GiB`/GPU, `1 s` capture) | [Boot audit](../bench/results/20261229T050759Z-nemochonk-r20-waveb14/boot-audit.json) |
| `--speculative-config` | `{"method":"mtp","num_speculative_tokens":3}` | Native 3-step MTP speculative decoding (mean `2.05–2.86` tokens/step across floor cells at `T=1.0, top_p=0.95`) | [Qualify](../bench/results/20261229T050759Z-nemochonk-r20-waveb14/qualify.json) |
| `--limit-mm-per-prompt` | `{"image":256}` | Enables Pixtral vision up to 256 images per prompt (33-screenshot history and 16-image ingest verified) | [Gate](../bench/results/20261229T050759Z-nemochonk-r20-waveb14/gate.json) |
| `--reasoning-parser` / `--tool-call-parser` / `--enable-auto-tool-choice` | `mistral` | Separates `[THINK]` reasoning blocks and parses Mistral tool calls (`reasoning_history=all` verified by `N13`) | [Gate](../bench/results/20261229T050759Z-nemochonk-r20-waveb14/gate.json) |
| `--disable-custom-all-reduce` | enabled | Routes TP=2 collectives through SM120 fused PCIe-IPC, 2-slot async CE-DMA BF12-wire AllReduce, and 72/72 MXFP8 epilogue peer-store kernels instead of vLLM custom all-reduce | [Qualify](../bench/results/20261229T050759Z-nemochonk-r20-waveb14/qualify.json) |
| `--enable-prefix-caching` / `--enable-prompt-tokens-details` | enabled | Reuses prefix KV blocks and reports `cached_tokens` in OpenAI usage | [Gate](../bench/results/20261229T050759Z-nemochonk-r20-waveb14/gate.json) |
| `--async-scheduling` / `--enable-chunked-prefill` | enabled | Overlaps scheduler prep with GPU steps and interleaves prefills with decodes | [Qualify](../bench/results/20261229T050759Z-nemochonk-r20-waveb14/qualify.json) |
| `--enable-sleep-mode` | enabled | Enables `/sleep?level=2` (`0.22 s`) and `/wake_up` (`12.0 s` reload) | [KL post-wake](../bench/results/20261229T050759Z-nemochonk-r20-waveb14/kl-postwake.json) |
| `--enable-batch-sharded-sampling` | enabled | Shards vocabulary sampling across TP=2 ranks using zero-fallback 256-bin distributed radix `top_p`/`min_p`/`top_k` sampling with delta-hist tail | [Qualify](../bench/results/20261229T050759Z-nemochonk-r20-waveb14/qualify.json) |

## Environment variables

The measured overlay image (`r20-waveb14`) keeps the `FLAN_ML5_*` environment variable names compiled into `docker/flan_ml5_1m.py` and `docker/patches/*.py` so the build matches the qualified digest byte for byte.

### Precision, memory layout, and KV cache

| Variable | Served value | Purpose |
| --- | --- | --- |
| `FLAN_ML5_FITQ_DIR` | `/fitq-shards` | Mount path holding all 29 pre-packed TP=2 FITQ 2.0 MoE layer shards (`L03..L37` + MTP `L40`) |
| `FLAN_ML5_ONLINE_MXFP8_TRUNK` | `1` | Quantizes dense attention, shared-expert and GDP trunk weights to MXFP8 on load |
| `FLAN_ML5_ONLINE_MXFP8_GDP` | `1` | Keeps Gated DeltaNet projections in MXFP8 |
| `FLAN_ML5_ONLINE_MXFP8_VISION` | `1` | Quantizes the Pixtral vision encoder to MXFP8 on load |
| `FLAN_ML5_ONLINE_MXFP8_LM_HEAD` / `BF12_LM_HEAD` | `0` / `1` | Replaces raw BF16 `lm_head` with bit-exact SM120 BF12+CSR (`_flan_bf12_csr_lm_head_C`: `-191.2 MiB`/GPU, `1.35–1.41×` faster vs cuBLAS, pointer-preserving L2 wake; avoids MXFP8 `lm_head` KL regression to `0.0201`) |
| `FLAN_ML5_CPU_EMBED` / `CPU_EMBED_REPLICATED` | `1` / `1` | Places replicated full-vocab `embed_tokens` in pinned host RAM (`~2.0 GiB`, zero-copy CUDA UVA lookup, eliminates TP embedding all-reduce) |
| `FLAN_ML5_NVFP4_KV` | `1` | Enables 288-byte NVFP4 sparse-MQA KV cache with FP8 indexer |
| `FLAN_ML5_NVFP4_PREFILL_WS_ROWS` | `1` | Routes 100% of prefill and mixed tokens through native SM120 NVFP4 Sparse-MQA CUDA (`-32 MiB`/GPU, zero Triton fallback) |
| `FLAN_ML5_NVFP4_PTX_DEQUANT` / `SMQA_FAST_DEQUANT` | `1` / `1` | Uses SM120 PTX 9.2 BF16x2 direct dequant (`0-ULP`) for NVFP4 KV cache reads |
| `FLAN_ML5_SPARSE_MQA_NVFP4_CUDA` / `SMQA_PACKED_K` / `SMQA_LOCAL_AG_OVERLAP` / `SMQA_INDEXER_BEFORE_QKV` / `NVFP4_PREFILL_COMPACT` | `1` / `1` / `1` / `1` / `0` | Native SM120 NVFP4 Sparse-MQA CUDA (`_flan_sparse_mqa_nvfp4_C`) with Packed-K `29 KiB` SMEM (`3 CTAs/SM` prefill), indexer-before-QKV, and local-shard Sparse-MQA overlapped with deferred `tp2_all_gather_i32_packed` |
| `FLAN_ML5_SKIP_VISION_WS_LINEAR` | `1` | Frees unused vision workspace allocations during text steps |
| `FLAN_ML5_VRAM_CAP_FRAC` | `0` | Disables legacy dynamic cap in favor of explicit `--kv-cache-memory-bytes 6800000000` |
| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` | `256` | Bounds sparse-indexer logit workspace during long prefills |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | Reduces VRAM fragmentation across long prefills and sleep/wake cycles |

### SM120 kernels, collectives, overlap, and MTP

| Variable | Served value | Purpose |
| --- | --- | --- |
| `FLAN_ML5_FITQ2_V3` / `FUSED_PERSIST` / `FUSED_PERSIST_MIN_M` / `PDL` / `FP32_OUT` / `V3_MIN_M` / `V3_TC_MIN_M` | `1` / `1` / `8` / `1` / `1` / `4` / `4` | Single-kernel persistent fused FITQ 2.0 v3 decode (`61` regs, 4-stage K-ring + PDL from `M>=8`, direct FP32 output into `ws.ar_f32_to_bf16_rmsnorm`) + 4-CTA/SM v3-TC (`M>=4`, v2 for `M=1`) |
| `FLAN_ML5_FITQ2_V3_SIDE_MAX_CTAS` | `0` | Uncapped side-stream CTAs (Green Context handles SM partitioning) |
| `FLAN_ML5_FITQ2_PREFILL_TC` / `PREFILL_B12` / `PREFILL_CHUNK` | `1` / `1` / `3072` | Zero-materialization grouped SM120 TC FITQ 2.0 prefill (`_flan_fitq2_prefill_tc_C`: B-decode-before-A-wait + 8-bit `mb_mask` + 3-buf retired-slab epilogue) with unified `3072`-token chunking |
| `FLAN_ML5_FAST_MXFP8_GEMV` / `MXFP8_TC` / `TC_MODE` / `SAFE_SCALES` / `MAX_M` / `LARGE_M_MAX_ELEMS` / `B12_M16_MODE` / `MXFP8_AUTOTUNE` | `1` / `1` / `w8a16` / `1` / `64` / `28311552` / `1` / `1` | Transpose-free 256-bit `v8.b32` SM120 W8A16 small-M MXFP8 TC with PTX 9.2 `cvt.rn.bf16x2.e4m3x2`, `M16_MODE=1`, `kSafeScale` certification, and per-device FlashInfer CUTLASS `mm_mxfp8` autotuning across all 209 prefill GEMMs |
| `FLAN_ML5_MXFP8_EPILOGUE_PEER_STORE` / `EPILOGUE_PEER_MIN_M` / `SHARED_W2_PEER_STORE` / `SHARED_W2_PEER_MIN_M` / `ATTN_ONLY_PEER_STORE` | `1` / `24` / `1` / `24` / `1` | Complete 72/72 (100%) fused MXFP8 epilogue direct peer-store: Slot 0 covers 32 `o_proj` + 4 dense `w2`, Aux Slot 1 (`+4 MiB` inside existing `16 MiB` workspace, `0 B` extra VRAM) covers 28 MoE `shared_experts.w2 -> wide_norm`, and Dynamo-safe `mistral_large5_attn_only_tail` covers 8 attention-only GDN `o_proj -> wide_norm` |
| `FLAN_ML5_INDEXER_NATIVE_NEXT_N` / `4H_SM120` / `PREFILL_SM120` / `FUSED_TOPK` / `PAGED_PREFILL` / `PAGED_LDM` / `SHORT_CTX_BYPASS` / `PRUNE_DEFER_MARGIN` / `TP2_SHARD` | `1` / `1` / `1` / `1` / `1` / `1` / `1` / `64` / `1` | Direct paged 4-head FP8 indexer prefill (`_flan_fp8_mqa_4h_paged_C`: single-barrier 3-stage `cp.async` + `ldmatrix.x4` + `L<=2048` short-context bypass, `+216 MiB`/GPU free VRAM) + streaming fused top-2048 (`>=49,152` KV) and TP=2 query sharding |
| `FLAN_ML5_TOPK_SM120` | `1` | Hybrid Split-K/streaming SM120 per-row sparse top-k (`_flan_topk_per_row_C`) with persistent raw `cudaMalloc` Split-K workspace and self-resetting `arrived[]` |
| `FLAN_ML5_FAST_FP32_GATE` / `BF16_GATE_SM120` / `FUSED_ROUTER_TOPK` | `1` / `1` / `1` | Native SM120 BF16 router GEMM + fused sigmoid-bias top-k (`_flan_bf16_router_C`) |
| `FLAN_ML5_FUSED_MTP_GRAPH` / `MTP_FUSE_MOE_AR` / `MTP_CACHE_ONLY_PREFILL` / `MTP_PREFILL_REUSE_EMBED` / `MTP_REUSE_DRAFT_TOPK` | `1` / `1` / `1` / `1` / `1` | Captures all 3 MTP drafts in one CUDA graph with fused MTP MoE AR+RMSNorm, skips attention/MoE on `skip_sample=True` prefill chunks on layer 40, reuses target HBM embeddings, and reuses step-0 draft top-k on MTP draft steps 1 & 2 |
| `FLAN_ML5_MTP_LOCAL_ARGMAX` | `1` | Computes rank-local argmax before a 1-CTA IPC exchange instead of gathering full draft logits |
| `FLAN_ML5_MTP_DRAFT_SHORTLIST_MODE` / `V` / `MXFP8` / `W8A8` | `latin` / `65536` / `1` / `0` | Restricts MTP draft head to 65,536 Tekken-Latin tokens in MXFP8 (`102.2 MiB`/rank) with bit-exact BF12+CSR target verification |
| `FLAN_ML5_TARGET_GREEDY_LOCAL_ARGMAX` | `1` | Rank-local greedy target verification over IPC |
| `FLAN_ML5_TARGET_DIST_STOCHASTIC` / `SYNC_MIN_REQS` / `TAIL_FAST_DELTA` | `1` / `1` / `1` | Zero-fallback zero-D2H-sync bit-exact 256-bin distributed radix `top_p`/`min_p`/`top_k` + MTP rejection sampler across TP=2 with delta-hist tail (`_flan_pcie_tp2_bulk_C`), TP-identical `all_unseeded` PRNG, and `any_explicit_seed()` eligibility fix |
| `FLAN_ML5_LOCAL_GRAMMAR_MASK` | `1` | Coalesced 256-word local-shard grammar bitmask without all-gathering full logits |
| `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC` / `NCCL_P2P_LEVEL` | `1` / `SYS` | Enables FlashInfer PCIe IPC collectives on RTX 5090 (no NVLink) |
| `FLAN_ML5_PCIE_BULK_BUF_MIB` / `PCIE_BULK_AR` / `MIN_ELEMS` / `PREFER_OVER_FI` / `PREFER_OVER_FI_ELEMS` | `16` / `1` / `49152` / `1` / `49152` | `16 MiB` 2-slot FIFO SM120 PCIe Gen5 bulk IPC + async CE-DMA collectives (`_flan_pcie_tp2_bulk_C`), preferred over FlashInfer from `49,152` elements |
| `FLAN_ML5_PCIE_BULK_AR_DMA_BF12` / `DMA_BF12_MIN_ELEMS` / `FUSED_AR_WIDE` / `FUSED_ROUTED_AR_NORM` / `FUSED_MTP_AR_NORM` / `ASYNC_PREFILL_DMA` / `PREFILL_PINGPONG` / `PACKED_AG` / `DMA_UNPACK_WIDE_MAX_CTAS` | `1` / `786432` / `1` / `1` / `1` / `1` / `1` / `1` / `256` | Zero-SM Copy-Engine PCIe DMA + bit-exact BF12-wire AllReduce (`32.4 GB/s` effective), 2-microbatch prefill ping-pong, uncapped 2-CTA/SM `dma2_bf12_unpack`, `3×21`-bit packed `all_gather_i32`, and fused routed/MTP AR+RMSNorm |
| `VLLM_MISTRAL_ROUTED_MOE_OVERLAP` / `FLAN_ML5_PREFILL_MOE_OVERLAP` | `1` / `1` | Overlaps routed MoE execution with dense projections during decode and prefill |
| `FLAN_ML5_MOE_OVERLAP_HIGH_PRIO_SIDE` / `MAX_TOKENS` / `SIDE_AR_MAX_TOKENS` | `1` / `64` / `16` | High-priority side stream for overlapped routed MoE up to 64 tokens |
| `FLAN_ML5_MOE_OVERLAP_GREEN_SM_COUNT` / `PREFILL_GREEN_SM_COUNT` / `GREEN_MIN_TOKENS` / `PREFILL_GREEN_MIN_TOKENS` / `PREFILL_SIDE_EPILOGUE` | `144` / `128` / `16` / `129` / `0` | CUDA Green Context SM split (`144` side SMs on decode, `128` side SMs on eager prefill `>=129` tokens) |
| `FLAN_ML5_GDP_ZERO_COPY` / `MAX_GEMV_BATCH` / `PREP_EXACT_SPLITK` / `PREFILL_FUSED` / `PREFILL_B12_CONV` / `PREFILL_B12_WY_MODE` / `PREFILL_ODD_O` | `1` / `4` / `1` / `1` / `1` / `2` / `1` | Fused SM120 GDP prefill (`_flan_gdp_prefill_C`: `5A` conv1d+expand+L2norm + `5B+` kkt+inv+recompute_wu + cached `chunk_indices`), exact `gdp_decode_prep` `SPLIT_K=12`, generalized `chunk_fwd_kernel_o_last_step`, and decode GEMV through `M=4` |
| `VLLM_SERVER_DEV_MODE` | `1` | Exposes `/sleep`, `/wake_up`, and `/is_sleeping` on loopback `127.0.0.1:18022` |
| `DO_NOT_TRACK` / `VLLM_NO_USAGE_STATS` / `VLLM_DO_NOT_TRACK` / `HF_HUB_DISABLE_TELEMETRY` | `1` | Disables all telemetry in vLLM and Hugging Face Hub |

## How the model, KV pool, and slots fit in memory

Measured on two RTX 5090 cards (`32,607 MiB` = `31.84 GiB` visible per card, `63.69 GiB` total) and a 64 GB DDR5 host (`60.4 GiB` visible):

| Allocation | Per GPU | Two GPUs | Host RAM | Notes |
| --- | ---: | ---: | ---: | --- |
| Loaded weights (FITQ 2.0 3.15 bpw + online MXFP8 + BF12+CSR `lm_head` + MTP shortlist) | `20.49 GiB` | `40.98 GiB` | `~2.0 GiB` | BF12+CSR `lm_head` saves `191.2 MiB`/GPU; replicated `embed_tokens` stays in pinned host RAM via CUDA UVA |
| NVFP4 KV cache + FP8 sparse indexer (`1,756,794` tokens, `6.80 GB` cap) | `6.33 GiB` | `12.66 GiB` | — | `1.68×` the `1,048,576`-token window, shared across 16 slots; includes `0.02 GiB` encoder cache |
| Captured CUDA graphs (`[1, 2, 4, 8, 16, 32, 64]`) | `0.42 GiB` | `0.84 GiB` | — | Captured in `1 s` |
| Activations, IPC scratch, and headroom | `4.60 GiB` | `9.21 GiB` | `~19.5 GiB` | Lowest free VRAM across 54 samples during the 1M deep prefill: **`1,610 / 1,610 MiB`/GPU** (`+216 MiB`/GPU over `r17`); `39,793 MiB` (`38.9 GiB`) host RAM remained available (`0` swap growth) |

## Level 2 sleep and wake

`r20-waveb14` keeps pointer-preserving vLLM Level 2 sleep (`POST http://127.0.0.1:18022/sleep?level=2`) and 3-step wake (`POST /wake_up?tags=weights`, `POST /collective_rpc {"method":"reload_weights"}`, `POST /wake_up?tags=kv_cache`). Sleep releases weight and KV allocations in `0.22 s`, leaving `~2.26 GiB`/GPU of CUDA runtime/graph virtual address reservations while freeing `~29.1 GiB`/GPU. Wake reloads trunk weights, FITQ 2.0 shards, bit-exact BF12+CSR `lm_head`, and MTP shortlist directly into their original device pointers in `12.0 s` without recapturing CUDA graphs, re-certifying `kSafeScale` weights/scales fail-closed on reload (verified across a `26 GiB`/GPU `0xAB` VRAM overwrite). Post-wake KL against stock MXFP4 holds at `0.0179` nats (`95.43%` top-1, `code 0.0100`, `0/923` high-confidence flips; [KL post-wake](../bench/results/20261229T050759Z-nemochonk-r20-waveb14/kl-postwake.json)).

## Rollback

To roll back to `r19-waveb13` (`sha256:bd630623fc7541db458b90e6561bd0e04a23505b8bbf13692f2dfa0a422ba1b5`):

```sh
docker pull ghcr.io/adrienbrault/nemochonk-nano-95b-a7b-2x-rtx5090@sha256:bd630623fc7541db458b90e6561bd0e04a23505b8bbf13692f2dfa0a422ba1b5
export NEMOCHONK_IMAGE_DIGEST=sha256:bd630623fc7541db458b90e6561bd0e04a23505b8bbf13692f2dfa0a422ba1b5
```

To roll back to `r18-waveb12` (`sha256:392871eddcb37f2462ac33202802af3c55088926b2112dd1f2982eeef11a4947`):

```sh
docker pull ghcr.io/adrienbrault/nemochonk-nano-95b-a7b-2x-rtx5090@sha256:392871eddcb37f2462ac33202802af3c55088926b2112dd1f2982eeef11a4947
export NEMOCHONK_IMAGE_DIGEST=sha256:392871eddcb37f2462ac33202802af3c55088926b2112dd1f2982eeef11a4947
```

To roll back to `r17-waveb11` (`sha256:79edfc866a0fcbdad016bdcfa4035697149232249572215317b02fd369e24d4d`):

```sh
docker pull ghcr.io/adrienbrault/nemochonk-nano-95b-a7b-2x-rtx5090@sha256:79edfc866a0fcbdad016bdcfa4035697149232249572215317b02fd369e24d4d
export NEMOCHONK_IMAGE_DIGEST=sha256:79edfc866a0fcbdad016bdcfa4035697149232249572215317b02fd369e24d4d
```

Or to roll back to the pre-Wave-B FITQ 2.0 baseline (`r2-fitq2`):

```sh
docker build --target r2-fitq2 -t nemochonk-vllm:r2-fitq2 docker/
export NEMOCHONK_IMAGE=$(docker image inspect -f '{{.Id}}' nemochonk-vllm:r2-fitq2)
```
