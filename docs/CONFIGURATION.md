# Configuration

This page documents served release `r12-waveb6` (`ghcr.io/adrienbrault/nemochonk-nano-95b-a7b-2x-rtx5090@sha256:9d083820f7349e0d94344f2d283d23f35798c08e3b38134187ddf444de4bec44`, tags `:2026-12-27-r12-waveb6` and `:latest`; [publish record](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/publish.json)), launched by [scripts/serve.sh](../scripts/serve.sh) and validated offline by [scripts/profile.json](../scripts/profile.json).

## Served vLLM CLI flags

| Flag | Served value | Reason | Evidence |
| --- | --- | --- | --- |
| `--served-model-name` | `nemochonk-nano-95b-a7b` | Public OpenAI model identifier | [Gate](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/gate.json) |
| `--tokenizer-mode` / `--config-format` / `--load-format` | `mistral` | Loads native Mistral Tekken tokenizer, `params.json`, and consolidated safetensors trunk | [Boot audit](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/boot-audit.json) |
| `--tensor-parallel-size` | `2` | Splits weights and KV cache across two 32 GB RTX 5090 cards | [Boot audit](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/boot-audit.json) |
| `--max-model-len` | `1048576` | Full 1M context window (`1,032,192` advertised to clients + `16,384` margin) | [Qualify](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/qualify.json) |
| `--max-num-seqs` | `16` | Caps concurrent active sequences at 16 agents | [Qualify](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/qualify.json) |
| `--kv-cache-memory-bytes` | `6800000000` | Fixes KV allocation at `6.33 GiB`/GPU (`1,756,794` NVFP4 KV tokens) so 512K prefills retain `1,254 MiB` free VRAM per GPU | [Gate](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/gate.json) |
| `--no-enable-extensible-kv-cache` | enabled | Required alongside fixed KV allocation and pointer-preserving Level 2 sleep/wake | [Boot audit](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/boot-audit.json) |
| `--max-num-batched-tokens` | `2048` | Bounds prefill chunk size so 15 concurrent decodes stay responsive beside long cold prefills | [Gate](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/gate.json) |
| `--kernel-config` | `{"sparse_indexer_topk_backend":"per_row"}` | Replaces persistent top-k with per-row top-k on the sparse indexer, lifting 66K cached-code c16 aggregate to `2,838.1 tok/s` on `r12-waveb6` | [Qualify](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/qualify.json) |
| `--compilation-config` | `{"cudagraph_capture_sizes":[1,2,4,8,16,32,64]}` | Captures CUDA graphs up to `16 × (1 + 3) = 64` verify tokens (`0.64 GiB`/GPU, `1 s` capture) | [Boot audit](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/boot-audit.json) |
| `--speculative-config` | `{"method":"mtp","num_speculative_tokens":3}` | Native 3-step MTP speculative decoding (mean `2.43–2.84` tokens/step across floor cells) | [Qualify](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/qualify.json) |
| `--limit-mm-per-prompt` | `{"image":256}` | Enables Pixtral vision up to 256 images per prompt (33-screenshot history and 16-image ingest verified) | [Gate](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/gate.json) |
| `--reasoning-parser` / `--tool-call-parser` / `--enable-auto-tool-choice` | `mistral` | Separates `[THINK]` reasoning blocks and parses Mistral tool calls | [Gate](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/gate.json) |
| `--disable-custom-all-reduce` | enabled | Routes TP=2 collectives through FlashInfer PCIe IPC and custom SM120 4-subslot pipelined bulk IPC instead of vLLM custom all-reduce | [Qualify](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/qualify.json) |
| `--enable-prefix-caching` / `--enable-prompt-tokens-details` | enabled | Reuses prefix KV blocks and reports `cached_tokens` in OpenAI usage | [Gate](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/gate.json) |
| `--async-scheduling` / `--enable-chunked-prefill` | enabled | Overlaps scheduler prep with GPU steps and interleaves prefills with decodes | [Qualify](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/qualify.json) |
| `--enable-sleep-mode` | enabled | Enables `/sleep?level=2` (`0.23 s`, `~2.4 GiB`/GPU residual) and `/wake_up` (`8.1 s` reload) | [KL post-wake](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/kl-postwake.json) |
| `--enable-batch-sharded-sampling` | enabled | Shards vocabulary sampling across TP=2 ranks to avoid gathering full `[B, 131072]` logits per step | [Qualify](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/qualify.json) |

## Environment variables

The measured overlay image (`r12-waveb6`) keeps the `FLAN_ML5_*` environment variable names compiled into `docker/flan_ml5_1m.py` and `docker/patches/*.py` so the build matches the qualified digest byte for byte.

### Precision, memory layout, and KV cache

| Variable | Served value | Purpose |
| --- | --- | --- |
| `FLAN_ML5_FITQ_DIR` | `/fitq-shards` | Mount path holding all 29 pre-packed TP=2 FITQ 2.0 MoE layer shards (`L03..L37` + MTP `L40`) |
| `FLAN_ML5_ONLINE_MXFP8_TRUNK` | `1` | Quantizes dense attention, shared-expert and GDP trunk weights to MXFP8 on load |
| `FLAN_ML5_ONLINE_MXFP8_GDP` | `1` | Keeps Gated DeltaNet projections in MXFP8 |
| `FLAN_ML5_ONLINE_MXFP8_VISION` | `1` | Quantizes the Pixtral vision encoder to MXFP8 on load |
| `FLAN_ML5_ONLINE_MXFP8_LM_HEAD` | `0` | Keeps target `lm_head` in lossless BF16 (`0.0173` KL vs `0.0201` with MXFP8 `lm_head`) |
| `FLAN_ML5_CPU_EMBED` | `1` | Places `embed_tokens` in pinned host RAM (`~2.0 GiB`, zero-copy CUDA UVA lookup) |
| `FLAN_ML5_NVFP4_KV` | `1` | Enables 288-byte NVFP4 sparse-MQA KV cache with FP8 indexer |
| `FLAN_ML5_NVFP4_PREFILL_WS_ROWS` | `32768` | Caps the NVFP4 KV prefill scratch workspace to 32,768 rows (`32 MiB`) |
| `FLAN_ML5_NVFP4_PTX_DEQUANT` | `1` | Uses SM120 inline PTX `cvt.rn.f16x2.e2m1x2` for bit-exact NVFP4 KV dequantization |
| `FLAN_ML5_NVFP4_PREFILL_COMPACT` / `MIN_TOKENS` / `MIN_SUBCHUNK` | `1` / `128` / `2048` | Single-pass bit-packed (`214 KiB`) unique-row BF16 Sparse-MQA prefill gather past 32K, lifting 32K→512K prefill `+4.1%` to `+9.2%` |
| `FLAN_ML5_SKIP_VISION_WS_LINEAR` | `1` | Frees unused vision workspace allocations during text steps |
| `FLAN_ML5_VRAM_CAP_FRAC` | `0` | Disables legacy dynamic cap in favor of explicit `--kv-cache-memory-bytes 6800000000` |
| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` | `256` | Bounds sparse-indexer logit workspace during 512K prefills |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | Reduces VRAM fragmentation across long prefills and sleep/wake cycles |

### SM120 kernels, collectives, overlap, and MTP

| Variable | Served value | Purpose |
| --- | --- | --- |
| `FLAN_ML5_FITQ2_V3` / `V3_MIN_M` / `V3_TC_MIN_M` | `1` / `8` / `8` | Enables persistent swap-AB `m16n8k16` SM120 FITQ 2.0 v3 decode TC kernels (`_flan_fitq2_ml5_v3_C`) |
| `FLAN_ML5_FITQ2_V3_SIDE_MAX_CTAS` | `0` | Uncapped side-stream CTAs (Green Context handles SM partitioning) |
| `FLAN_ML5_FITQ2_PREFILL_TC` | `1` | Zero-materialization grouped SM120 TC FITQ 2.0 prefill (`_flan_fitq2_prefill_tc_C`) |
| `FLAN_ML5_FAST_MXFP8_GEMV` / `MXFP8_TC` / `TC_MODE` / `SAFE_SCALES` / `MAX_M` | `1` / `1` / `w8a16` / `1` / `64` | Lossless SM120 W8A16 small-M MXFP8 TC (`_flan_mxfp8_smallm_C`) with `kSafeScale` certification (`UE8M0 [10,142]` + zero E4M3 NaN weights, fail-closed L2 wake), 2-warp `M=1` GEMV, XOR-swizzled `BM=32/64`, and 8 MiB stream/capture-disjoint Split-K pool |
| `FLAN_ML5_FAST_FP32_GATE` / `BF16_GATE_SM120` / `FUSED_ROUTER_TOPK` | `1` / `1` / `1` | Native SM120 BF16 router GEMM + fused sigmoid-bias top-k (`_flan_bf16_router_C`) |
| `FLAN_ML5_FUSED_MTP_GRAPH` / `MTP_CACHE_ONLY_PREFILL` | `1` / `1` | Captures all three MTP draft iterations in one CUDA graph and skips attention/MoE on `skip_sample=True` prefill chunks on MTP layer 40 (atomic KV + indexer cache write) |
| `FLAN_ML5_MTP_LOCAL_ARGMAX` | `1` | Computes rank-local argmax before a 1-CTA IPC exchange instead of gathering full draft logits |
| `FLAN_ML5_MTP_DRAFT_SHORTLIST_MODE` / `V` / `MXFP8` / `W8A8` | `latin` / `65536` / `1` / `0` | Restricts MTP draft head to 65,536 Tekken-Latin tokens in MXFP8 (`102.2 MiB`/rank) with lossless target verification |
| `FLAN_ML5_TARGET_GREEDY_LOCAL_ARGMAX` | `1` | Rank-local greedy target verification over IPC |
| `FLAN_ML5_TARGET_DIST_STOCHASTIC` / `SYNC_MIN_REQS` | `1` / `2` | Fused C++ exact distributed top-64 stochastic verification and sampling across TP=2 |
| `FLAN_ML5_LOCAL_GRAMMAR_MASK` | `1` | Applies grammar bitmasks per vocabulary shard locally without all-gathering full logits |
| `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC` / `NCCL_P2P_LEVEL` | `1` / `SYS` | Enables FlashInfer PCIe IPC collectives on RTX 5090 (no NVLink) |
| `FLAN_ML5_PCIE_BULK_AR` / `PREFER_OVER_FI` / `ELEMS` / `INT8_PREFILL` / `PDL` / `AG` / `A2A` | `1` / `1` / `147456` / `0` / `1` / `1` / `1` | Custom SM120 4-subslot chunk-pipelined bit-exact BF16 TP=2 PCIe Gen5 bulk IPC collectives (`_flan_pcie_tp2_bulk_C`), preferred over FlashInfer from `M>=48` (`147,456` elements) with opt-in INT8 prefill disabled by default |
| `VLLM_MISTRAL_ROUTED_MOE_OVERLAP` / `FLAN_ML5_PREFILL_MOE_OVERLAP` | `1` / `1` | Overlaps routed MoE execution with dense projections during decode and prefill |
| `FLAN_ML5_MOE_OVERLAP_HIGH_PRIO_SIDE` / `MAX_TOKENS` / `SIDE_AR_MAX_TOKENS` | `1` / `64` / `16` | High-priority side stream for overlapped routed MoE up to 64 tokens |
| `FLAN_ML5_MOE_OVERLAP_GREEN_SM_COUNT` / `GREEN_MIN_TOKENS` | `144` / `16` | Partitions 144 SMs via CUDA Green Context at `M>=16` to prevent side-stream SM starvation |
| `FLAN_ML5_GDP_ZERO_COPY` | `1` | Eliminates intermediate copies on the Gated DeltaNet path |
| `VLLM_SERVER_DEV_MODE` | `1` | Exposes `/sleep`, `/wake_up`, and `/is_sleeping` on loopback `127.0.0.1:18022` |
| `DO_NOT_TRACK` / `VLLM_NO_USAGE_STATS` / `VLLM_DO_NOT_TRACK` / `HF_HUB_DISABLE_TELEMETRY` | `1` | Disables all telemetry in vLLM and Hugging Face Hub |

## How the model, KV pool, and slots fit in memory

Measured on two RTX 5090 cards (`32,607 MiB` = `31.84 GiB` visible per card, `63.69 GiB` total) and a 64 GB DDR5 host (`60.4 GiB` visible):

| Allocation | Per GPU | Two GPUs | Host RAM | Notes |
| --- | ---: | ---: | ---: | --- |
| Loaded weights (FITQ 2.0 3.15 bpw + online MXFP8 + BF16 `lm_head` + MTP shortlist) | `20.70 GiB` | `41.40 GiB` | `~2.0 GiB` | `embed_tokens` stays in pinned host RAM via CUDA UVA |
| NVFP4 KV cache + FP8 sparse indexer (`1,756,794` tokens, `6.80 GB` cap) | `6.33 GiB` | `12.66 GiB` | — | `1.68×` the `1,048,576`-token window, shared across 16 slots; includes `0.02 GiB` encoder cache |
| Captured CUDA graphs (`[1, 2, 4, 8, 16, 32, 64]`) | `0.64 GiB` | `1.28 GiB` | — | Captured in `1 s` |
| Activations, NCCL/IPC scratch, and headroom | `4.17 GiB` | `8.35 GiB` | `~15.9 GiB` | Lowest free VRAM across the 512K ramp and prefill-contention gate: `1,254 MiB`/GPU (`1.22 GiB`/GPU); `43,451 MiB` (`42.4 GiB`) host RAM remained available |

## Level 2 sleep and wake

`r12-waveb6` enables pointer-preserving vLLM Level 2 sleep (`POST http://127.0.0.1:18022/sleep?level=2`) and wake (`POST http://127.0.0.1:18022/wake_up`). Sleep releases weight and KV allocations in `~0.23 s`, leaving `~2.37 GiB`/GPU of CUDA runtime/graph virtual address reservations while freeing `~29.5 GiB`/GPU. Wake reloads trunk weights, FITQ 2.0 shards, and MTP shortlist directly into their original device pointers in `~8.1 s` without recapturing CUDA graphs, re-certifying `kSafeScale` weights/scales fail-closed on reload. Post-wake KL against stock MXFP4 holds at `0.0178` nats (`95.31%` top-1; [KL post-wake](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/kl-postwake.json)) and post-wake `c16` decode numerics pass `WITHIN_FLOOR` ([Numerics post-wake](../bench/results/20261227T122357Z-nemochonk-r12-waveb6/numerics-postwake-vs-cold.json)).

## Rollback

To roll back to `r11-waveb5` (`sha256:ea7e3d7ac469965277e1e974bee745c9e93c366a1cd33ea70adfd37913c37ef0`):

```sh
docker pull ghcr.io/adrienbrault/nemochonk-nano-95b-a7b-2x-rtx5090@sha256:ea7e3d7ac469965277e1e974bee745c9e93c366a1cd33ea70adfd37913c37ef0
export NEMOCHONK_IMAGE_DIGEST=sha256:ea7e3d7ac469965277e1e974bee745c9e93c366a1cd33ea70adfd37913c37ef0
```

Or to roll back to the pre-Wave-B FITQ 2.0 baseline (`r2-fitq2`):

```sh
docker build --target r2-fitq2 -t nemochonk-vllm:r2-fitq2 docker/
export NEMOCHONK_IMAGE=$(docker image inspect -f '{{.Id}}' nemochonk-vllm:r2-fitq2)
```

Then remove the Wave B2–B6 environment variables (`FLAN_ML5_FITQ2_V3`, `FLAN_ML5_FITQ2_PREFILL_TC`, `FLAN_ML5_MXFP8_TC`, `FLAN_ML5_MXFP8_SAFE_SCALES`, `FLAN_ML5_NVFP4_PTX_DEQUANT`, `FLAN_ML5_NVFP4_PREFILL_COMPACT*`, `FLAN_ML5_MTP_CACHE_ONLY_PREFILL`, `FLAN_ML5_BF16_GATE_SM120`, `FLAN_ML5_FUSED_ROUTER_TOPK`, `FLAN_ML5_PCIE_BULK_*`, `FLAN_ML5_TARGET_DIST_STOCHASTIC`, `FLAN_ML5_LOCAL_GRAMMAR_MASK`, `FLAN_ML5_MOE_OVERLAP_GREEN_*`, `FLAN_ML5_PREFILL_MOE_OVERLAP`) and `--enable-sleep-mode` from the launch command.
