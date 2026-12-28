# Mistral 5 NemoChonk-Nano-95B-A7B on two RTX 5090s

<!-- sonde-llm:card:start variant=base -->

![Recipe card: Mistral 5 NemoChonk Nano (r17-waveb11), measured 2026-12-28](docs/img/recipe-card-5e9c46e9.png)

<!-- sonde-llm:card:end -->

Serving configuration, multi-stage vLLM Dockerfile, SM120 CUDA extensions, launch scripts and benchmarks for Mistral 5 NemoChonk-Nano-95B-A7B on two NVIDIA RTX 5090 cards.

**Goal.** Run up to 16 concurrent coding agents at 1M context on two RTX 5090s and 64 GB host RAM, balancing model fidelity, throughput and vision support.

- **Model** ([Sources and licences](THIRD_PARTY.md))
  - [abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw) merged with [chleba/breadchonk-nano-95b-lora](https://huggingface.co/chleba/breadchonk-nano-95b-lora) (`41.0 GiB` VRAM + `2.0 GiB` host RAM)
    - Mixed FITQ 2.0 routed experts (`fq2p5`–`fq4`, 3.15 bpw average, dead-neuron masks folded in) and MTP `s125` `fq3` head
    - BreadChonk v3 JEPA rsLoRA merged in FP32 onto all 88 DSA and shared-expert targets via [checkpoint exporter](tools/export_ml5_fitq2.py)
    - Online MXFP8 trunk, Gated DeltaNet and Pixtral vision; bit-exact BF12+CSR `lm_head` (`-191.2 MiB`/GPU); BF16 `embed_tokens` in host RAM (CUDA UVA)
- **Engine** ([Docker build](docker/README.md) · [Configuration](docs/CONFIGURATION.md))
  - [vLLM nightly](https://hub.docker.com/r/vllm/vllm-openai) with [Mistral 5 NemoChonk preview](https://github.com/mistral/Mistral5-NemoChonk-Preview) (`TP=2`), extended by [docker/Dockerfile](docker/Dockerfile)
    - Nine zero-spill `sm_120a` CUDA extensions (`337` entries): per-device autotuned FlashInfer CUTLASS `mm_mxfp8` across all 209 prefill GEMMs, `v8.b32` MXFP8 small-M decode (`BM=16/32/64`, zero Split-K), async CE-DMA BF12 AR + packed 21-bit AG + fused routed AR+RMSNorm, zero-alloc K-parallel 4H indexer fixup, 4-CTA/SM FITQ 2.0 v3-TC + unified `chunk=3072`, native NVFP4 Sparse-MQA, bit-exact BF12+CSR `lm_head`, and GDP `NH=3` prefill
    - Zero-fallback 256-bin distributed radix sampler with delta-hist tail, CUDA Green Context (`144` decode / `128` prefill SMs) and pointer-preserving Level 2 sleep/wake
  - [Launcher](scripts/serve.sh): Mistral native loader, 288-byte NVFP4 sparse-MQA KV cache with FP8 indexer, batch-sharded sampling
- **Window and KV pool** ([Boot audit][boot-r17] · [Gate report][gate-r17])
  - **1,048,576** tokens per request
  - **16** concurrent slots
  - **1,756,794** GPU NVFP4 KV tokens (`1.68×` window, `6.33 GiB`/card)
- **Enabled features** ([All switches](docs/CONFIGURATION.md))
  - Native 3-step MTP speculative decoding (fused graph, cache-only L40 prefill, draft top-k reuse, 65K Tekken-Latin shortlist, bit-exact BF12+CSR verification)
  - Prefix caching with `cached_tokens`, chunked prefill (`3,072` tokens), full multi-turn `reasoning_history=all` (verified N13), and Level 2 sleep/wake (`0.24 s` / `14.9 s`)
  - Pixtral vision up to **256** images per prompt

## Numbers

Measured on 2026-12-28 UTC at stock GPU power limits (`575 W` / `600 W`, GPU 0 `+120 MHz` SM clock offset) using `sonde-llm v0.1.3`'s non-greedy default (`temperature=1.0`, `top_p=0.95`). [Qualify receipt][qualify-r17] · [Gate report][gate-r17]

Benchmarks bracket coding-agent throughput between a **floor** (uncached writing and reasoning prompts with mixed prefill and decode) and a **ceiling** (64K cached code prompts).

<p align="center">
  <img src="docs/img/decode.svg?v=269f494f" alt="Decode throughput: aggregate output tok/s at 1, 4, 8 and 16 streams for floor, floor + long context, and cached code" width="49%" />
  <img src="docs/img/prefill.svg?v=c8e9b64b" alt="Prefill and decode by context depth: appended prefill tok/s (left axis) and single-stream decode tok/s (right axis) from 4K to 1M tokens" width="49%" />
</p>

<details>
<summary>Fresh prompts and cached code full tables (2026-12-28 UTC, T=1.0, top_p=0.95)</summary>

**Floor cells:** ~2,100-token uncached writing/reasoning prompts, 1,024 forced output tokens (`floor-deep@c1` adds a 131K cached prefix; `floor-long@c16` mixes one 524K stream into 16 streams). **Ceiling cells:** ~64K cached code prompts, 2,048 forced output tokens (`T=1.0, top_p=0.95`; earlier `T=0` releases accept more MTP drafts per step). [Qualify receipt][qualify-r17]

| Workload | Streams | Requests | Per-stream p50 (tok/s) | Aggregate decode (tok/s) | Burst (tok/s) | TTFT p50 / p99 (s) | Step (ms) | Tokens per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh prompts | 1 | 12 | 426.5 | 451.4 | 397.3 | 0.31 / 0.32 | 4.51 | 2.13 |
| Fresh prompts | 4 | 40 | 285.8 | 1,174.9 | 1,021.5 | 0.34 / 0.92 | 6.55 | 2.46 |
| Fresh prompts | 8 | 40 | 194.5 | 1,570.4 | 1,333.8 | 0.36 / 1.70 | 9.07 | 2.48 |
| Fresh prompts | 16 | 40 | 142.8 | 2,311.3 | 1,694.2 | 0.48 / 3.21 | 12.45 | 2.50 |
| Deep cached (`131K`) | 1 | 8 | 353.0 | 351.0 | 264.3 | 0.29 / 5.63 | 4.85 | 1.72 |
| Fresh + 1 long stream (`524K`) | 16 | 42 | 143.4 | 2,215.7 | 1,689.6 | 0.74 / 3.12 | 13.60 | 2.61 |
| Cached code (`64K`) | 1 | 1 | 416.5 | 416.5 | 394.9 | 0.27 / 0.27 | 4.75 | 1.99 |
| Cached code (`64K`) | 16 | 16 | 172.1 | 2,840.1 | 2,140.6 | 2.68 / 3.16 | 12.43 | 2.27 |

Step is the engine's median decode step; tokens per step is the mean output tokens per step. Evidence: `receipt=bench/results/20261228T093614Z-nemochonk-r17-waveb11/qualify.json`.

</details>

<details>
<summary>Prefill and decode at depth full table (2026-12-28 UTC, 4K→1M)</summary>

One prompt grown in doubling steps from 4K to 1,003K tokens, each a prefix of the next so each step prefills only the appended suffix, then decodes 256 tokens at one stream (`T=1.0, top_p=0.95`; [method](bench/README.md#what-sonde-llm-qualify-measures)). [Qualify receipt][qualify-r17]

| Prompt tokens | TTFT (s) | Appended tok/s | Decode (tok/s) | Step (ms) | Tokens per step |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,118 | 0.41 | 9,917 | 471.8 | 4.54 | 2.13 |
| 8,164 | 0.43 | 10,857 | 413.8 | 4.56 | 1.88 |
| 16,284 | 0.59 | 14,432 | 491.0 | 4.59 | 2.25 |
| 32,466 | 0.92 | 17,687 | 421.4 | 4.66 | 1.95 |
| 64,911 | 1.63 | 19,966 | 448.9 | 4.73 | 2.12 |
| 129,644 | 3.09 | 21,022 | 437.4 | 4.83 | 2.12 |
| 259,138 | 6.16 | 21,047 | 437.0 | 5.03 | 2.19 |
| 518,107 | 12.79 | 20,253 | 324.6 | 5.34 | 1.73 |
| 1,014,649 | 25.92 | 19,181 | 336.1 | 5.79 | 1.94 |

Appended prefill reaches **21,022 tok/s** at 128K (`+18.1%` over `r16-waveb10`), holds **21,047 tok/s** at 256K (`+20.6%`), **20,253 tok/s** at 512K (`+23.1%`, TTFT `16.1 s → 12.8 s`), and **19,181 tok/s** at 1,003K (`+24.5%`, TTFT `32.9 s → 25.9 s`, `5.79 ms` step).

</details>

### Quality against stock MXFP4

![KL fidelity card: r17-waveb11 against stock MXFP4 across 1,642 prompt-logprob positions](docs/img/kl.png?v=efa86ced)

Mean next-token KL divergence (nats, lower is better) and top-1 agreement across 1,642 prompt-logprob positions against stock `mistralai/NemoChonk-Nano-95B-A7B-Preview` MXFP4 on the same Mistral 5 vLLM engine ([method](bench/README.md#quality-and-numerical-invariance-checks)).

| Configuration | Mean KL | Top-1 | Code KL (Top-1) | KV pool | Receipt |
| --- | ---: | ---: | ---: | ---: | --- |
| **Served FITQ 2.0 + BreadChonk v3 + Wave B11 (r17, cold)** | **0.0187** | **95.07%** | **0.0096 (97.36%)** | **1.76M** | [KL r17][kl-r17] |
| Served r17 after Level 2 sleep/wake cycle | 0.0188 | 95.07% | 0.0093 (97.36%) | 1.76M | [KL post-wake][kl-r17-wake] |
| Prior served release (r16-waveb10, cold) | 0.0188 | 95.19% | 0.0097 (97.55%) | 1.76M | [KL r16][kl-r16] |
| Base FITQ 2.0 3.15 bpw without BreadChonk v3 (r2) | 0.0149 | 95.43% | 0.0076 (97.36%) | 1.87M | [KL base][kl-r2] |
| Rejected probe: online MXFP8 `lm_head` (r6 probe) | 0.0201 | 94.95% | 0.0103 (96.61%) | 1.76M | [KL MXFP8 head][kl-mxfp8-head] |

- **Zero-drift SM120 stack:** every Wave B11 kernel holds zero high-confidence flips (`0/923`, cold KL `0.0187`, post-wake KL `0.0188` / `code 0.0093`) and passes `r17-vs-r16` calibrated `c16` numerics `WITHIN_FLOOR` (`pos0` KL `0.000000`, `16/16`, `96.93–97.59%` top-1; [KL r17][kl-r17] · [KL post-wake][kl-r17-wake] · [r17 vs r16 numerics][num-r17-r16]).

### Serving checks and probes

- **Long context and vision** ([Gate report][gate-r17] · [Qualify receipt][qualify-r17]): **126.6 ms** p99 gap across 15 streams beside a 33.0K cold prefill (`12.6 steps/s` beside 62.0K, `0` preemptions, `85.2%` hit rate); 16-image ingest and 33-screenshot history passed
- **Numerics and Level 2 sleep/wake** ([c1/c16][num-r17-c1] · [Post-wake][num-r17-wake]): cold `c1`/`c16`, `r17` vs `r16` `c16`, and post-wake `c16` all pass `WITHIN_FLOOR` with **0.000000 nats** `pos0` KL (`16/16`); sleep `0.24 s` / wake `14.9 s` (verified across `26 GiB`/GPU `0xAB` overwrite)
- **Verification gate** ([Gate report][gate-r17]): **85 / 85** strict live checks passed (`0` fail, `0` warn, `0` skip, `0` waivers, including `N13` `reasoning_history=all`); min free VRAM `1,394 / 1,392 MiB`/GPU at 1M (`0` Xids, `41,526 MiB` host RAM free, `0` swap growth)

## Quick start

Requires x86-64 Linux, two RTX 5090s (32 GB each), 64 GB host RAM, CUDA 13 driver, Docker with BuildKit and the NVIDIA Container Toolkit, `huggingface_hub`, PyTorch, NumPy, and `safetensors`. First boot compiles kernels into `CACHE_ROOT`; warm boots start in `~41 s`.

```sh
cp scripts/host.env.example scripts/host.env   # set RAW_FITQ2_DIR, RAW_META_DIR, RAW_LORA_DIR, MODEL_DIR, CACHE_ROOT
. scripts/host.env
scripts/fetch.sh                               # downloads pinned repos and exports merged trunk + fitq2-shards/
docker pull ghcr.io/adrienbrault/nemochonk-nano-95b-a7b-2x-rtx5090@sha256:79edfc866a0fcbdad016bdcfa4035697149232249572215317b02fd369e24d4d
scripts/serve.sh                               # listens on 127.0.0.1:18022 (no API key)
docker logs -f nemochonk-nano-95b-a7b
```

For source builds (`:2026-12-28-r17-waveb11` / `:latest`) see [docker/README.md](docker/README.md); for checkpoint export, base FITQ 2.0 without BreadChonk v3, or rollbacks see [docs/CHECKPOINT.md](docs/CHECKPOINT.md) and [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

**Multi-turn reasoning history (`reasoning_history=all`) is supported and verified live by `N13`.** Clients can preserve `reasoning_content` across assistant turns via `mistral_common` `ThinkChunk` formatting.

## Changes, configs, and patches applied

Recent milestones, newest first ([Dockerfile](docker/Dockerfile) · [build stages](docker/README.md) · [switches](docs/CONFIGURATION.md) · [full history](docs/HISTORY.md)):

- **`r17-waveb11` (`sha256:79edfc86`, 2026-12-28)** ([Qualify][qualify-r17] · [Gate][gate-r17] · [KL][kl-r17] · [r17 vs r16][num-r17-r16])
  - Adds per-device FlashInfer CUTLASS `mm_mxfp8` autotuning across all 209 prefill GEMMs including `QuantizedActivation` (`-27.0 ms`/chunk), generalized `v8.b32` MXFP8 W8A16 decode for `BM=16/32/64` (zero Split-K), async prefill CE-DMA Pair A & Pair B + uncapped 2-CTA/SM `dma2_bf12_unpack` + `3×21`-bit packed `all_gather_i32` + fused decode routed-MoE AR+RMSNorm, zero-alloc K-parallel 3-stage indexer overflow fixup/merge + 1-wave 128T `slab_prune`, single-launch BF16 router+topk (`M<=8` and `M=33..64`), and rebalanced Green-144/128 SMs (`337` entries, `0` spills)
  - Lifts prefill `64K` **20.0k** (`+14.8%`), `128K` **21.0k** (`+18.1%`, TTFT `3.09 s`), `256K` **21.0k** (`+20.6%`), `512K` **20.3k** (`+23.1%`, TTFT `12.8 s`), and **1M `19.2k`** (`+24.5%`, TTFT `32.9 s → 25.9 s`), while cutting decode step times across every concurrency (`floor@c16` **2,311** `+6.3%` at `12.45 ms` `-7.0%`, `floor-long@c16` **2,216** `+11.3%`, `ceiling@c16` **2,840** `+2.9%` at `12.43 ms`) with **85/85** strict gate checks (`0` waivers, `N13` `reasoning_history=all` PASS)
- **`r16-waveb10` (`sha256:da9a21eb`, 2026-12-28)** ([Qualify][qualify-r16] · [KL][kl-r16]): 1-pass streaming fused 4H FP8 indexer + top-2048 prefill (`-209.5 MiB`/GPU), fused PCIe/CE-DMA BF12 AR + native BF16 `S=3` wide-residual + RMSNorm + MXFP8 across all 72/72 sites, 4-CTA/SM FITQ 2.0 v3-TC + unified `chunk=3072`, 100% native NVFP4 Sparse-MQA (`WS_ROWS=1`), `v8.b32` MXFP8 small-M, and GDP `NH=3` `compact_q` prefill
- **`r15-waveb9` (`sha256:4f6c42e8`, 2026-12-27)** ([Qualify][qualify-r15] · [KL][kl-r15]): bit-exact SM120 BF12+CSR `lm_head` (`-191.2 MiB`/GPU, `1.35–1.41×`), zero-SM Copy-Engine PCIe DMA BF12-wire all-reduce (`32.4 GB/s`), native NVFP4 Sparse-MQA CUDA, 3-CTA/SM FITQ 2.0 prefill TC, MXFP8 `M<=4` GEMV, and delta-hist tail sampler
- **Earlier waves (`r2-fitq2` – `r14-waveb8`, 2026-12-26 – 2026-12-27):** FITQ 2.0 3.15 bpw + BreadChonk v3 baseline through Wave B8 distributed radix sampler and TP=2 sharded indexer ([r14][qualify-r14] · [r2][qualify-r2]); full wave-by-wave logs in [docs/HISTORY.md](docs/HISTORY.md) and [bench/results](bench/results)

## Progression across served configurations

![r2-fitq2 through r17-waveb11 on two RTX 5090s: per-stream decode, aggregate decode, TTFT, prefill, KV pool and KL progression](docs/img/release-history.svg?v=ac02e0f9)

`r2-fitq2` ran up to `c8`, `r10`–`r12` qualified at `T=0`, and `r13-waveb7` onward use non-greedy `T=1.0, top_p=0.95` with a `4K→1M` prefill ramp. [Wide PNG](docs/img/release-history-wide.png?v=705773fe) · [Wide SVG](docs/img/release-history-wide.svg?v=9bacc736) · [Chart inputs](bench/history-chart.json) · [Serving history](docs/HISTORY.md) · [How to regenerate](bench/README.md#regenerating-charts)

<!-- sonde-llm:progression:start variant=base -->

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **r17-waveb11**<br>`26-12-28` | 451.4 (426.5) | 1,174.9 (285.8) | 1,570.4 (194.5) | 2,311.3 (142.8) | 0.31<br>0.48 | 18.1k | 1.76M | `903ceca9` | Wave B11: FlashInfer CUTLASS mm_mxfp8 autotuner across all 209 prefill GEMMs incl. QuantizedActivation (-27.0 ms/ch), generalized SM120 v8.b32 MXFP8 W8A16 decode for BM=16/32/64 (zero Split-K), async prefill CE-DMA Pair A & Pair B + uncapped 2-CTA/SM dma2_bf12_unpack + 3x21b packed all_gather_i32 + fused decode routed-MoE AR+RMSNorm, zero-alloc K-parallel 3-stage indexer overflow fixup/merge + 1-wave 128T slab_prune, 1-launch BF16 router+topk (M<=8 & M=33..64), re-balanced 144/128 GreenCtx, reasoning_history=all verified (N13) |
| **r16-waveb10**<br>`26-12-28` | 446.1 (425.2) | 1,153.0 (293.5) | 1,620.3 (204.1) | 2,175.1 (138.5) | 0.30<br>0.58 | 15.6k | 1.76M | `0ec43fbe` | Wave B10: 1-pass streaming fused 4H FP8 indexer+top-2048 prefill (0 out_logits alloc, -209.5 MiB/GPU), SM120 PCIe-IPC & CE-DMA BF12 fused AllReduce + BF16 S=3 wide-residual+RMSNorm+MXFP8 (72/72 sites), 4-CTA/SM FITQ2 v3-TC M>=4 + v2 M=1 + unified chunk=3072, 100% native NVFP4 Sparse-MQA prefill (WS_ROWS=1), v8.b32 MXFP8 small-M & 1-launch BF16 router+topk, GDP NH=3 compact_q prefill |
| **r15-waveb9**<br>`26-12-27` | 433.3 (414.3) | 1,098.0 (282.1) | 1,549.0 (196.6) | 2,057.1 (129.4) | 0.31<br>1.17 | 14.3k | 1.76M | `e04d3627` | Wave B9+: bit-exact SM120 BF12+CSR lm_head (-191 MiB/GPU), zero-SM CE-DMA BF12-wire AllReduce (32.4 GB/s), native SM120 NVFP4 Sparse-MQA CUDA (0 DtoH syncs), 3-CTA/SM FITQ2 prefill TC + chunk=3072 + Green-96/128, MXFP8 M<=4 reg-direct GEMV, delta-hist tail sampler |
| **r14-waveb8**<br>`26-12-27` | 423.1 (421.3) | 962.5 (240.7) | 1,422.5 (182.8) | 1,919.5 (115.3) | 0.33<br>0.78 | 12.7k | 1.76M | `17379a32` | Wave B8: zero-fallback distributed radix top-p sampler, transpose-free SM120 MXFP8 W8A16 TC, TP=2 sharded sparse indexer via PCIe IPC all_gather_i32, MTP draft steps 1-2 top-k reuse, fused SM120 GDP prefill + odd-row chunk_o, Green-112/128 |
| **r13-waveb7**<br>`26-12-27` | 423.3 (421.2) | 998.4 (255.1) | 1,389.6 (171.3) | 1,859.6 (112.9) | 0.34<br>0.86 | 11.2k | 1.76M | `b119e347` | Wave B7.1 (non-greedy T=1.0, top_p=0.95): persistent work-balanced SM120 4H FP8 MQA indexer, hybrid Split-K/streaming per-row top-k (raw cudaMalloc ws + self-reset arrived[]), MXFP8 N>=256 guard, ptxas cutlass FITQ2 prefill TC, coalesced 256-word grammar, eager prefill Green-144, GDN MAX_GEMV_BATCH=4, MTP HBM embed reuse, NVFP4 min_subchunk=512 |

<details>
<summary>Earlier releases (2; workload changed: floor_deep, generator, prefill.depths, request.temperature, request.top_p)</summary>

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **r12-waveb6**<br>`26-12-27` | 483.0 (496.3) | 1,203.9 (318.7) | 1,659.0 (210.6) | 2,141.0 (136.7) | 0.34<br>0.63 | 9.33k | 1.76M | `235619ac` | Wave B6.4: MXFP8 W8A16 kSafeScale + M=1 GEMV + BM=32/64 XOR-swizzled + 8 MiB Split-K, 4-subslot pipelined BF16 TP2 PCIe AR (b=64 @ M>=48), MTP L40 cache-only prefill, SM120 PTX e2m1x2 NVFP4 KV dequant, single-pass bit-packed Sparse-MQA prefill gather >32K |
| **r11-waveb5**<br>`26-12-27` | 466.8 (479.0) | 1,152.4 (284.0) | 1,571.6 (210.4) | 2,187.8 (137.7) | 0.34<br>0.66 | 8.79k | 1.76M | `8a274d4a` | Wave B5.2+ (hardened): SM120 FITQ2 v3, MXFP8 small-M TC, BF16 fused router+topk, TP2 PCIe IPC bulk & fused C++ dist stochastic MTP sampler, local-shard grammar bitmask, per_row top-k, Green Context 144, hardened L2 sleep/wake |

</details>

Release is the release label, else the image tag, above the date measured (UTC). Floor columns hold the floor cell's decode aggregate with its per-stream decode p50 in parentheses (tok/s); TTFT is the p50 at each concurrency its header lists, in seconds. Prefill is the mean appended prefill rate over the ramp steps on a cached prefix (tok/s), or the mean cold prefill rate, marked cold, without them. KV pool is the served pool in tokens. Receipt is the first eight hex digits of the receipt file's hash.
A workload-changed row, or the summary of the earlier releases when it names one, separates receipts that measured different workloads (the named components differ): numbers above it do not compare with numbers below.

<!-- sonde-llm:progression:end -->

## Hardware

| Part | Details |
| --- | --- |
| GPUs | <ul><li>Two NVIDIA RTX 5090 (`32,607 MiB` GDDR7 each), PCIe Gen5 x8/x8, <strong>PCIe P2P enabled</strong>, no NVLink</li><li>Stock power limits (`575 W` and `600 W`, GPU 0 `+120 MHz` SM clock offset); power draw not logged</li></ul> |
| Host and memory | <ul><li>AMD Ryzen 7 9800X3D, 64 GB DDR5 (`61,824 MiB` visible)</li><li>`~2.0 GiB` pinned host memory for BF16 `embed_tokens` (CUDA UVA), leaving `41,526 MiB` (`40.6 GiB`) available after the 1M qualify ramp</li></ul> |

## Method, caveats and repository map

- **Method:** `## Numbers` comes from the 2026-12-28 `09:36 UTC` `r17-waveb11` qualify boot (`85/85` strict gate PASS, `0` waivers, `T=1.0, top_p=0.95`; [receipt][qualify-r17]) and same-boot 1,642-position KL pass against stock MXFP4 ([KL][kl-r17] · [Benchmark docs](bench/README.md))
- **GDN non-determinism:** Mistral 5 Gated DeltaNet kernels are not batch-invariant across concurrent shapes; cold `c1`/`c16`, `r17` vs `r16` `c16`, and post-wake `c16` numerics all stay inside the 3-run `c16` repeat floor (`pos0` KL `0.000000`, `16/16`; [c1/c16][num-r17-c1] · [post-wake][num-r17-wake] · [r17 vs r16][num-r17-r16])
- **Reasoning history and sleep security:** multi-turn `reasoning_history=all` is verified live by `N13`; `scripts/serve.sh` binds `127.0.0.1:18022` with `VLLM_SERVER_DEV_MODE=1` for `/sleep` and `/wake_up` — keep it loopback-only
- **Repository map**
  - **Build and config:** [Docker & SM120 kernels](docker/README.md) · [Launcher & profile](scripts) · [Checkpoint exporter](tools/export_ml5_fitq2.py) · [Switches & rollback](docs/CONFIGURATION.md) · [Checkpoint guide](docs/CHECKPOINT.md)
  - **Benchmarks and history:** [Serving history](docs/HISTORY.md) · [Benchmark docs & receipts](bench/README.md) · [Third-party licences](THIRD_PARTY.md)

Original work in this repository uses the [MIT licence](LICENSE). Third-party components and model weights keep their respective licences in [THIRD_PARTY.md](THIRD_PARTY.md).

[boot-r17]: bench/results/20261228T093614Z-nemochonk-r17-waveb11/boot-audit.json
[qualify-r17]: bench/results/20261228T093614Z-nemochonk-r17-waveb11/qualify.json
[gate-r17]: bench/results/20261228T093614Z-nemochonk-r17-waveb11/gate.json
[kl-r17]: bench/results/20261228T093614Z-nemochonk-r17-waveb11/kl.json
[kl-r17-wake]: bench/results/20261228T093614Z-nemochonk-r17-waveb11/kl-postwake.json
[num-r17-c1]: bench/results/20261228T093614Z-nemochonk-r17-waveb11/numerics-c1-vs-calibrated-c16.json
[num-r17-wake]: bench/results/20261228T093614Z-nemochonk-r17-waveb11/numerics-postwake-vs-cold.json
[num-r17-r16]: bench/results/20261228T093614Z-nemochonk-r17-waveb11/numerics-r17-vs-r16-c16.json
[qualify-r16]: bench/results/20261228T010311Z-nemochonk-r16-waveb10/qualify.json
[kl-r16]: bench/results/20261228T010311Z-nemochonk-r16-waveb10/kl.json
[qualify-r15]: bench/results/20261227T213952Z-nemochonk-r15-waveb9/qualify.json
[kl-r15]: bench/results/20261227T213952Z-nemochonk-r15-waveb9/kl.json
[qualify-r14]: bench/results/20261227T180735Z-nemochonk-r14-waveb8/qualify.json
[kl-r14]: bench/results/20261227T180735Z-nemochonk-r14-waveb8/kl.json
[qualify-r13]: bench/results/20261227T160105Z-nemochonk-r13-waveb7/qualify.json
[qualify-r2]: bench/results/20261226T223643Z-nemochonk-r2-fitq2/qualify.json
[kl-r2]: bench/results/20261226T223643Z-nemochonk-r2-fitq2/kl.json
[kl-mxfp8-head]: bench/results/20261227-nemochonk-kl-probes/kl-mxfp8-lmhead-vs-mxfp4.json
