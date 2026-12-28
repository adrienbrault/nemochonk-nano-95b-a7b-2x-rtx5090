# Mistral 5 NemoChonk-Nano-95B-A7B on two RTX 5090s

<!-- sonde-llm:card:start variant=base -->

![Recipe card: Mistral 5 NemoChonk Nano (r16-waveb10), measured 2026-12-28](docs/img/recipe-card-8f61012f.png)

<!-- sonde-llm:card:end -->

Serving configuration, multi-stage vLLM Dockerfile, SM120 CUDA extensions, launch scripts and benchmarks for Mistral 5 NemoChonk-Nano-95B-A7B on two NVIDIA RTX 5090 cards.

**Goal.** Run up to 16 concurrent coding agents at 1M context on two RTX 5090s and 64 GB host RAM, balancing model fidelity, throughput and vision support.

- **Model** ([Sources and licences](THIRD_PARTY.md))
  - [abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw) merged with [chleba/breadchonk-nano-95b-lora](https://huggingface.co/chleba/breadchonk-nano-95b-lora) (`41.0 GiB` VRAM + `2.0 GiB` host RAM)
    - Mixed FITQ 2.0 routed experts (`fq2p5`–`fq4`, 3.15 bpw average, dead-neuron masks folded in) and MTP `s125` `fq3` head
    - BreadChonk v3 JEPA rsLoRA merged in FP32 onto all 88 DSA and shared-expert targets via [checkpoint exporter](tools/export_ml5_fitq2.py)
    - Online MXFP8 trunk, Gated DeltaNet and Pixtral vision; lossless BF12+CSR `lm_head` (`-191.2 MiB`/GPU); BF16 `embed_tokens` in host RAM (CUDA UVA)
- **Engine** ([Docker build](docker/README.md) · [Configuration](docs/CONFIGURATION.md))
  - [vLLM nightly](https://hub.docker.com/r/vllm/vllm-openai) with [Mistral 5 NemoChonk preview](https://github.com/mistral/Mistral5-NemoChonk-Preview) (`TP=2`), extended by [docker/Dockerfile](docker/Dockerfile)
    - Nine zero-spill `sm_120a` CUDA extensions (`301` entries): 1-pass streaming fused 4H FP8 indexer + top-2048, fused PCIe/CE-DMA BF12 AR + BF16 `S=3` wide-residual + RMSNorm + MXFP8, 4-CTA/SM FITQ 2.0 v3-TC + unified `chunk=3072` prefill TC, 100% native NVFP4 Sparse-MQA, lossless BF12+CSR `lm_head`, `v8.b32` MXFP8 small-M & 1-launch router, and GDP `NH=3` `compact_q` prefill
    - Zero-fallback 256-bin distributed radix sampler with delta-hist tail, CUDA Green Context (`128` decode / `96` prefill SMs) and pointer-preserving Level 2 sleep/wake
  - [Launcher](scripts/serve.sh): Mistral native loader, 288-byte NVFP4 sparse-MQA KV cache with FP8 indexer, batch-sharded sampling
- **Window and KV pool** ([Boot audit][boot-r16] · [Gate report][gate-r16])
  - **1,048,576** tokens per request
  - **16** concurrent slots
  - **1,756,794** GPU NVFP4 KV tokens (`1.68×` window, `6.33 GiB`/card)
- **Enabled features** ([All switches](docs/CONFIGURATION.md))
  - Native 3-step MTP speculative decoding (fused graph, cache-only L40 prefill, draft top-k reuse, 65K Tekken-Latin shortlist, lossless BF12+CSR verification)
  - Prefix caching with `cached_tokens`, chunked prefill (`3,072` tokens) and Level 2 sleep/wake (`0.23 s` / `10.7 s`)
  - Pixtral vision up to **256** images per prompt

## Numbers

Measured on 2026-12-28 UTC at stock GPU power limits (`575 W` / `600 W`, GPU 0 `+120 MHz` SM clock offset) using `sonde-llm v0.1.2`'s non-greedy default (`temperature=1.0`, `top_p=0.95`). [Qualify receipt][qualify-r16] · [Gate report][gate-r16]

Benchmarks bracket coding-agent throughput between a **floor** (uncached writing and reasoning prompts with mixed prefill and decode) and a **ceiling** (64K cached code prompts).

<p align="center">
  <img src="docs/img/decode.svg?v=d859e839" alt="Decode throughput: aggregate output tok/s at 1, 4, 8 and 16 streams for floor, floor + long context, and cached code" width="49%" />
  <img src="docs/img/prefill.svg?v=b785bdd8" alt="Prefill and decode by context depth: appended prefill tok/s (left axis) and single-stream decode tok/s (right axis) from 4K to 1M tokens" width="49%" />
</p>

<details>
<summary>Fresh prompts and cached code full tables (2026-12-28 UTC, T=1.0, top_p=0.95)</summary>

**Floor cells:** ~2,100-token uncached writing/reasoning prompts, 1,024 forced output tokens (`floor-deep@c1` adds a 131K cached prefix; `floor-long@c16` mixes one 524K stream into 16 streams). **Ceiling cells:** ~64K cached code prompts, 2,048 forced output tokens (`T=1.0, top_p=0.95`; earlier `T=0` releases accept more MTP drafts per step). [Qualify receipt][qualify-r16]

| Workload | Streams | Requests | Per-stream p50 (tok/s) | Aggregate decode (tok/s) | Burst (tok/s) | TTFT p50 / p99 (s) | Step (ms) | Tokens per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh prompts | 1 | 12 | 425.2 | 446.1 | 393.6 | 0.30 / 0.32 | 4.51 | 2.03 |
| Fresh prompts | 4 | 40 | 293.5 | 1,153.0 | 996.4 | 0.35 / 0.94 | 6.85 | 2.47 |
| Fresh prompts | 8 | 40 | 204.1 | 1,620.3 | 1,371.0 | 0.37 / 1.74 | 9.40 | 2.64 |
| Fresh prompts | 16 | 40 | 138.5 | 2,175.1 | 1,661.1 | 0.58 / 3.20 | 13.38 | 2.54 |
| Deep cached (`131K`) | 1 | 8 | 351.7 | 348.7 | 317.2 | 0.29 / 0.30 | 4.88 | 1.71 |
| Fresh + 1 long stream (`524K`) | 16 | 42 | 125.7 | 1,991.0 | 1,571.2 | 0.57 / 3.14 | 14.14 | 2.51 |
| Cached code (`64K`) | 1 | 1 | 426.0 | 426.0 | 403.7 | 0.26 / 0.26 | 4.75 | 2.05 |
| Cached code (`64K`) | 16 | 16 | 172.9 | 2,759.8 | 2,077.7 | 2.81 / 3.11 | 13.11 | 2.28 |

Step is the engine's median decode step; tokens per step is the mean output tokens per step. Evidence: `receipt=bench/results/20261228T010311Z-nemochonk-r16-waveb10/qualify.json`.

</details>

<details>
<summary>Prefill and decode at depth full table (2026-12-28 UTC, 4K→1M)</summary>

One prompt grown in doubling steps from 4K to 1,003K tokens, each a prefix of the next so each step prefills only the appended suffix, then decodes 256 tokens at one stream (`T=1.0, top_p=0.95`; [method](bench/README.md#what-sonde-llm-qualify-measures)). [Qualify receipt][qualify-r16]

| Prompt tokens | TTFT (s) | Appended tok/s | Decode (tok/s) | Step (ms) | Tokens per step |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,200 | 0.43 | 9,762 | 456.6 | 4.57 | 2.08 |
| 8,345 | 0.46 | 10,480 | 456.0 | 4.57 | 2.08 |
| 16,606 | 0.66 | 13,474 | 393.6 | 4.63 | 1.82 |
| 33,094 | 1.03 | 16,375 | 418.9 | 4.69 | 1.97 |
| 66,149 | 1.90 | 17,390 | 416.3 | 4.75 | 1.97 |
| 132,137 | 3.75 | 17,803 | 356.9 | 4.88 | 1.74 |
| 264,211 | 7.60 | 17,449 | 415.8 | 5.06 | 2.10 |
| 528,130 | 16.06 | 16,452 | 374.8 | 5.38 | 2.00 |
| 1,034,240 | 32.87 | 15,403 | 324.1 | 5.81 | 1.88 |

Appended prefill reaches **17,803 tok/s** at 128K (`+4.7%` over `r15-waveb9`), holds **17,449 tok/s** at 256K (`+5.8%`), **16,452 tok/s** at 512K (`+11.7%`, TTFT `17.9 s → 16.1 s`), and **15,403 tok/s** at 1,003K (`+29.9%`, TTFT `42.5 s → 32.9 s`, `5.81 ms` step).

</details>

### Quality against stock MXFP4

![KL fidelity card: r16-waveb10 against stock MXFP4 across 1,642 prompt-logprob positions](docs/img/kl.png?v=4fb02cc7)

Mean next-token KL divergence (nats, lower is better) and top-1 agreement across 1,642 prompt-logprob positions against stock `mistralai/NemoChonk-Nano-95B-A7B-Preview` MXFP4 on the same Mistral 5 vLLM engine ([method](bench/README.md#quality-and-numerical-invariance-checks)).

| Configuration | Mean KL | Top-1 | Code KL (Top-1) | KV pool | Receipt |
| --- | ---: | ---: | ---: | ---: | --- |
| **Served FITQ 2.0 + BreadChonk v3 + Wave B10 (r16, cold)** | **0.0188** | **95.19%** | **0.0097 (97.55%)** | **1.76M** | [KL r16][kl-r16] |
| Served r16 after Level 2 sleep/wake cycle | 0.0183 | 95.01% | 0.0089 (97.55%) | 1.76M | [KL post-wake][kl-r16-wake] |
| Prior served release (r15-waveb9, cold) | 0.0181 | 95.13% | 0.0093 (96.99%) | 1.76M | [KL r15][kl-r15] |
| Base FITQ 2.0 3.15 bpw without BreadChonk v3 (r2) | 0.0149 | 95.43% | 0.0076 (97.36%) | 1.87M | [KL base][kl-r2] |
| Rejected probe: online MXFP8 `lm_head` (r6 probe) | 0.0201 | 94.95% | 0.0103 (96.61%) | 1.76M | [KL MXFP8 head][kl-mxfp8-head] |

- **Lossless SM120 stack:** every Wave B10 kernel holds zero high-confidence flips (`0/923`, cold KL `0.0188`, post-wake KL `0.0183` / `code 0.0089`) and passes `r16-vs-r15` calibrated `c16` numerics `WITHIN_FLOOR` (`pos0` KL `0.000000`, `16/16`, `98.09%` top-1; [KL r16][kl-r16] · [KL post-wake][kl-r16-wake] · [r16 vs r15 numerics][num-r16-r15]).

### Serving checks and probes

- **Long context and vision** ([Gate report][gate-r16] · [Qualify receipt][qualify-r16]): **147 ms** p99 gap across 15 streams beside a 33.1K cold prefill (`9.9 steps/s` beside 61.8K, `0` preemptions, `85.7%` hit rate); `16 × 1280×800` screenshots in **3.75 s** cold / **0.53 s** warm (`21,824` cached) and 33-screenshot history passed
- **Numerics and Level 2 sleep/wake** ([c1/c16][num-r16-c1] · [Post-wake][num-r16-wake]): cold `c1`/`c16`, `r16` vs `r15` `c16`, and post-wake `c16` all pass `WITHIN_FLOOR` with **0.000000 nats** `pos0` KL (`16/16`); sleep `0.23 s` / wake `10.7 s` (verified across `26 GiB`/GPU `0xAB` overwrite)
- **Verification gate** ([Gate report][gate-r16]): **84 / 84** strict live checks passed (`0` fail, `0` warn, `0` waivers, `1` skip); min free VRAM `1,460 / 1,460 MiB`/GPU at 1M (`0` Xids, `44,367 MiB` host RAM free, `0` swap growth)

## Quick start

Requires x86-64 Linux, two RTX 5090s (32 GB each), 64 GB host RAM, CUDA 13 driver, Docker with BuildKit and the NVIDIA Container Toolkit, `huggingface_hub`, PyTorch, NumPy, and `safetensors`. First boot compiles kernels into `CACHE_ROOT`; warm boots start in `~43 s`.

```sh
cp scripts/host.env.example scripts/host.env   # set RAW_FITQ2_DIR, RAW_META_DIR, RAW_LORA_DIR, MODEL_DIR, CACHE_ROOT
. scripts/host.env
scripts/fetch.sh                               # downloads pinned repos and exports merged trunk + fitq2-shards/
docker pull ghcr.io/adrienbrault/nemochonk-nano-95b-a7b-2x-rtx5090@sha256:da9a21ebf965518fda62bead1456216bebb5e6be1f67d05d775c32bd9ce6a45c
scripts/serve.sh                               # listens on 127.0.0.1:18022 (no API key)
docker logs -f nemochonk-nano-95b-a7b
```

For source builds (`:2026-12-28-r16-waveb10` / `:latest`) see [docker/README.md](docker/README.md); for checkpoint export, base FITQ 2.0 without BreadChonk v3, or rollbacks see [docs/CHECKPOINT.md](docs/CHECKPOINT.md) and [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

**Agent clients must drop prior-turn `reasoning_content` across turns (`reasoning_history=none`).** Upstream Mistral 5 NemoChonk-Nano Preview loops on verbatim reasoning history past 200K context (Mistral HF issue #68).

## Changes, configs, and patches applied

Recent milestones, newest first ([Dockerfile](docker/Dockerfile) · [build stages](docker/README.md) · [switches](docs/CONFIGURATION.md) · [full history](docs/HISTORY.md)):

- **`r16-waveb10` (`sha256:da9a21eb`, 2026-12-28)** ([Qualify][qualify-r16] · [Gate][gate-r16] · [KL][kl-r16] · [r16 vs r15][num-r16-r15])
  - Adds 1-pass streaming fused 4H FP8 indexer + exact top-2048 prefill (Sinks+Recency+RTL geometric slabs + 4-row/CTA fixup, zero `out_logits` allocation, `-209.5 MiB`/GPU), SM120 PCIe-IPC & CE-DMA BF12 fused AllReduce + native BF16 `S=3` wide-residual + RMSNorm + MXFP8 across all 72/72 sites, 4-CTA/SM FITQ 2.0 v3-TC (`M>=4`) + v2 `M=1` + unified `chunk=3072`, 100% native NVFP4 Sparse-MQA (`WS_ROWS=1`), `v8.b32` MXFP8 small-M & 1-launch router, and GDP `NH=3` `compact_q` prefill (301 entries, 0 spills)
  - Sweeps all 17 qualify cells over `r15-waveb9`: `floor@c1` **446** (`4.51 ms`), `c4` **1,153** (`+5.0%`), `c8` **1,620** (`+4.6%`), `c16` **2,175** (`+5.7%`, TTFT `0.58 s` `-50%`), `ceiling@c16` **2,760** (`+5.0%`), prefill `512K` **16.5k** (`+11.7%`) and **1M `15.4k`** (`+29.9%`, TTFT `42.5 s → 32.9 s`), **84/84** strict gate (0 waivers), `1,460 MiB`/GPU free
- **`r15-waveb9` (`sha256:4f6c42e8`, 2026-12-27)** ([Qualify][qualify-r15] · [KL][kl-r15]): lossless SM120 BF12+CSR `lm_head` (`-191.2 MiB`/GPU, `1.35–1.41×`), zero-SM Copy-Engine PCIe DMA BF12-wire all-reduce (`32.4 GB/s`), native NVFP4 Sparse-MQA CUDA, 3-CTA/SM FITQ 2.0 prefill TC, MXFP8 `M<=4` GEMV, delta-hist tail sampler and `chunk=3072` / Green-96/128
- **`r14-waveb8` (`sha256:cfd6de2e`, 2026-12-27)** ([Qualify][qualify-r14] · [KL][kl-r14]): zero-fallback 256-bin distributed radix `top_p` sampler, transpose-free SM120 MXFP8 W8A16 TC, TP=2 sharded sparse indexer via PCIe IPC `all_gather_i32`, MTP draft top-k reuse, fused SM120 GDP prefill + odd-row `chunk_fwd_o` and Green-112/128
- **Earlier waves (`r2-fitq2` – `r13-waveb7`, 2026-12-26 – 2026-12-27):** FITQ 2.0 3.15 bpw + BreadChonk v3 baseline through Wave B7.1 persistent 4H indexer and hybrid per-row top-k ([r13][qualify-r13] · [r2][qualify-r2]); full wave-by-wave logs in [docs/HISTORY.md](docs/HISTORY.md) and [bench/results](bench/results)

## Progression across served configurations

![r2-fitq2 through r16-waveb10 on two RTX 5090s: per-stream decode, aggregate decode, TTFT, prefill, KV pool and KL progression](docs/img/release-history.svg?v=dbc37b36)

`r2-fitq2` ran up to `c8`, `r10`–`r12` qualified at `T=0`, and `r13-waveb7` onward use non-greedy `T=1.0, top_p=0.95` with a `4K→1M` prefill ramp. [Wide PNG](docs/img/release-history-wide.png?v=bb90da85) · [Wide SVG](docs/img/release-history-wide.svg?v=eb20a3ee) · [Chart inputs](bench/history-chart.json) · [Serving history](docs/HISTORY.md) · [How to regenerate](bench/README.md#regenerating-charts)

<!-- sonde-llm:progression:start variant=base -->

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **r16-waveb10**<br>`26-12-28` | 446.1 (425.2) | 1,153.0 (293.5) | 1,620.3 (204.1) | 2,175.1 (138.5) | 0.30<br>0.58 | 15.6k | 1.76M | `0ec43fbe` | Wave B10: 1-pass streaming fused 4H FP8 indexer+top-2048 prefill (0 out_logits alloc, -209.5 MiB/GPU), SM120 PCIe-IPC & CE-DMA BF12 fused AllReduce + BF16 S=3 wide-residual+RMSNorm+MXFP8 (72/72 sites), 4-CTA/SM FITQ2 v3-TC M>=4 + v2 M=1 + unified chunk=3072, 100% native NVFP4 Sparse-MQA prefill (WS_ROWS=1), v8.b32 MXFP8 small-M & 1-launch BF16 router+topk, GDP NH=3 compact_q prefill |
| **r15-waveb9**<br>`26-12-27` | 433.3 (414.3) | 1,098.0 (282.1) | 1,549.0 (196.6) | 2,057.1 (129.4) | 0.31<br>1.17 | 14.3k | 1.76M | `e04d3627` | Wave B9+: lossless SM120 BF12+CSR lm_head (-191 MiB/GPU), zero-SM CE-DMA BF12-wire AllReduce (32.4 GB/s), native SM120 NVFP4 Sparse-MQA CUDA (0 DtoH syncs), 3-CTA/SM FITQ2 prefill TC + chunk=3072 + Green-96/128, MXFP8 M<=4 reg-direct GEMV, delta-hist tail sampler |
| **r14-waveb8**<br>`26-12-27` | 423.1 (421.3) | 962.5 (240.7) | 1,422.5 (182.8) | 1,919.5 (115.3) | 0.33<br>0.78 | 12.7k | 1.76M | `17379a32` | Wave B8: zero-fallback distributed radix top-p sampler, transpose-free SM120 MXFP8 W8A16 TC, TP=2 sharded sparse indexer via PCIe IPC all_gather_i32, MTP draft steps 1-2 top-k reuse, fused SM120 GDP prefill + odd-row chunk_o, Green-112/128 |
| **r13-waveb7**<br>`26-12-27` | 423.3 (421.2) | 998.4 (255.1) | 1,389.6 (171.3) | 1,859.6 (112.9) | 0.34<br>0.86 | 11.2k | 1.76M | `b119e347` | Wave B7.1 (non-greedy T=1.0, top_p=0.95): persistent work-balanced SM120 4H FP8 MQA indexer, hybrid Split-K/streaming per-row top-k (raw cudaMalloc ws + self-reset arrived[]), MXFP8 N>=256 guard, ptxas cutlass FITQ2 prefill TC, coalesced 256-word grammar, eager prefill Green-144, GDN MAX_GEMV_BATCH=4, MTP HBM embed reuse, NVFP4 min_subchunk=512 |
| *Workload changed between the rows above and below (floor\_deep, generator, prefill.depths, request.temperature, request.top\_p): not comparable* |  |  |  |  |  |  |  |  |  |
| **r12-waveb6**<br>`26-12-27` | 483.0 (496.3) | 1,203.9 (318.7) | 1,659.0 (210.6) | 2,141.0 (136.7) | 0.34<br>0.63 | 9.33k | 1.76M | `235619ac` | Wave B6.4: MXFP8 W8A16 kSafeScale + M=1 GEMV + BM=32/64 XOR-swizzled + 8 MiB Split-K, 4-subslot pipelined BF16 TP2 PCIe AR (b=64 @ M>=48), MTP L40 cache-only prefill, SM120 PTX e2m1x2 NVFP4 KV dequant, single-pass bit-packed Sparse-MQA prefill gather >32K |

<details>
<summary>Earlier releases (1)</summary>

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **r11-waveb5**<br>`26-12-27` | 466.8 (479.0) | 1,152.4 (284.0) | 1,571.6 (210.4) | 2,187.8 (137.7) | 0.34<br>0.66 | 8.79k | 1.76M | `8a274d4a` | Wave B5.2+ (hardened): SM120 FITQ2 v3, MXFP8 small-M TC, BF16 fused router+topk, TP2 PCIe IPC bulk & fused C++ dist stochastic MTP sampler, local-shard grammar bitmask, per_row top-k, Green Context 144, hardened L2 sleep/wake |

</details>

Release is the release label, else the image tag, above the date measured (UTC). Floor columns hold the floor cell's decode aggregate with its per-stream decode p50 in parentheses (tok/s); TTFT is the p50 at each concurrency its header lists, in seconds. Prefill is the mean appended prefill rate over the ramp steps on a cached prefix (tok/s), or the mean cold prefill rate, marked cold, without them. KV pool is the served pool in tokens. Receipt is the first eight hex digits of the receipt file's hash.
A workload-changed row, or the summary of the earlier releases when it names one, separates receipts that measured different workloads (the named components differ): numbers above it do not compare with numbers below.

<!-- sonde-llm:progression:end -->

## Hardware

| Part | Details |
| --- | --- |
| GPUs | <ul><li>Two NVIDIA RTX 5090 (`32,607 MiB` GDDR7 each), PCIe Gen5 x8/x8, <strong>PCIe P2P enabled</strong>, no NVLink</li><li>Stock power limits (`575 W` and `600 W`, GPU 0 `+120 MHz` SM clock offset); power draw not logged</li></ul> |
| Host and memory | <ul><li>AMD Ryzen 7 9800X3D, 64 GB DDR5 (`61,824 MiB` visible)</li><li>`~2.0 GiB` pinned host memory for BF16 `embed_tokens` (CUDA UVA), leaving `44,367 MiB` (`43.3 GiB`) available after the 1M qualify ramp</li></ul> |

## Method, caveats and repository map

- **Method:** `## Numbers` comes from the 2026-12-28 `01:03 UTC` `r16-waveb10` qualify boot (`84/84` strict gate PASS, `0` waivers, `T=1.0, top_p=0.95`; [receipt][qualify-r16]) and same-boot 1,642-position KL pass against stock MXFP4 ([KL][kl-r16] · [Benchmark docs](bench/README.md))
- **GDN non-determinism:** Mistral 5 Gated DeltaNet kernels are not batch-invariant across concurrent shapes; cold `c1`/`c16`, `r16` vs `r15` `c16`, and post-wake `c16` numerics all stay inside the 3-run `c16` repeat floor (`pos0` KL `0.000000`, `16/16`; [c1/c16][num-r16-c1] · [post-wake][num-r16-wake] · [r16 vs r15][num-r16-r15])
- **Reasoning history and sleep security:** clients must omit prior-turn `reasoning_content` (Mistral HF issue #68); `scripts/serve.sh` binds `127.0.0.1:18022` with `VLLM_SERVER_DEV_MODE=1` for `/sleep` and `/wake_up` — keep it loopback-only
- **Repository map**
  - **Build and config:** [Docker & SM120 kernels](docker/README.md) · [Launcher & profile](scripts) · [Checkpoint exporter](tools/export_ml5_fitq2.py) · [Switches & rollback](docs/CONFIGURATION.md) · [Checkpoint guide](docs/CHECKPOINT.md)
  - **Benchmarks and history:** [Serving history](docs/HISTORY.md) · [Benchmark docs & receipts](bench/README.md) · [Third-party licences](THIRD_PARTY.md)

Original work in this repository uses the [MIT licence](LICENSE). Third-party components and model weights keep their respective licences in [THIRD_PARTY.md](THIRD_PARTY.md).

[boot-r16]: bench/results/20261228T010311Z-nemochonk-r16-waveb10/boot-audit.json
[qualify-r16]: bench/results/20261228T010311Z-nemochonk-r16-waveb10/qualify.json
[gate-r16]: bench/results/20261228T010311Z-nemochonk-r16-waveb10/gate.json
[kl-r16]: bench/results/20261228T010311Z-nemochonk-r16-waveb10/kl.json
[kl-r16-wake]: bench/results/20261228T010311Z-nemochonk-r16-waveb10/kl-postwake.json
[num-r16-c1]: bench/results/20261228T010311Z-nemochonk-r16-waveb10/numerics-c1-vs-calibrated-c16.json
[num-r16-wake]: bench/results/20261228T010311Z-nemochonk-r16-waveb10/numerics-postwake-vs-cold.json
[num-r16-r15]: bench/results/20261228T010311Z-nemochonk-r16-waveb10/numerics-r16-vs-r15-c16.json
[qualify-r15]: bench/results/20261227T213952Z-nemochonk-r15-waveb9/qualify.json
[kl-r15]: bench/results/20261227T213952Z-nemochonk-r15-waveb9/kl.json
[qualify-r14]: bench/results/20261227T180735Z-nemochonk-r14-waveb8/qualify.json
[kl-r14]: bench/results/20261227T180735Z-nemochonk-r14-waveb8/kl.json
[qualify-r13]: bench/results/20261227T160105Z-nemochonk-r13-waveb7/qualify.json
[qualify-r2]: bench/results/20261226T223643Z-nemochonk-r2-fitq2/qualify.json
[kl-r2]: bench/results/20261226T223643Z-nemochonk-r2-fitq2/kl.json
[kl-mxfp8-head]: bench/results/20261227-nemochonk-kl-probes/kl-mxfp8-lmhead-vs-mxfp4.json
