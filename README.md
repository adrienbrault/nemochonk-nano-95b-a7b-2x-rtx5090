# Mistral 5 NemoChonk-Nano-95B-A7B on two RTX 5090s

<!-- sonde-llm:card:start variant=base -->

![Recipe card: Mistral 5 NemoChonk Nano (r14-waveb8), measured 2026-12-27](docs/img/recipe-card-f3c71fdd.png)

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
    - Nine zero-spill `sm_120a` CUDA extensions: lossless BF12+CSR `lm_head`, native NVFP4 Sparse-MQA, FITQ 2.0 prefill/decode TC, MXFP8 small-M TC/GEMV, BF16 router, TP=2 sharded 4H indexer, per-row top-k and fused GDP prefill
    - Copy-Engine PCIe DMA BF12-wire all-reduce (`32.4 GB/s`), zero-fallback distributed radix sampler with delta-hist tail, CUDA Green Context (`128` decode / `96` prefill SMs) and Level 2 sleep/wake
  - [Launcher](scripts/serve.sh): Mistral native loader, 288-byte NVFP4 sparse-MQA KV cache with FP8 indexer, batch-sharded sampling
- **Window and KV pool** ([Boot audit][boot-r15] · [Gate report][gate-r15])
  - **1,048,576** tokens per request
  - **16** concurrent slots
  - **1,756,794** GPU NVFP4 KV tokens (`1.68×` window, `6.33 GiB`/card)
- **Enabled features** ([All switches](docs/CONFIGURATION.md))
  - Native 3-step MTP speculative decoding (fused graph, cache-only L40 prefill, draft top-k reuse, 65K Tekken-Latin shortlist, lossless BF12+CSR verification)
  - Prefix caching with `cached_tokens`, chunked prefill (`3,072` tokens) and Level 2 sleep/wake (`0.25 s` / `9.1 s`)
  - Pixtral vision up to **256** images per prompt

## Numbers

Measured on 2026-12-27 UTC at stock GPU power limits (`575 W` / `600 W`, GPU 0 `+120 MHz` SM clock offset) using `sonde-llm v0.1.2`'s non-greedy default (`temperature=1.0`, `top_p=0.95`). [Qualify receipt][qualify-r15] · [Gate report][gate-r15] · [Waivers][waiver-r15]

Benchmarks bracket coding-agent throughput between a **floor** (uncached writing and reasoning prompts with mixed prefill and decode) and a **ceiling** (64K cached code prompts).

<p align="center">
  <img src="docs/img/decode.svg?v=e0ae790d" alt="Decode throughput: aggregate output tok/s at 1, 4, 8 and 16 streams for floor, floor + long context, and cached code" width="49%" />
  <img src="docs/img/prefill.svg?v=a903fbbd" alt="Prefill and decode by context depth: appended prefill tok/s (left axis) and single-stream decode tok/s (right axis) from 4K to 1M tokens" width="49%" />
</p>

<details>
<summary>Fresh prompts and cached code full tables (2026-12-27 UTC, T=1.0, top_p=0.95)</summary>

**Floor cells:** ~2,100-token uncached writing/reasoning prompts, 1,024 forced output tokens (`floor-deep@c1` adds a 131K cached prefix; `floor-long@c16` mixes one 524K stream into 16 streams). **Ceiling cells:** ~64K cached code prompts, 2,048 forced output tokens (`T=1.0, top_p=0.95`; earlier `T=0` releases accept more MTP drafts per step). [Qualify receipt][qualify-r15]

| Workload | Streams | Requests | Per-stream p50 (tok/s) | Aggregate decode (tok/s) | Burst (tok/s) | TTFT p50 / p99 (s) | Step (ms) | Tokens per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh prompts | 1 | 12 | 414.3 | 433.3 | 382.7 | 0.31 / 0.33 | 4.65 | 2.09 |
| Fresh prompts | 4 | 40 | 282.1 | 1,098.0 | 958.9 | 0.35 / 0.97 | 7.27 | 2.45 |
| Fresh prompts | 8 | 40 | 196.6 | 1,549.0 | 1,317.0 | 0.37 / 1.75 | 9.70 | 2.55 |
| Fresh prompts | 16 | 40 | 129.4 | 2,057.1 | 1,570.7 | 1.17 / 3.29 | 13.90 | 2.52 |
| Deep cached (`131K`) | 1 | 8 | 332.0 | 332.0 | 302.3 | 0.30 / 0.34 | 5.06 | 1.69 |
| Fresh + 1 long stream (`524K`) | 16 | 42 | 116.2 | 1,900.5 | 1,503.4 | 0.58 / 3.12 | 14.83 | 2.45 |
| Cached code (`64K`) | 1 | 1 | 459.5 | 459.5 | 432.8 | 0.28 / 0.28 | 4.90 | 2.27 |
| Cached code (`64K`) | 16 | 16 | 162.8 | 2,627.6 | 2,024.8 | 2.86 / 3.09 | 13.70 | 2.26 |

Step is the engine's median decode step; tokens per step is the mean output tokens per step. Evidence: `receipt=bench/results/20261227T213952Z-nemochonk-r15-waveb9/qualify.json`.

</details>

<details>
<summary>Prefill and decode at depth full table (2026-12-27 UTC, 4K→1M)</summary>

One prompt grown in doubling steps from 4K to 1,003K tokens, each a prefix of the next so each step prefills only the appended suffix, then decodes 256 tokens at one stream (`T=1.0, top_p=0.95`; [method](bench/README.md#what-sonde-llm-qualify-measures)). [Qualify receipt][qualify-r15]

| Prompt tokens | TTFT (s) | Appended tok/s | Decode (tok/s) | Step (ms) | Tokens per step |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,166 | 0.44 | 9,488 | 433.0 | 4.73 | 2.05 |
| 8,279 | 0.46 | 10,265 | 427.3 | 4.75 | 2.03 |
| 16,515 | 0.69 | 12,665 | 375.3 | 4.79 | 1.80 |
| 32,947 | 1.11 | 15,061 | 401.9 | 4.88 | 1.95 |
| 65,877 | 2.02 | 16,569 | 430.7 | 4.90 | 2.10 |
| 131,536 | 3.88 | 17,011 | 367.3 | 5.06 | 1.85 |
| 263,070 | 8.01 | 16,500 | 328.8 | 5.16 | 1.70 |
| 526,152 | 17.90 | 14,727 | 341.1 | 5.57 | 1.87 |
| 1,030,223 | 42.54 | 11,857 | 368.0 | 6.04 | 2.21 |

Appended prefill reaches **17,011 tok/s** at 128K (`+18.8%` over `r14-waveb8`), holds **16,500 tok/s** at 256K (`+18.1%`), **14,727 tok/s** at 512K (`+15.9%`, TTFT `20.7 s → 17.9 s`), and **11,857 tok/s** at 1,003K (`+14.0%`, TTFT `48.5 s → 42.5 s`, `6.04 ms` step).

</details>

### Quality against stock MXFP4

Mean next-token KL divergence (nats, lower is better) and top-1 agreement across 1,642 prompt-logprob positions against stock `mistralai/NemoChonk-Nano-95B-A7B-Preview` MXFP4 on the same Mistral 5 vLLM engine ([method](bench/README.md#quality-and-numerical-invariance-checks)).

| Configuration | Mean KL | Top-1 | Code KL (Top-1) | KV pool | Receipt |
| --- | ---: | ---: | ---: | ---: | --- |
| **Served FITQ 2.0 + BreadChonk v3 + BF12+CSR lm\_head (r15, cold)** | **0.0181** | **95.13%** | **0.0093 (96.99%)** | **1.76M** | [KL r15][kl-r15] |
| Served r15 after Level 2 sleep/wake cycle | 0.0182 | 95.13% | 0.0092 (97.74%) | 1.76M | [KL post-wake][kl-r15-wake] |
| Prior served release (r14-waveb8, cold) | 0.0180 | 95.25% | 0.0094 (97.36%) | 1.76M | [KL r14][kl-r14] |
| Base FITQ 2.0 3.15 bpw without BreadChonk v3 (r2) | 0.0149 | 95.43% | 0.0076 (97.36%) | 1.87M | [KL base][kl-r2] |
| Rejected probe: online MXFP8 `lm_head` (r6 probe) | 0.0201 | 94.95% | 0.0103 (96.61%) | 1.76M | [KL MXFP8 head][kl-mxfp8-head] |

- **BF12+CSR `lm_head` trade-off:** bit-exact BF12+CSR saves `382.4 MiB` total VRAM (`191.2 MiB`/GPU) and runs `1.35–1.41×` faster while matching BF16 KL (`0.0181` vs `0.0180`, `max_kl` `0.3240` vs `0.4729`, `0/923` high-confidence flips; post-wake `0.0182`, `code 0.0092`), avoiding the `0.0201` regression of MXFP8 `lm_head` ([KL r15][kl-r15] · [KL post-wake][kl-r15-wake] · [KL MXFP8 head][kl-mxfp8-head]).

### Serving checks and probes

- **Long context and vision** ([Gate report][gate-r15] · [Qualify receipt][qualify-r15]): **160 ms** p99/max gap across 15 streams beside a 33.3K cold prefill (`10.0 steps/s` beside 60.8K, `0` preemptions, `85.9%` hit rate); `16 × 1280×800` screenshots in **4.35 s** cold / **1.70 s** warm (`21,824 / 22,041` cached) and 33-screenshot history passed
- **Numerics and Level 2 sleep/wake** ([c1/c16][num-r15-c1] · [Post-wake][num-r15-wake]): cold `c1`/`c16` (`0.0059–0.0075` KL) and post-wake `c16` (`0.0052–0.0091` KL) pass `WITHIN_FLOOR` with **0.000000 nats** `pos0` KL (`16/16`); sleep `0.25 s` / wake `9.1 s` (verified across `26 GiB`/GPU `0xAB` overwrite)
- **Verification gate** ([Gate report][gate-r15] · [Waivers][waiver-r15]): **83 / 84** live checks passed (`0` warn, `1` skip, `1` waived `live/chat-reverse`; `prefix-append` and `N12` pass); min free VRAM `1,342 / 1,344 MiB`/GPU at 1M (`0` Xids, `44,088 MiB` host RAM free, `0` swap growth)

## Quick start

Requires x86-64 Linux, two RTX 5090s (32 GB each), 64 GB host RAM, CUDA 13 driver, Docker with BuildKit and the NVIDIA Container Toolkit, `huggingface_hub`, PyTorch, NumPy, and `safetensors`. First boot compiles kernels into `CACHE_ROOT`; warm boots start in `~43 s`.

```sh
cp scripts/host.env.example scripts/host.env   # set RAW_FITQ2_DIR, RAW_META_DIR, RAW_LORA_DIR, MODEL_DIR, CACHE_ROOT
. scripts/host.env
scripts/fetch.sh                               # downloads pinned repos and exports merged trunk + fitq2-shards/
docker pull ghcr.io/adrienbrault/nemochonk-nano-95b-a7b-2x-rtx5090@sha256:4f6c42e8f9578ccb504c2a81056f232a85094fa5a268653b6d3bb3e6b9ffb1bc
scripts/serve.sh                               # listens on 127.0.0.1:18022 (no API key)
docker logs -f nemochonk-nano-95b-a7b
```

For source builds (`:2026-12-27-r15-waveb9` / `:latest`) see [docker/README.md](docker/README.md); for checkpoint export, base FITQ 2.0 without BreadChonk v3, or rollbacks see [docs/CHECKPOINT.md](docs/CHECKPOINT.md) and [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

**Agent clients must drop prior-turn `reasoning_content` across turns (`reasoning_history=none`).** Upstream Mistral 5 NemoChonk-Nano Preview loops on verbatim reasoning history past 200K context (Mistral HF issue #68).

## Changes, configs, and patches applied

Recent milestones, newest first ([Dockerfile](docker/Dockerfile) · [build stages](docker/README.md) · [switches](docs/CONFIGURATION.md) · [full history](docs/HISTORY.md)):

- **`r15-waveb9` (`sha256:4f6c42e8`, 2026-12-27)** ([Qualify][qualify-r15] · [Gate][gate-r15] · [KL][kl-r15] · [Image][publish-r15])
  - Adds lossless SM120 BF12+CSR `lm_head` (`-191.2 MiB`/GPU, `1.35–1.41×`), zero-SM Copy-Engine PCIe DMA BF12-wire all-reduce (`32.4 GB/s`), native NVFP4 Sparse-MQA CUDA (0 DtoH syncs), 3-CTA/SM FITQ 2.0 prefill TC, MXFP8 `M<=4` GEMV, delta-hist tail sampler and `chunk=3072` / Green-96/128 (9 extensions, 0 spills)
  - Over `r14-waveb8`: `floor@c4` **+14.1%** (`1,098`), `c8` **+8.9%** (`1,549`), `c16` **+7.2%** (`2,057`, `13.90 ms`), `ceiling@c16` **+8.5%** (`2,628`), prefill `128K` **17.0k** (`+18.8%`) and **1M `11.9k`** (`+14.0%`, `42.5 s` TTFT), L2 wake `9.1 s`, `0.0181` KL, `1,342 MiB`/GPU free
- **`r14-waveb8` (`sha256:cfd6de2e`, 2026-12-27)** ([Qualify][qualify-r14] · [KL][kl-r14]): zero-fallback 256-bin distributed radix `top_p` sampler, transpose-free SM120 MXFP8 W8A16 TC, TP=2 sharded sparse indexer via PCIe IPC `all_gather_i32`, MTP draft top-k reuse, fused SM120 GDP prefill + odd-row `chunk_fwd_o` and Green-112/128 (`+35.9%` 1M prefill to `10.4k`)
- **Waves B5–B7 (`r10-waveb5` – `r13-waveb7`, 2026-12-27):** persistent 4H FP8 MQA indexer + hybrid per-row top-k + first `4K→1M` `T=1.0` qualify ([r13][qualify-r13]), MXFP8 `kSafeScale` + pipelined BF16 PCIe AR + PTX NVFP4 KV ([r12][qualify-r12]), local-shard grammar & hardened L2 sleep ([r11][qualify-r11]), `per_row` top-k ([r10-perrow][qualify-r10-perrow]) and Wave B1–B5 SM120 consolidation ([r10][qualify-r10])
- **Earlier baseline (`r2-fitq2`, `day0`, 2026-12-26):** initial FITQ 2.0 3.15 bpw + BreadChonk v3 + MTP=3 + Vision build ([r2][qualify-r2]); full wave-by-wave logs archived in [docs/HISTORY.md](docs/HISTORY.md) and [bench/results](bench/results)

## Progression across served configurations

![r2-fitq2 through r15-waveb9 on two RTX 5090s: per-stream decode, aggregate decode, TTFT, prefill, KV pool and KL progression](docs/img/release-history.svg?v=9d40016a)

`r2-fitq2` ran up to `c8`, `r10`–`r12` qualified at `T=0`, and `r13-waveb7` onward use non-greedy `T=1.0, top_p=0.95` with a `4K→1M` prefill ramp. [Wide PNG](docs/img/release-history-wide.png) · [Wide SVG](docs/img/release-history-wide.svg) · [Chart inputs](bench/history-chart.json) · [Serving history](docs/HISTORY.md) · [How to regenerate](bench/README.md#regenerating-charts)

<!-- sonde-llm:progression:start variant=base -->

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **r15-waveb9**<br>`26-12-27` | 433.3 (414.3) | 1,098.0 (282.1) | 1,549.0 (196.6) | 2,057.1 (129.4) | 0.31<br>1.17 | 14.3k | 1.76M | `e04d3627` | Wave B9+: lossless SM120 BF12+CSR lm_head (-191 MiB/GPU), zero-SM CE-DMA BF12-wire AllReduce (32.4 GB/s), native SM120 NVFP4 Sparse-MQA CUDA (0 DtoH syncs), 3-CTA/SM FITQ2 prefill TC + chunk=3072 + Green-96/128, MXFP8 M<=4 reg-direct GEMV, delta-hist tail sampler |
| **r14-waveb8**<br>`26-12-27` | 423.1 (421.3) | 962.5 (240.7) | 1,422.5 (182.8) | 1,919.5 (115.3) | 0.33<br>0.78 | 12.7k | 1.76M | `17379a32` | Wave B8: zero-fallback distributed radix top-p sampler, transpose-free SM120 MXFP8 W8A16 TC, TP=2 sharded sparse indexer via PCIe IPC all_gather_i32, MTP draft steps 1-2 top-k reuse, fused SM120 GDP prefill + odd-row chunk_o, Green-112/128 |
| **r13-waveb7**<br>`26-12-27` | 423.3 (421.2) | 998.4 (255.1) | 1,389.6 (171.3) | 1,859.6 (112.9) | 0.34<br>0.86 | 11.2k | 1.76M | `b119e347` | Wave B7.1 (non-greedy T=1.0, top_p=0.95): persistent work-balanced SM120 4H FP8 MQA indexer, hybrid Split-K/streaming per-row top-k (raw cudaMalloc ws + self-reset arrived[]), MXFP8 N>=256 guard, ptxas cutlass FITQ2 prefill TC, coalesced 256-word grammar, eager prefill Green-144, GDN MAX_GEMV_BATCH=4, MTP HBM embed reuse, NVFP4 min_subchunk=512 |
| *Workload changed between the rows above and below (floor\_deep, generator, prefill.depths, request.temperature, request.top\_p): not comparable* |  |  |  |  |  |  |  |  |  |
| **r12-waveb6**<br>`26-12-27` | 483.0 (496.3) | 1,203.9 (318.7) | 1,659.0 (210.6) | 2,141.0 (136.7) | 0.34<br>0.63 | 9.33k | 1.76M | `235619ac` | Wave B6.4: MXFP8 W8A16 kSafeScale + M=1 GEMV + BM=32/64 XOR-swizzled + 8 MiB Split-K, 4-subslot pipelined BF16 TP2 PCIe AR (b=64 @ M>=48), MTP L40 cache-only prefill, SM120 PTX e2m1x2 NVFP4 KV dequant, single-pass bit-packed Sparse-MQA prefill gather >32K |
| **r11-waveb5**<br>`26-12-27` | 466.8 (479.0) | 1,152.4 (284.0) | 1,571.6 (210.4) | 2,187.8 (137.7) | 0.34<br>0.66 | 8.79k | 1.76M | `8a274d4a` | Wave B5.2+ (hardened): SM120 FITQ2 v3, MXFP8 small-M TC, BF16 fused router+topk, TP2 PCIe IPC bulk & fused C++ dist stochastic MTP sampler, local-shard grammar bitmask, per_row top-k, Green Context 144, hardened L2 sleep/wake |

Release is the release label, else the image tag, above the date measured (UTC). Floor columns hold the floor cell's decode aggregate with its per-stream decode p50 in parentheses (tok/s); TTFT is the p50 at each concurrency its header lists, in seconds. Prefill is the mean appended prefill rate over the ramp steps on a cached prefix (tok/s), or the mean cold prefill rate, marked cold, without them. KV pool is the served pool in tokens. Receipt is the first eight hex digits of the receipt file's hash.
A workload-changed row, or the summary of the earlier releases when it names one, separates receipts that measured different workloads (the named components differ): numbers above it do not compare with numbers below.

<!-- sonde-llm:progression:end -->

## Hardware

| Part | Details |
| --- | --- |
| GPUs | <ul><li>Two NVIDIA RTX 5090 (`32,607 MiB` GDDR7 each), PCIe Gen5 x8/x8, <strong>PCIe P2P enabled</strong>, no NVLink</li><li>Stock power limits (`575 W` and `600 W`, GPU 0 `+120 MHz` SM clock offset); power draw not logged</li></ul> |
| Host and memory | <ul><li>AMD Ryzen 7 9800X3D, 64 GB DDR5 (`61,824 MiB` visible)</li><li>`~2.0 GiB` pinned host memory for BF16 `embed_tokens` (CUDA UVA), leaving `44,088 MiB` (`43.1 GiB`) available after the 1M qualify ramp</li></ul> |

## Method, caveats and repository map

- **Method:** `## Numbers` comes from the 2026-12-27 `21:39 UTC` `r15-waveb9` qualify boot (`83/84` strict gate, 1 waived, `T=1.0, top_p=0.95`; [receipt][qualify-r15]) and same-boot 1,642-position KL pass against stock MXFP4 ([KL][kl-r15] · [Benchmark docs](bench/README.md))
- **GDN non-determinism:** Mistral 5 Gated DeltaNet kernels are not batch-invariant across concurrent shapes; cold `c1`/`c16` and post-wake `c16` numerics stay inside the 3-run `c16` repeat floor (`pos0` KL `0.000000`, `16/16`; [c1/c16][num-r15-c1] · [post-wake][num-r15-wake])
- **Waived probe:** only `live/chat-reverse` is waived due to greedy GDN near-tie oscillation on BPE letter reversal (`ELEPHANT -> TNAHPELE`); `live/prefix-append` and `live/sampling-sanity` both pass ([Waivers][waiver-r15])
- **Reasoning history and sleep security:** clients must omit prior-turn `reasoning_content` (Mistral HF issue #68); `scripts/serve.sh` binds `127.0.0.1:18022` with `VLLM_SERVER_DEV_MODE=1` for `/sleep` and `/wake_up` — keep it loopback-only
- **Repository map**
  - **Build and config:** [Docker & SM120 kernels](docker/README.md) · [Launcher & profile](scripts) · [Checkpoint exporter](tools/export_ml5_fitq2.py) · [Switches & rollback](docs/CONFIGURATION.md) · [Checkpoint guide](docs/CHECKPOINT.md)
  - **Benchmarks and history:** [Serving history](docs/HISTORY.md) · [Benchmark docs & receipts](bench/README.md) · [Third-party licences](THIRD_PARTY.md)

Original work in this repository uses the [MIT licence](LICENSE). Third-party components and model weights keep their respective licences in [THIRD_PARTY.md](THIRD_PARTY.md).

[boot-r15]: bench/results/20261227T213952Z-nemochonk-r15-waveb9/boot-audit.json
[qualify-r15]: bench/results/20261227T213952Z-nemochonk-r15-waveb9/qualify.json
[gate-r15]: bench/results/20261227T213952Z-nemochonk-r15-waveb9/gate.json
[waiver-r15]: bench/results/20261227T213952Z-nemochonk-r15-waveb9/qualify.waivers.json
[publish-r15]: bench/results/20261227T213952Z-nemochonk-r15-waveb9/publish.json
[kl-r15]: bench/results/20261227T213952Z-nemochonk-r15-waveb9/kl.json
[kl-r15-wake]: bench/results/20261227T213952Z-nemochonk-r15-waveb9/kl-postwake.json
[num-r15-c1]: bench/results/20261227T213952Z-nemochonk-r15-waveb9/numerics-c1-vs-calibrated-c16.json
[num-r15-wake]: bench/results/20261227T213952Z-nemochonk-r15-waveb9/numerics-postwake-vs-cold.json
[qualify-r14]: bench/results/20261227T180735Z-nemochonk-r14-waveb8/qualify.json
[kl-r14]: bench/results/20261227T180735Z-nemochonk-r14-waveb8/kl.json
[qualify-r13]: bench/results/20261227T160105Z-nemochonk-r13-waveb7/qualify.json
[qualify-r12]: bench/results/20261227T122357Z-nemochonk-r12-waveb6/qualify.json
[qualify-r11]: bench/results/20261227T051122Z-nemochonk-r11-waveb5/qualify.json
[qualify-r10-perrow]: bench/results/20261227T041702Z-nemochonk-r10-waveb5-perrow/qualify.json
[qualify-r10]: bench/results/20261227T035806Z-nemochonk-r10-waveb5/qualify.json
[qualify-r2]: bench/results/20261226T223643Z-nemochonk-r2-fitq2/qualify.json
[kl-r2]: bench/results/20261226T223643Z-nemochonk-r2-fitq2/kl.json
[kl-mxfp8-head]: bench/results/20261227-nemochonk-kl-probes/kl-mxfp8-lmhead-vs-mxfp4.json
