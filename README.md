# Mistral 5 NemoChonk-Nano-95B-A7B on two RTX 5090s

<!-- sonde-llm:card:start variant=base -->

![Recipe card: Mistral 5 NemoChonk Nano (r13-waveb7), measured 2026-12-27](docs/img/recipe-card-a96547e8.png)

<!-- sonde-llm:card:end -->

Serving configuration, multi-stage vLLM Dockerfile, SM120 CUDA extensions, launch scripts and raw measurements for Mistral 5 NemoChonk-Nano-95B-A7B on two NVIDIA RTX 5090 cards.

**Goal.** Run up to 16 concurrent coding agents at 1M context on two RTX 5090s and 64 GB host RAM, balancing model fidelity, throughput and vision support.

- **Model** ([Sources and licences](THIRD_PARTY.md))
  - [abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw) merged with [chleba/breadchonk-nano-95b-lora](https://huggingface.co/chleba/breadchonk-nano-95b-lora) (41.4 GiB VRAM + 2.0 GiB host RAM)
    - Canonical mixed FITQ 2.0 routed experts (`fq2p5`/`fq3`/`fq3p5`/`fq4`, 3.15 bpw average) with dead-neuron output masks folded in and MTP `s125` `fq3` head
    - BreadChonk v3 JEPA rsLoRA merged in FP32 onto all 88 DSA and shared-expert targets via [tools/export_ml5_fitq2.py](tools/export_ml5_fitq2.py)
    - Online MXFP8 on dense trunk, Gated DeltaNet projections and Pixtral vision encoder; lossless BF16 target `lm_head`; BF16 `embed_tokens` in pinned host RAM over CUDA UVA
- **Engine** ([Docker build](docker/README.md) · [Configuration](docs/CONFIGURATION.md))
  - [vLLM nightly](https://hub.docker.com/r/vllm/vllm-openai) with [Mistral 5 NemoChonk preview](https://github.com/mistral/Mistral5-NemoChonk-Preview) (TP=2), extended by [docker/Dockerfile](docker/Dockerfile)
    - Six `sm_120a` CUDA extensions (0 register spills): persistent swap-AB FITQ 2.0 v3 decode TC + `ptxas`-tuned `cutlass` grouped TC prefill, lossless small-M W8A16 MXFP8 TC (`kSafeScale`, 2-warp `M=1` GEMV, XOR-swizzled `BM=32/64` w/ `N>=256` guard, 8 MiB Split-K pool), fused BF16 router+topk, 4-subslot chunk-pipelined TP=2 PCIe Gen5 bulk IPC collectives with coalesced 256-word grammar + fused distributed top-64 stochastic MTP sampling, persistent work-balanced 4-head FP8 MQA sparse indexer, and hybrid Split-K/streaming per-row sparse top-k (persistent raw `cudaMalloc` workspace, CUDA-graph & L2-sleep safe)
    - SM120 PTX `cvt.rn.f16x2.e2m1x2` NVFP4 KV dequant, single-pass bit-packed unique-row BF16 Sparse-MQA prefill gather (`min_subchunk=512`), MTP L40 atomic cache-only prefill + HBM embed reuse, CUDA Green Context (144 SMs on decode + eager prefill), GDN `MAX_GEMV_BATCH=4`, prefill MoE overlap, and fail-closed pointer-preserving Level 2 sleep/wake
  - [Launcher](scripts/serve.sh): Mistral native tokenizer/config loader, 288-byte NVFP4 sparse-MQA KV cache with FP8 indexer, batch-sharded sampling
- **Window and KV pool** ([Boot audit][boot-r13] · [Gate report][gate-r13])
  - **1,048,576** tokens per request
  - **16** concurrent slots
  - **1,756,794** NVFP4 KV tokens on GPU (1.68× window, 6.33 GiB per card)
- **Enabled features** ([All switches](docs/CONFIGURATION.md))
  - Native 3-step MTP speculative decoding with fused graph, cache-only L40 prefill, 65K Tekken-Latin MXFP8 draft shortlist, and lossless BF16 target verification
  - Prefix caching with `cached_tokens` in usage, chunked prefill (2,048 tokens), and Level 2 sleep/wake
  - Pixtral vision up to **256** images per prompt

## Numbers

Measured on 2026-12-27 UTC at stock GPU power limits (`575 W` / `600 W`, GPU 0 `+120 MHz` SM clock offset) using `sonde-llm`'s non-greedy default (`temperature=1.0`, `top_p=0.95`). [Qualify receipt][qualify-r13] · [Gate report][gate-r13] · [Waivers][waiver-r13]

Benchmarks bracket coding-agent throughput between a **floor** (uncached writing and reasoning prompts with mixed prefill and decode) and a **ceiling** (68K cached code prompts).

<p align="center">
  <img src="docs/img/decode.svg" alt="Decode throughput: aggregate output tok/s at 1, 4, 8 and 16 streams for floor, floor + long context, and cached code" width="49%" />
  <img src="docs/img/prefill.svg" alt="Prefill and decode by context depth: appended prefill tok/s (left axis) and single-stream decode tok/s (right axis) from 4K to 1M tokens" width="49%" />
</p>

<details>
<summary>Fresh prompts and cached code full tables (2026-12-27 UTC, T=1.0, top_p=0.95)</summary>

**Fresh prompts (floor cells):** ~2,100-token uncached writing and reasoning prompts, 1,024 forced output tokens (`floor-deep@c1` adds a 131K cached prefix; `floor-long@c16` mixes one cached 524K stream into the 16 concurrent streams). **Cached code (ceiling cells):** ~68K cached code prompts per stream, 2,048 forced output tokens. All cells run at `temperature=1.0, top_p=0.95` (earlier releases in the progression table ran at `T=0`, which accepts more MTP drafts per step). [Qualify receipt][qualify-r13]

| Workload | Streams | Requests | Per-stream p50 (tok/s) | Aggregate decode (tok/s) | Burst (tok/s) | TTFT p50 / p99 (s) | Step (ms) | Tokens per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh prompts | 1 | 12 | 421.2 | 423.3 | 369.8 | 0.34 / 0.39 | 5.08 | 2.16 |
| Fresh prompts | 4 | 40 | 255.1 | 998.4 | 873.9 | 0.39 / 1.07 | 7.68 | 2.34 |
| Fresh prompts | 8 | 40 | 171.3 | 1,389.6 | 1,191.6 | 0.43 / 1.97 | 10.37 | 2.40 |
| Fresh prompts | 16 | 40 | 112.9 | 1,859.6 | 1,463.5 | 0.86 / 3.70 | 14.68 | 2.36 |
| Deep cached (`131K`) | 1 | 8 | 302.6 | 305.0 | 224.8 | 0.31 / 7.45 | 5.60 | 1.71 |
| Fresh + 1 long stream (`524K`) | 16 | 42 | 112.3 | 1,791.4 | 1,416.3 | 0.61 / 3.47 | 15.53 | 2.44 |
| Cached code (`68K`) | 1 | 1 | 386.8 | 386.8 | 367.0 | 0.29 / 0.29 | 5.45 | 2.12 |
| Cached code (`68K`) | 16 | 16 | 142.8 | 2,300.2 | 1,736.0 | 2.91 / 3.18 | 15.33 | 2.18 |

Step is the engine's median decode step; tokens per step is the mean number of output tokens per step. Evidence: `receipt=bench/results/20261227T160105Z-nemochonk-r13-waveb7/qualify.json`.

</details>

<details>
<summary>Prefill and decode at depth full table (2026-12-27 UTC, 4K→1M)</summary>

One prompt grown in doubling steps from 4K to 1,003K tokens, each a prefix of the next so each step prefills only the appended suffix; each step then decodes 256 tokens at one stream (`temperature=1.0, top_p=0.95`; [method](bench/README.md#what-sonde-llm-qualify-measures)). [Qualify receipt][qualify-r13]

| Prompt tokens | TTFT (s) | Appended tok/s | Decode (tok/s) | Step (ms) | Tokens per step |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,160 | 0.48 | 8,729 | 420.2 | 5.23 | 2.19 |
| 8,247 | 0.51 | 9,227 | 381.2 | 5.27 | 2.00 |
| 16,425 | 0.78 | 11,095 | 400.8 | 5.31 | 2.12 |
| 32,887 | 1.30 | 12,857 | 381.5 | 5.35 | 2.03 |
| 65,553 | 2.60 | 12,776 | 387.9 | 5.43 | 2.10 |
| 131,051 | 5.14 | 12,764 | 337.6 | 5.60 | 1.88 |
| 262,034 | 10.79 | 12,148 | 296.2 | 5.77 | 1.71 |
| 524,244 | 24.52 | 10,701 | 348.0 | 6.15 | 2.12 |
| 1,026,381 | 65.68 | 7,652 | 269.0 | 6.78 | 1.80 |

Appended prefill reaches **12,857 tok/s** at 32K, holds **12,764 tok/s** at 128K (`+21.1%` over `r12-waveb6`), **12,148 tok/s** at 256K (`+41.1%`), **10,701 tok/s** at 512K (`+59.5%`, TTFT `37.3 s → 24.5 s`), and **7,652 tok/s** at 1,003K (`65.7 s` TTFT, `6.78 ms` decode step).

</details>

### Quality against stock MXFP4

Mean next-token KL divergence (nats, lower is better) and top-1 agreement across 1,642 prompt-logprob positions against stock `mistralai/NemoChonk-Nano-95B-A7B-Preview` MXFP4 on the same Mistral 5 vLLM engine ([method](bench/README.md#quality-and-numerical-invariance-checks)).

| Configuration | Mean KL | Top-1 | Code KL (Top-1) | KV pool | Receipt |
| --- | ---: | ---: | ---: | ---: | --- |
| **Served FITQ 2.0 + BreadChonk v3 + BF16 lm\_head (r13, cold)** | **0.0184** | **95.13%** | **0.0101 (97.18%)** | **1.76M** | [KL r13][kl-r13] |
| Served r13 after Level 2 sleep/wake cycle | 0.0184 | 95.01% | 0.0101 (97.18%) | 1.76M | [KL post-wake][kl-r13-wake] |
| Prior served release (r12-waveb6, cold) | 0.0173 | 95.62% | 0.0095 (97.36%) | 1.76M | [KL r12][kl-r12] |
| Base FITQ 2.0 3.15 bpw without BreadChonk v3 (r2) | 0.0149 | 95.43% | 0.0076 (97.36%) | 1.87M | [KL base][kl-r2] |
| Rejected probe: online MXFP8 `lm_head` (r6 probe) | 0.0201 | 94.95% | 0.0103 (96.61%) | 1.76M | [KL MXFP8 head][kl-mxfp8-head] |

- **Trade-off**: keeping the target `lm_head` in BF16 instead of online MXFP8 saves `+0.0017` nats KL (`0.0184` vs `0.0201`; [KL MXFP8 head][kl-mxfp8-head]) with `0/923` high-confidence flips while retaining a `1.76M`-token KV pool; BreadChonk v3 adds `+0.0035` nats against base MXFP4 as expected from its JEPA rsLoRA update, and post-wake KL (`0.0184`; [KL post-wake][kl-r13-wake]) matches cold identically.

### Serving checks and probes

- **Long context and prefill contention** ([Gate report][gate-r13])
  - 103,154-token deep-context needle recalled in 16-agent replay; 17,527-token prefix reuse matched cold output verbatim
  - **149 ms** p99 (193 ms max) inter-token gap across 15 decode streams during a 32.9K cold prefill (2.6 s); 1 decode stream held `12.2 steps/s` beside a 61.6K cold prefill (4.7 s; `202.6 steps/s` uncontended)
- **Vision** ([Qualify receipt][qualify-r13] · [Gate report][gate-r13])
  - `16 × 1280×800` screenshots ingested in **3.95 s** cold TTFT (`247 ms/img`) and **0.98 s** warm TTFT (`61 ms/img`, `21,824` of `22,041` tokens cached); 33-screenshot conversation history answered in `0.37 s` TTFT
- **Batch-shape numerics and Level 2 sleep/wake** ([Numerics c1/c16][num-c1-c16] · [Numerics post-wake][num-postwake])
  - `c1` vs calibrated 3-run `c16` repeat floor passes `WITHIN_FLOOR` (`mean_kl 0.0036–0.0051`, `97.04–97.63%` top-1 against `0.0078` bound); post-wake `c16` passes `WITHIN_FLOOR` (`0.0054–0.0068`, `97.61–98.30%` top-1); Level 2 sleep takes `0.25 s` (`2.40 GiB`/GPU residual) and wakes in `7.6 s`
- **Verification gate** ([Gate report][gate-r13] · [Waivers][waiver-r13])
  - **81 / 83** live checks passed (`0` warn, `1` skip for `reasoning_history=none`, `2` waived): `live/prefix-append` (`max_tokens=1` emits `[THINK]` stripped by the parser while caching `16,192` of `16,827` prefix tokens) and `live/chat-reverse` (greedy GDN near-tie oscillation on BPE letter reversal); lowest free VRAM across the 1M prefill ramp was `1,222 MiB`/GPU (`0` Xids, `47,457 MiB` host RAM available)

## Quick start

Requires x86-64 Linux, two RTX 5090s (32 GB each), 64 GB host RAM, CUDA 13 driver, Docker with BuildKit and the NVIDIA Container Toolkit, `huggingface_hub`, PyTorch, NumPy, and `safetensors`. First boot compiles kernels into `CACHE_ROOT`; warm boots start in `~55 s`.

```sh
cp scripts/host.env.example scripts/host.env   # set RAW_FITQ2_DIR, RAW_META_DIR, RAW_LORA_DIR, MODEL_DIR, CACHE_ROOT
. scripts/host.env
scripts/fetch.sh                               # downloads pinned repos and exports merged trunk + fitq2-shards/
docker pull ghcr.io/adrienbrault/nemochonk-nano-95b-a7b-2x-rtx5090@sha256:3ee59c302c5a2e21cd4fed6a5ff8c4a5c220ea5d3d7cc1f4b5aa424cf233c6d6
scripts/serve.sh                               # listens on 127.0.0.1:18022 (no API key)
docker logs -f nemochonk-nano-95b-a7b
```

To build the image from source instead of pulling the pinned GHCR digest (`:2026-12-27-r13-waveb7` / `:latest`, [publish record][publish-r13]), see [docker/README.md](docker/README.md); to resume an export or serve base FITQ 2.0 without BreadChonk v3, see [docs/CHECKPOINT.md](docs/CHECKPOINT.md).

**Agent clients must drop prior-turn `reasoning_content` across turns (`reasoning_history=none`).** Upstream Mistral 5 NemoChonk-Nano Preview loops on verbatim reasoning history past 200K context (Mistral HF issue #68).

## Changes, configs, and patches applied

Layered on top of `vllm/vllm-openai` nightly (`f8d35134`) + `mistral/Mistral5-NemoChonk-Preview` (`16916ca8d`), newest first ([Dockerfile](docker/Dockerfile) · [launcher](scripts/serve.sh) · [all switches](docs/CONFIGURATION.md)):

- **r13-waveb7 — Wave B7.1 audited: persistent SM120 4H FP8 MQA indexer, hybrid Split-K/streaming per-row top-k, `ptxas` `cutlass` FITQ2 prefill TC, coalesced grammar, eager prefill Green-144, GDN `MAX_GEMV_BATCH=4`, MTP HBM embed reuse** ([Qualify][qualify-r13] · [Gate][gate-r13] · [KL][kl-r13])
  - Adds persistent work-balanced SM120 4-head FP8 MQA sparse indexer (`_flan_fp8_mqa_4h_C`), hybrid Split-K/streaming per-row sparse top-k (`_flan_topk_per_row_C`, persistent raw `cudaMalloc` Split-K workspace + self-resetting `arrived[]` safe inside 24-SM GreenCtx CUDA graphs and L2 sleep), `N>=256` guard on small-M MXFP8 TC, `ptxas`-tuned `cutlass` FITQ 2.0 grouped prefill TC, coalesced 256-word local-shard grammar bitmask, Green Context 144 on eager prefill, GDN `MAX_GEMV_BATCH=4`, MTP HBM embed reuse, and NVFP4 prefill gather `min_subchunk=512` (all 6 SM120 extensions `0/0/0` spills)
  - Lifts deep-context prefill across the board over `r12-waveb6`: `64K` `+11.4%` (`11,468 → 12,776`), `128K` `+21.1%` (`10,543 → 12,764`), `256K` `+41.1%` (`8,607 → 12,148`), `512K` **+59.5%** (`6,708 → 10,701 tok/s`, TTFT `37.3 s → 24.5 s`), and qualifies the full **1M** ramp (`7,652 tok/s`, `65.7 s` TTFT, `6.78 ms` decode step, `1,222 MiB`/GPU min free VRAM). First release qualified under `sonde-llm`'s non-greedy default (`T=1.0, top_p=0.95`) — greedy `T=0` spot-check confirmed pure engine gains (`floor@c4` `+3.9%` to `1,251 tok/s`, `ceiling@c1` `+17.5%` to `456 tok/s`)

- **r12-waveb6 — Wave B6.4 audited: MXFP8 `kSafeScale` + `M=1` GEMV + `BM=32/64`, pipelined BF16 PCIe AR, PTX `e2m1x2` KV, compacted >32K Sparse-MQA gather, MTP cache-only prefill** ([Qualify][qualify-r12] · [Gate][gate-r12] · [KL][kl-r12])
  - Adds MXFP8 W8A16 `kSafeScale` certification (fail-closed on L2 wake), dedicated 2-warp `M=1` GEMV, XOR-swizzled `BM=32/64` tiles, 8 MiB stream/capture-disjoint Split-K pool, 4-subslot chunk-pipelined bit-exact BF16 TP=2 PCIe AR (`M>=48`), SM120 PTX `cvt.rn.f16x2.e2m1x2` NVFP4 KV dequant, single-pass `214 KiB` bit-packed unique-row BF16 Sparse-MQA prefill gather past 32K, and atomic MTP L40 cache-only prefill
  - Lifts `floor@c1` `+3.5%` (`466.8 → 483.0`), `floor@c4` `+4.5%` (`1,152.4 → 1,203.9`), `floor@c8` `+5.6%` (`1,571.6 → 1,659.0`), `ceiling@c16` **+7.7%** (`2,634.9 → 2,838.1 tok/s`, step `-4.5%`), and all five prefill ramp points (`32K` `+4.1%` to `13,337`, `128K` `+5.4%` to `10,543`, `512K` **+9.2%** to `6,708 tok/s`, TTFT `-3.0 s`) while improving KL to `0.0173` and raising min free VRAM to `1,254 MiB`
- **r11-waveb5 — Hardened Wave B5.2 + local-shard grammar bitmask + `per_row` top-k** ([Qualify][qualify-r11] · [Gate][gate-r11] · [KL][kl-r11])
  - Adds local-shard grammar bitmasking, resolves CUDA kernel edge-case bounds across all four `sm_120a` extensions (88/88 kernels, 0 spills), and hardens Level 2 sleep/wake pointer-fingerprint checks
  - Raises `floor@c8` `+4.2%` (`1,507.6 → 1,571.6`), `floor@c16` `+3.5%` (`2,114.4 → 2,187.8`), `ceiling@c1` `+19.3%` (`379.7 → 452.9`), and `ceiling@c16` `+6.2%` (`2,480.2 → 2,634.9 tok/s`) over `r10-waveb5-perrow` at `1.76M` KV and `0.0182` KL
- **r10-waveb5-perrow — Per-row sparse-indexer top-k backend** ([Qualify][qualify-r10-perrow] · [KL][kl-r10-perrow])
  - Switches `sparse_indexer_topk_backend` from persistent to `per_row`: lifts `ceiling@c16` **+12.9%** (`2,196.9 → 2,480.2 tok/s`), `floor-long@c16` `+2.4%` (`1,950.6 → 1,997.4`), and `floor@c16` `+1.3%` (`2,087.9 → 2,114.4 tok/s`) at `0.0182` KL
- **r10-waveb5 — SM120 FITQ 2.0 v3, small-M MXFP8 TC, BF16 router+topk, TP=2 PCIe bulk IPC + fused distributed sampler, Green Context 144, prefill overlap, Level 2 sleep/wake** ([Qualify][qualify-r10] · [KL][kl-r10])
  - Consolidates Wave B1–B5 kernels and runtime patches: doubles single-stream and concurrent decode over `r2-fitq2` (`floor@c1` `+94.6%` `240.0 → 467.2`, `floor@c4` `+128.1%` `512.4 → 1,168.9`, `floor@c8` `+105.6%` `727.2 → 1,495.3 tok/s`) and adds 16-stream qualification (`floor@c16` `2,087.9`, `prefill@32k` `+95.5%` `6,596 → 12,899`, `prefill@500k` `+41.7%` `4,329 → 6,136 tok/s`)
- **r2-fitq2 — Initial FITQ 2.0 3.15 bpw + BreadChonk v3 + MTP=3 + Vision baseline** ([Qualify][qualify-r2] · [KL][kl-r2])
  - First qualified FITQ 2.0 serving build (`floor@c1` `240.0`, `floor@c4` `512.4`, `floor@c8` `727.2 tok/s`, `prefill@32k` `6,596`, `prefill@500k` `4,329 tok/s`, `1.87M` KV, `0.0149` base KL)
- **Base (`day0`)**: pinned `vllm/vllm-openai` nightly (`f8d35134`) + `mistral/Mistral5-NemoChonk-Preview` (`16916ca8d`) with online MXFP8 trunk/vision, CPU UVA `embed_tokens`, and 288-byte NVFP4 sparse-MQA KV cache

## Progression across served configurations

The chart follows every qualify measurement from the initial FITQ 2.0 baseline (`r2-fitq2`, 2026-12-26) through `r13-waveb7` (2026-12-27). [r2 baseline][qualify-r2] · [r10 Wave B5][qualify-r10] · [r10 per-row][qualify-r10-perrow] · [r11 Wave B5][qualify-r11] · [r12 Wave B6][qualify-r12] · [r13 served][qualify-r13] · [Chart inputs](bench/history-chart.json)

<p align="center">
  <img src="docs/img/release-history.svg" width="900" alt="r2-fitq2 through r13-waveb7 on two RTX 5090s: per-stream decode, aggregate decode, TTFT, prefill, KV pool and KL progression." />
</p>

[Wide PNG](docs/img/release-history-wide.png) · [Wide SVG](docs/img/release-history-wide.svg) · [How to regenerate](bench/README.md#regenerating-charts)

Newest first. `r2-fitq2` ran up to `c8`, `r10` through `r12` qualified at `T=0`, and `r13-waveb7` switched to `sonde-llm`'s non-greedy default (`T=1.0, top_p=0.95`) with a `4K→1M` prefill ramp.

<!-- sonde-llm:progression:start variant=base -->

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **r13-waveb7**<br>`26-12-27` | 423.3 (421.2) | 998.4 (255.1) | 1,389.6 (171.3) | 1,859.6 (112.9) | 0.34<br>0.86 | 11.2k | 1.76M | `b119e347` | Wave B7.1 (non-greedy T=1.0, top_p=0.95): persistent work-balanced SM120 4H FP8 MQA indexer, hybrid Split-K/streaming per-row top-k (raw cudaMalloc ws + self-reset arrived[]), MXFP8 N>=256 guard, ptxas cutlass FITQ2 prefill TC, coalesced 256-word grammar, eager prefill Green-144, GDN MAX_GEMV_BATCH=4, MTP HBM embed reuse, NVFP4 min_subchunk=512 |
| *Workload changed between the rows above and below (floor\_deep, generator, prefill.depths, request.temperature, request.top\_p): not comparable* |  |  |  |  |  |  |  |  |  |
| **r12-waveb6**<br>`26-12-27` | 483.0 (496.3) | 1,203.9 (318.7) | 1,659.0 (210.6) | 2,141.0 (136.7) | 0.34<br>0.63 | 9.33k | 1.76M | `235619ac` | Wave B6.4: MXFP8 W8A16 kSafeScale + M=1 GEMV + BM=32/64 XOR-swizzled + 8 MiB Split-K, 4-subslot pipelined BF16 TP2 PCIe AR (b=64 @ M>=48), MTP L40 cache-only prefill, SM120 PTX e2m1x2 NVFP4 KV dequant, single-pass bit-packed Sparse-MQA prefill gather >32K |
| **r11-waveb5**<br>`26-12-27` | 466.8 (479.0) | 1,152.4 (284.0) | 1,571.6 (210.4) | 2,187.8 (137.7) | 0.34<br>0.66 | 8.79k | 1.76M | `8a274d4a` | Wave B5.2+ (hardened): SM120 FITQ2 v3, MXFP8 small-M TC, BF16 fused router+topk, TP2 PCIe IPC bulk & fused C++ dist stochastic MTP sampler, local-shard grammar bitmask, per_row top-k, Green Context 144, hardened L2 sleep/wake |
| **r10-waveb5-perrow**<br>`26-12-27` | 446.5 (439.3) | 1,162.9 (300.2) | 1,507.6 (192.1) | 2,114.4 (129.1) | 0.34<br>0.71 | 8.80k | 1.76M | `a98893e3` | Wave B5.2 + sparse_indexer_topk_backend=per_row (6.7x faster topk at 1M stride) |
| **r10-waveb5**<br>`26-12-27` | 467.2 (513.9) | 1,168.9 (306.4) | 1,495.3 (192.2) | 2,087.9 (132.3) | 0.34<br>0.51 | 8.81k | 1.76M | `8ecb2131` | Wave B5.2: SM120 FITQ2 v3, MXFP8 small-M TC, BF16 fused router+topk, TP2 PCIe IPC bulk & fused C++ dist stochastic MTP sampler, Green Context 144, L2 sleep/wake |

<details>
<summary>Earlier releases (1; workload changed: ceiling.concurrency, floor.concurrency, floor_long.concurrency)</summary>

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **r2-fitq2**<br>`26-12-26` | 240.0 (243.6) | 512.4 (134.7) | 727.2 (93.7) | — | 0.52<br>— | 5.36k | 1.87M | `466a7a1b` | FITQ 2.0 3.15bpw (abliter8 canonical mixed fq2p5..fq4 + output_mask) + BreadChonk v3 rsLoRA + MTP s125 FITQ2 fq3 + Vision MXFP8 + 1.87M KV |

</details>

Release is the release label, else the image tag, above the date measured (UTC). Floor columns hold the floor cell's decode aggregate with its per-stream decode p50 in parentheses (tok/s); TTFT is the p50 at each concurrency its header lists, in seconds. Prefill is the mean appended prefill rate over the ramp steps on a cached prefix (tok/s), or the mean cold prefill rate, marked cold, without them. KV pool is the served pool in tokens. Receipt is the first eight hex digits of the receipt file's hash.
A workload-changed row, or the summary of the earlier releases when it names one, separates receipts that measured different workloads (the named components differ): numbers above it do not compare with numbers below.

<!-- sonde-llm:progression:end -->

## Hardware

| Part | Details |
| --- | --- |
| GPUs | <ul><li>Two NVIDIA RTX 5090 (`32,607 MiB` GDDR7 each), PCIe Gen5 x8/x8, **PCIe P2P enabled**, no NVLink</li><li>Stock power limits (`575 W` and `600 W`, GPU 0 `+120 MHz` SM clock offset); power draw not logged</li></ul> |
| Host and memory | <ul><li>AMD Ryzen 7 9800X3D, 64 GB DDR5 (`61,824 MiB` visible)</li><li>`~2.0 GiB` pinned host memory for BF16 `embed_tokens` (CUDA UVA), leaving `47,457 MiB` (`46.3 GiB`) available after the 1M gate run</li></ul> |

## Method, caveats and repository map

- **Method** ([Benchmark docs](bench/README.md))
  - `## Numbers` comes from the 2026-12-27 `16:01 UTC` qualify boot of `r13-waveb7` (`81/83` strict gate, 2 waived, `temperature=1.0, top_p=0.95`; [receipt][qualify-r13]) and the same-boot 1,642-position KL pass against stock MXFP4 ([KL receipt][kl-r13]).
- **GDN non-determinism**
  - Mistral 5 Gated DeltaNet kernels are not batch-invariant across concurrent batch shapes; identical greedy prompts can fork at near-ties. Calibrated `c1` vs `c16` and post-wake `c16` numerics stay inside the empirical 3-run `c16` repeat floor ([Numerics c1/c16][num-c1-c16] · [Numerics post-wake][num-postwake]).
- **Waived gate probes**
  - `live/prefix-append` requests `max_tokens=1`, which emits `[THINK]` stripped by the Mistral parser while caching `16,192` of `16,827` prefix tokens; full multi-token prefix reuse passes in `live/prefix-cache`. `live/chat-reverse` oscillates near the 1024-token greedy reasoning cap due to GDN near-ties ([Waivers][waiver-r13]).
- **Reasoning history and Level 2 sleep security**
  - Clients must omit prior-turn `reasoning_content` to avoid upstream >200K context loops (Mistral HF issue #68). `scripts/serve.sh` binds `127.0.0.1:18022` with `VLLM_SERVER_DEV_MODE=1` for `/sleep` and `/wake_up`; keep that port loopback-only and never expose it directly to untrusted networks.
- **Repository map**
  - **Build and config:** [Docker & SM120 kernels](docker/README.md) · [Launcher & profile](scripts) · [Checkpoint exporter](tools/export_ml5_fitq2.py) · [Switches & rollback](docs/CONFIGURATION.md) · [Checkpoint guide](docs/CHECKPOINT.md)
  - **Benchmarks and licences:** [Benchmark docs & receipts](bench/README.md) · [Third-party licences](THIRD_PARTY.md)

Original work in this repository uses the [MIT licence](LICENSE). Third-party components and model weights keep their respective licences in [THIRD_PARTY.md](THIRD_PARTY.md).

[boot-r13]: bench/results/20261227T160105Z-nemochonk-r13-waveb7/boot-audit.json
[qualify-r13]: bench/results/20261227T160105Z-nemochonk-r13-waveb7/qualify.json
[gate-r13]: bench/results/20261227T160105Z-nemochonk-r13-waveb7/gate.json
[waiver-r13]: bench/results/20261227T160105Z-nemochonk-r13-waveb7/qualify.waivers.json
[publish-r13]: bench/results/20261227T160105Z-nemochonk-r13-waveb7/publish.json
[kl-r13]: bench/results/20261227T160105Z-nemochonk-r13-waveb7/kl.json
[kl-r13-wake]: bench/results/20261227T160105Z-nemochonk-r13-waveb7/kl-postwake.json
[num-c1-c16]: bench/results/20261227T160105Z-nemochonk-r13-waveb7/numerics-c1-vs-calibrated-c16.json
[num-postwake]: bench/results/20261227T160105Z-nemochonk-r13-waveb7/numerics-postwake-vs-cold.json
[qualify-r12]: bench/results/20261227T122357Z-nemochonk-r12-waveb6/qualify.json
[gate-r12]: bench/results/20261227T122357Z-nemochonk-r12-waveb6/gate.json
[kl-r12]: bench/results/20261227T122357Z-nemochonk-r12-waveb6/kl.json
[qualify-r11]: bench/results/20261227T051122Z-nemochonk-r11-waveb5/qualify.json
[gate-r11]: bench/results/20261227T051122Z-nemochonk-r11-waveb5/gate.json
[kl-r11]: bench/results/20261227T051122Z-nemochonk-r11-waveb5/kl.json
[qualify-r10-perrow]: bench/results/20261227T041702Z-nemochonk-r10-waveb5-perrow/qualify.json
[kl-r10-perrow]: bench/results/20261227T041702Z-nemochonk-r10-waveb5-perrow/kl.json
[qualify-r10]: bench/results/20261227T035806Z-nemochonk-r10-waveb5/qualify.json
[kl-r10]: bench/results/20261227T035806Z-nemochonk-r10-waveb5/kl.json
[qualify-r2]: bench/results/20261226T223643Z-nemochonk-r2-fitq2/qualify.json
[kl-r2]: bench/results/20261226T223643Z-nemochonk-r2-fitq2/kl.json
[kl-mxfp8-head]: bench/results/20261227-nemochonk-kl-probes/kl-mxfp8-lmhead-vs-mxfp4.json
