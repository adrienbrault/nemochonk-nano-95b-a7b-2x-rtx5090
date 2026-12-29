# Mistral 5 NemoChonk-Nano-95B-A7B on two RTX 5090s

<!-- sonde-llm:card:start variant=base -->

![Recipe card: Mistral 5 NemoChonk Nano (r20-waveb14), measured 2026-12-29](docs/img/recipe-card-5e1ea29c.png)

<!-- sonde-llm:card:end -->

Serving configuration, multi-stage vLLM Dockerfile, SM120 CUDA extensions, launch scripts and benchmarks for Mistral 5 NemoChonk-Nano-95B-A7B on two NVIDIA RTX 5090 cards.

**Goal.** Run up to 16 concurrent coding agents at 1M context on two RTX 5090s and 64 GB host RAM, balancing model fidelity, throughput and vision support.

- **Model** ([Sources and licences](THIRD_PARTY.md))
  - [abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw) merged with [chleba/breadchonk-nano-95b-lora](https://huggingface.co/chleba/breadchonk-nano-95b-lora) (`41.0 GiB` VRAM + `2.0 GiB` host RAM)
    - Mixed FITQ 2.0 routed experts (`fq2p5`–`fq4`, 3.15 bpw average, dead-neuron masks folded in) and MTP `s125` `fq3` head
    - BreadChonk v3 JEPA rsLoRA merged in FP32 onto all 88 DSA and shared-expert targets via [checkpoint exporter](tools/export_ml5_fitq2.py)
    - Online MXFP8 trunk, Gated DeltaNet and Pixtral vision; bit-exact BF12+CSR `lm_head` (`-191.2 MiB`/GPU); replicated CPU-pinned BF16 `embed_tokens` (CUDA UVA)
- **Engine** ([Docker build](docker/README.md) · [Configuration](docs/CONFIGURATION.md))
  - [vLLM nightly](https://hub.docker.com/r/vllm/vllm-openai) with [Mistral 5 NemoChonk preview](https://github.com/mistral/Mistral5-NemoChonk-Preview) (`TP=2`), extended by [docker/Dockerfile](docker/Dockerfile)
    - Ten zero-spill `sm_120a` CUDA extensions: persistent PDL FITQ 2.0 v3 decode + grouped prefill TC, direct paged 4H FP8 indexer prefill (`+216 MiB`/GPU free VRAM), Packed-K NVFP4 Sparse-MQA with overlapped local AG, fused SM120 GDP prefill, autotuned CUTLASS MXFP8, 16 MiB 2-slot async CE-DMA ping-pong, and 72/72 (100%) fused MXFP8 epilogue direct peer-store
    - Zero-fallback 256-bin distributed radix sampler with delta-hist tail, CUDA Green Context (`144` decode / `128` prefill SMs) and pointer-preserving Level 2 sleep/wake
  - [Launcher](scripts/serve.sh): Mistral native loader, 288-byte NVFP4 sparse-MQA KV cache with FP8 indexer, batch-sharded sampling
- **Window and KV pool** ([Boot audit][boot-r20] · [Gate report][gate-r20])
  - **1,048,576** tokens per request
  - **16** concurrent slots
  - **1,756,794** GPU NVFP4 KV tokens (`1.68×` window, `6.33 GiB`/card)
- **Enabled features** ([All switches](docs/CONFIGURATION.md))
  - Native 3-step MTP speculative decoding (fused graph, fused MoE AR+RMSNorm, cache-only L40 prefill, draft top-k reuse, 65K Tekken-Latin shortlist, bit-exact BF12+CSR verification)
  - Prefix caching with `cached_tokens`, chunked prefill (`3,072` tokens), full multi-turn `reasoning_history=all` (verified N13), and Level 2 sleep/wake (`0.22 s` / `12.0 s`)
  - Pixtral vision up to **256** images per prompt

## Numbers

Measured on 2026-12-29 UTC at stock GPU power limits (`575 W` / `600 W`, GPU 0 `+120 MHz` SM clock offset) using `sonde-llm v0.1.7`'s non-greedy default (`temperature=1.0`, `top_p=0.95`). [Qualify receipt][qualify-r20] · [Gate report][gate-r20] · [Waiver][waiver-r20]

Benchmarks bracket coding-agent throughput between a **floor** (uncached writing and reasoning prompts with mixed prefill and decode) and a **ceiling** (64K cached code prompts).

<p align="center">
  <img src="docs/img/decode.svg?v=ee4ccea4" alt="Decode throughput: aggregate output tok/s at 1, 4, 8 and 16 streams for floor, floor + long context, and cached code" width="49%" />
  <img src="docs/img/prefill.svg?v=dad82be3" alt="Prefill and decode by context depth: appended prefill tok/s (left axis) and single-stream decode tok/s (right axis) from 4K to 1M tokens" width="49%" />
</p>

<details>
<summary>Fresh prompts and cached code full tables (2026-12-29 UTC, T=1.0, top_p=0.95)</summary>

**Floor cells:** ~2,100-token uncached writing/reasoning prompts, 1,024 forced output tokens (`floor-deep@c1` adds a 132K cached prefix; `floor-long@c16` mixes one 528K stream into 16 streams). **Ceiling cells:** ~65K cached code prompts, 2,048 forced output tokens (`T=1.0, top_p=0.95`; earlier `T=0` releases accept more MTP drafts per step). [Qualify receipt][qualify-r20]

| Workload | Streams | Requests | Per-stream p50 (tok/s) | Aggregate decode (tok/s) | Burst (tok/s) | TTFT p50 / p99 (s) | Step (ms) | Tokens per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh prompts | 1 | 12 | 461.5 | 464.8 | 411.2 | 0.28 / 0.33 | 4.34 | 2.05 |
| Fresh prompts | 4 | 40 | 315.3 | 1,309.0 | 1,127.0 | 0.35 / 0.89 | 6.20 | 2.58 |
| Fresh prompts | 8 | 40 | 224.6 | 1,860.2 | 1,524.8 | 0.39 / 1.66 | 8.39 | 2.62 |
| Fresh prompts | 16 | 40 | 169.2 | 2,619.8 | 1,928.7 | 1.02 / 3.21 | 11.84 | 2.86 |
| Deep cached (`132K`) | 1 | 8 | 386.9 | 388.5 | 314.1 | 0.30 / 2.88 | 4.63 | 1.81 |
| Fresh + 1 long stream (`528K`) | 16 | 42 | 145.5 | 2,283.1 | 1,784.9 | 0.67 / 3.12 | 12.03 | 2.52 |
| Cached code (`66K`) | 1 | 1 | 524.4 | 524.4 | 489.6 | 0.28 / 0.28 | 4.53 | 2.39 |
| Cached code (`65K`) | 16 | 16 | 194.9 | 3,113.1 | 2,240.6 | 2.89 / 3.13 | 11.39 | 2.22 |

Step is the engine's median decode step; tokens per step is the mean output tokens per step. Evidence: `receipt=bench/results/20261229T050759Z-nemochonk-r20-waveb14/qualify.json`.

</details>

<details>
<summary>Prefill and decode at depth full table (2026-12-29 UTC, 4K→1M)</summary>

One prompt grown in doubling steps from 4K to 1,034K tokens, each a prefix of the next so each step prefills only the appended suffix, then decodes 256 tokens at one stream (`T=1.0, top_p=0.95`; [method](bench/README.md#what-sonde-llm-qualify-measures)). [Qualify receipt][qualify-r20]

| Prompt tokens | TTFT (s) | Appended tok/s | Decode (tok/s) | Step (ms) | Tokens per step |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,177 | 0.42 | 9,917 | 467.8 | 4.39 | 2.05 |
| 8,334 | 0.42 | 11,365 | 426.2 | 4.40 | 1.87 |
| 16,580 | 0.57 | 15,502 | 451.0 | 4.41 | 1.98 |
| 33,101 | 0.84 | 20,224 | 478.8 | 4.47 | 2.13 |
| 66,123 | 1.52 | 21,777 | 444.5 | 4.53 | 2.00 |
| 131,999 | 2.87 | 23,188 | 395.1 | 4.67 | 1.84 |
| 264,124 | 5.69 | 23,277 | 437.4 | 4.81 | 2.10 |
| 528,155 | 11.81 | 22,364 | 466.0 | 5.09 | 2.35 |
| 1,034,050 | 23.92 | 21,159 | 315.3 | 5.61 | 1.77 |

Appended prefill reaches **23,188 tok/s** at 128K (`+10.3%` over `r17-waveb11`, TTFT `2.87 s`), peaks at **23,277 tok/s** at 256K (`+10.6%`), holds **22,364 tok/s** at 512K (`+10.4%`, TTFT `11.8 s`), and delivers **21,159 tok/s** at 1,034K (`+10.3%`, TTFT `25.9 s → 23.9 s`, `5.61 ms` step).

</details>

### Quality against stock MXFP4

![KL fidelity card: r20-waveb14 against stock MXFP4 across 1,642 prompt-logprob positions](docs/img/kl.png?v=bfcf9e43)

Mean next-token KL divergence (nats, lower is better) and top-1 agreement against stock `mistralai/NemoChonk-Nano-95B-A7B-Preview` MXFP4 on the same Mistral 5 vLLM engine ([method](bench/README.md#quality-and-numerical-invariance-checks)).

| Configuration | Corpus | Mean KL | Top-1 | Code KL (Top-1) | Receipt |
| --- | --- | ---: | ---: | ---: | --- |
| **Served r20-waveb14 (cold)** | Standard (1,642 pos) | **0.0184** | **95.55%** | **0.0103 (97.74%)** | [KL r20][kl-r20] |
| Served r20 after Level 2 sleep/wake | Standard (1,642 pos) | 0.0179 | 95.43% | 0.0100 (97.36%) | [KL post-wake][kl-r20-wake] |
| Served r20 extended / sampled suites | 8,090 / 5,843 pos | 0.0216 / 0.0451 | 94.86% / 93.26% | 0.0081 / 0.0431 | [Extended][kl-r20-ext] · [Sampled][kl-r20-samp] |
| Base FITQ 2.0 3.15 bpw without BreadChonk v3 (r2) | Standard (1,642 pos) | 0.0149 | 95.43% | 0.0076 (97.36%) | [KL base][kl-r2] |
| Rejected probe: online MXFP8 `lm_head` (r6 probe) | Standard (1,642 pos) | 0.0201 | 94.95% | 0.0103 (96.61%) | [KL MXFP8 head][kl-mxfp8-head] |

- **Zero-drift SM120 stack:** cold (`0.0184`) and post-wake (`0.0179`) KL hold `0/923` high-confidence flips (extended `2/4,894`, sampled-v2 `1/3,336`), and cold `c1`/`c16`, `r20-vs-r19` `c16`, and post-wake `c16` numerics all pass `WITHIN_FLOOR` with `pos0` KL `0.000000` (`16/16`; [r20 vs r19][num-r20-r19]).

### Serving checks and probes

- **Long context and vision** ([Gate report][gate-r20] · [Qualify receipt][qualify-r20]): **123 ms** p99 gap across 15 streams beside a 32.8K cold prefill (`12.3 steps/s` beside 62.2K, `0` preemptions, `86.3%` hit rate); 16-image ingest and 33-screenshot history passed
- **Numerics and Level 2 sleep/wake** ([c1/c16][num-r20-c1] · [Post-wake][num-r20-wake]): cold `c1`/`c16`, `r20` vs `r19` `c16`, and post-wake `c16` all pass `WITHIN_FLOOR` (`0.000000` `pos0` KL, `16/16`); sleep `0.22 s` / wake `12.0 s` (verified across `26 GiB`/GPU `0xAB` overwrite)
- **Verification gate** ([Gate report][gate-r20] · [Waiver][waiver-r20]): **84 / 85** strict live checks passed (`0` warn, `0` skip, `N13` `reasoning_history=all` PASS; `1` waived: `live/chat-reverse` hit `max_tokens=1024` reasoning cap); min free VRAM `1,610 / 1,610 MiB`/GPU at 1M (`+216 MiB`/GPU over `r17`, `0` Xids, `39,793 MiB` host RAM free, `0` swap growth)

## Quick start

Requires x86-64 Linux, two RTX 5090s (32 GB each), 64 GB host RAM, CUDA 13 driver, Docker with BuildKit and the NVIDIA Container Toolkit, `huggingface_hub`, PyTorch, NumPy, and `safetensors`. First boot compiles kernels into `CACHE_ROOT`; warm boots start in `~48 s`.

```sh
cp scripts/host.env.example scripts/host.env   # set RAW_FITQ2_DIR, RAW_META_DIR, RAW_LORA_DIR, MODEL_DIR, CACHE_ROOT
. scripts/host.env
scripts/fetch.sh                               # downloads pinned repos and exports merged trunk + fitq2-shards/
docker pull ghcr.io/adrienbrault/nemochonk-nano-95b-a7b-2x-rtx5090@sha256:4ac51a8e330098da11308feecb6dd82bfa5008ae34353d339d1ea38e680f64f1
scripts/serve.sh                               # listens on 127.0.0.1:18022 (no API key)
docker logs -f nemochonk-nano-95b-a7b
```

For source builds (`:2026-12-29-r20-waveb14` / `:latest`) see [docker/README.md](docker/README.md); for checkpoint export, base FITQ 2.0 without BreadChonk v3, or rollbacks see [docs/CHECKPOINT.md](docs/CHECKPOINT.md) and [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

**Multi-turn reasoning history (`reasoning_history=all`) is supported and verified live by `N13`.** Clients can preserve `reasoning_content` across assistant turns via `mistral_common` `ThinkChunk` formatting.

## Changes, configs, and patches applied

Recent milestones, newest first ([Dockerfile](docker/Dockerfile) · [build stages](docker/README.md) · [switches](docs/CONFIGURATION.md) · [full history](docs/HISTORY.md)):

- **`r20-waveb14` (`sha256:4ac51a8e`, 2026-12-29)** ([Qualify][qualify-r20] · [Gate][gate-r20] · [KL][kl-r20] · [r20 vs r19][num-r20-r19])
  - Completes **72/72 (100%)** fused MXFP8 epilogue direct peer-store coverage by adding Aux Slot 1 (`+4 MiB` offset inside the existing `16 MiB` PCIe workspace, `0 B` extra VRAM, `MIN_M=24`) for all 28 MoE `shared_experts.w2 -> wide_norm` calls (hiding PCIe transfer behind `ar_f32_to_bf16_rmsnorm + up_proj`) plus Dynamo-safe `mistral_large5_attn_only_tail` across all 8 attention-only GDN layers (`189` entries, `0` spills)
  - Lifts `floor@c16` to **2,620 tok/s** (`+7.8%` over `r19`, p50 `169.2` `+10.8%`), `floor@c8` to **1,860 tok/s** (`+2.9%`, `8.39 ms` step), `ceiling@c16` to **3,113 tok/s** (`+2.6%`, `11.39 ms` step), and `prefill@32K` to **20.2k** / `128K` **23.2k** / `256K` **23.3k** / `1M` **21.2k** while holding `1,610 MiB`/GPU free VRAM (`+426 MiB` total over `r18`) and `0.0184` cold / `0.0179` post-wake KL
- **`r19-waveb13` (`sha256:bd630623`, 2026-12-29)** ([Qualify][qualify-r19] · [KL][kl-r19]): direct paged 4H FP8 indexer prefill with single-barrier `cp.async` + `ldmatrix.x4` and `L<=2048` bypass (`+216 MiB`/GPU VRAM), Sparse-MQA Packed-K prefill + overlapped local AG, replicated CPU-pinned embedding, direct FP32 FITQ2 → `ar_f32_to_bf16_rmsnorm`, fused MTP MoE AR+RMSNorm, and Track 4 MXFP8 epilogue direct peer-store (40 `o_proj` + 12 dense `w2`)
- **`r18-waveb12` (`sha256:392871ed`, 2026-12-29)** ([Qualify][qualify-r18] · [KL][kl-r18]): persistent 4-stage K-ring + PDL FITQ 2.0 v3 decode (`61` regs), FITQ 2.0 B12 prefill TC (B-decode-before-A-wait + 8-bit `mb_mask`), PTX 9.2 Sparse-MQA direct dequant, fused SM120 GDP `5A`/`5B+` prefill, and 16 MiB 2-slot async CE-DMA ping-pong + fused decode MTP AR+RMSNorm
- **Earlier waves (`r2-fitq2` – `r17-waveb11`, 2026-12-26 – 2026-12-28):** FITQ 2.0 3.15 bpw + BreadChonk v3 baseline through Wave B11 CUTLASS MXFP8 autotuning, async CE-DMA Pair A/B, and `reasoning_history=all` ([r17][qualify-r17] · [r2][qualify-r2]); full wave-by-wave logs in [docs/HISTORY.md](docs/HISTORY.md) and [bench/results](bench/results)

## Progression across served configurations

![r2-fitq2 through r20-waveb14 on two RTX 5090s: per-stream decode, aggregate decode, TTFT, prefill, KV pool and KL progression](docs/img/release-history.svg?v=38a73853)

`r2-fitq2` ran up to `c8`, `r10`–`r12` qualified at `T=0`, and `r13-waveb7` onward use non-greedy `T=1.0, top_p=0.95` with a `4K→1M` prefill ramp. [Wide PNG](docs/img/release-history-wide.png?v=43475b15) · [Wide SVG](docs/img/release-history-wide.svg?v=32d012f7) · [Chart inputs](bench/history-chart.json) · [Serving history](docs/HISTORY.md) · [How to regenerate](bench/README.md#regenerating-charts)

<!-- sonde-llm:progression:start variant=base -->

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **r20-waveb14**<br>`26-12-29` | 464.8 (461.5) | 1,309.0 (315.3) | 1,860.2 (224.6) | 2,619.8 (169.2) | 0.28<br>1.02 | 19.9k | 1.76M | `d4418154` | Track 4B 100% (72/72) MXFP8 epilogue peer-store via Aux Slot 1 + attn-only tail (0 B extra VRAM) |
| **r19-waveb13**<br>`26-12-29` | 510.6 (511.4) | 1,311.9 (329.0) | 1,808.8 (216.8) | 2,431.1 (152.8) | 0.31<br>0.57 | 19.7k | 1.76M | `7ef46f7f` | Direct paged 4H indexer (+216MiB/GPU), Packed-K Sparse-MQA + overlapped AG, Track 4 peer-store |
| **r18-waveb12**<br>`26-12-29` | 507.7 (517.7) | 1,277.9 (295.7) | 1,773.2 (216.2) | 2,355.6 (145.3) | 0.28<br>0.62 | 19.3k | 1.76M | `3f57d041` | Persistent FITQ2 v3 PDL decode, B12 prefill TC, PTX9.2 Sparse-MQA, fused GDP 5A/5B+, 16MiB ping-pong |
| **r17-waveb11**<br>`26-12-28` | 451.4 (426.5) | 1,174.9 (285.8) | 1,570.4 (194.5) | 2,311.3 (142.8) | 0.31<br>0.48 | 18.1k | 1.76M | `903ceca9` | Wave B11: FlashInfer CUTLASS mm_mxfp8 autotuner across all 209 prefill GEMMs incl. QuantizedActivation (-27.0 ms/ch), generalized SM120 v8.b32 MXFP8 W8A16 decode for BM=16/32/64 (zero Split-K), async prefill CE-DMA Pair A & Pair B + uncapped 2-CTA/SM dma2_bf12_unpack + 3x21b packed all_gather_i32 + fused decode routed-MoE AR+RMSNorm, zero-alloc K-parallel 3-stage indexer overflow fixup/merge + 1-wave 128T slab_prune, 1-launch BF16 router+topk (M<=8 & M=33..64), re-balanced 144/128 GreenCtx, reasoning_history=all verified (N13) |
| **r16-waveb10**<br>`26-12-28` | 446.1 (425.2) | 1,153.0 (293.5) | 1,620.3 (204.1) | 2,175.1 (138.5) | 0.30<br>0.58 | 15.6k | 1.76M | `0ec43fbe` | Wave B10: 1-pass streaming fused 4H FP8 indexer+top-2048 prefill (0 out_logits alloc, -209.5 MiB/GPU), SM120 PCIe-IPC & CE-DMA BF12 fused AllReduce + BF16 S=3 wide-residual+RMSNorm+MXFP8 (72/72 sites), 4-CTA/SM FITQ2 v3-TC M>=4 + v2 M=1 + unified chunk=3072, 100% native NVFP4 Sparse-MQA prefill (WS_ROWS=1), v8.b32 MXFP8 small-M & 1-launch BF16 router+topk, GDP NH=3 compact_q prefill |

<details>
<summary>Earlier releases (5)</summary>

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **r15-waveb9**<br>`26-12-27` | 433.3 (414.3) | 1,098.0 (282.1) | 1,549.0 (196.6) | 2,057.1 (129.4) | 0.31<br>1.17 | 14.3k | 1.76M | `4e02af7f` | Wave B9+: bit-exact SM120 BF12+CSR lm_head (-191 MiB/GPU), zero-SM CE-DMA BF12-wire AllReduce (32.4 GB/s), native SM120 NVFP4 Sparse-MQA CUDA (0 DtoH syncs), 3-CTA/SM FITQ2 prefill TC + chunk=3072 + Green-96/128, MXFP8 M<=4 reg-direct GEMV, delta-hist tail sampler |
| **r14-waveb8**<br>`26-12-27` | 423.1 (421.3) | 962.5 (240.7) | 1,422.5 (182.8) | 1,919.5 (115.3) | 0.33<br>0.78 | 12.7k | 1.76M | `17379a32` | Wave B8: zero-fallback distributed radix top-p sampler, transpose-free SM120 MXFP8 W8A16 TC, TP=2 sharded sparse indexer via PCIe IPC all_gather_i32, MTP draft steps 1-2 top-k reuse, fused SM120 GDP prefill + odd-row chunk_o, Green-112/128 |
| **r13-waveb7**<br>`26-12-27` | 423.3 (421.2) | 998.4 (255.1) | 1,389.6 (171.3) | 1,859.6 (112.9) | 0.34<br>0.86 | 11.2k | 1.76M | `b119e347` | Wave B7.1 (non-greedy T=1.0, top_p=0.95): persistent work-balanced SM120 4H FP8 MQA indexer, hybrid Split-K/streaming per-row top-k (raw cudaMalloc ws + self-reset arrived[]), MXFP8 N>=256 guard, ptxas cutlass FITQ2 prefill TC, coalesced 256-word grammar, eager prefill Green-144, GDN MAX_GEMV_BATCH=4, MTP HBM embed reuse, NVFP4 min_subchunk=512 |
| *Workload changed between the rows above and below (floor\_deep, generator, prefill.depths, request.temperature, request.top\_p): not comparable* |  |  |  |  |  |  |  |  |  |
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
| Host and memory | <ul><li>AMD Ryzen 7 9800X3D, 64 GB DDR5 (`61,824 MiB` visible)</li><li>`~2.0 GiB` pinned host memory for BF16 `embed_tokens` (CUDA UVA), leaving `39,793 MiB` (`38.9 GiB`) available after the 1M qualify ramp</li></ul> |

## Method, caveats and repository map

- **Method:** `## Numbers` comes from the 2026-12-29 `05:07 UTC` `r20-waveb14` qualify boot (`84/85` strict gate PASS, `1` waived: `live/chat-reverse`, `T=1.0, top_p=0.95`; [receipt][qualify-r20] · [waiver][waiver-r20]) and same-boot KL checks against stock MXFP4 ([KL][kl-r20] · [Benchmark docs](bench/README.md))
- **GDN non-determinism:** Mistral 5 Gated DeltaNet kernels are not batch-invariant across concurrent shapes; cold `c1`/`c16`, `r20` vs `r19` `c16`, and post-wake `c16` numerics all stay inside the 3-run `c16` repeat floor (`pos0` KL `0.000000`, `16/16`; [c1/c16][num-r20-c1] · [post-wake][num-r20-wake] · [r20 vs r19][num-r20-r19])
- **Reasoning history and sleep security:** multi-turn `reasoning_history=all` is verified live by `N13`; `scripts/serve.sh` binds `127.0.0.1:18022` with `VLLM_SERVER_DEV_MODE=1` for `/sleep` and `/wake_up` — keep it loopback-only
- **Repository map**
  - **Build and config:** [Docker & SM120 kernels](docker/README.md) · [Launcher & profile](scripts) · [Checkpoint exporter](tools/export_ml5_fitq2.py) · [Switches & rollback](docs/CONFIGURATION.md) · [Checkpoint guide](docs/CHECKPOINT.md)
  - **Benchmarks and history:** [Serving history](docs/HISTORY.md) · [Benchmark docs & receipts](bench/README.md) · [Third-party licences](THIRD_PARTY.md)

Original work in this repository uses the [MIT licence](LICENSE). Third-party components and model weights keep their respective licences in [THIRD_PARTY.md](THIRD_PARTY.md).

[boot-r20]: bench/results/20261229T050759Z-nemochonk-r20-waveb14/boot-audit.json
[qualify-r20]: bench/results/20261229T050759Z-nemochonk-r20-waveb14/qualify.json
[gate-r20]: bench/results/20261229T050759Z-nemochonk-r20-waveb14/gate.json
[waiver-r20]: bench/results/20261229T050759Z-nemochonk-r20-waveb14/qualify.waivers.json
[kl-r20]: bench/results/20261229T050759Z-nemochonk-r20-waveb14/kl.json
[kl-r20-wake]: bench/results/20261229T050759Z-nemochonk-r20-waveb14/kl-postwake.json
[kl-r20-ext]: bench/results/20261229T050759Z-nemochonk-r20-waveb14/kl-extended-v013.json
[kl-r20-samp]: bench/results/20261229T050759Z-nemochonk-r20-waveb14/kl-sampled-v2.json
[num-r20-c1]: bench/results/20261229T050759Z-nemochonk-r20-waveb14/numerics-c1-vs-calibrated-c16.json
[num-r20-wake]: bench/results/20261229T050759Z-nemochonk-r20-waveb14/numerics-postwake-vs-cold.json
[num-r20-r19]: bench/results/20261229T050759Z-nemochonk-r20-waveb14/numerics-r20-vs-r19-c16.json
[qualify-r19]: bench/results/20261229T041801Z-nemochonk-r19-waveb13/qualify.json
[kl-r19]: bench/results/20261229T041801Z-nemochonk-r19-waveb13/kl.json
[qualify-r18]: bench/results/20261229T023142Z-nemochonk-r18-waveb12/qualify.json
[kl-r18]: bench/results/20261229T023142Z-nemochonk-r18-waveb12/kl.json
[qualify-r17]: bench/results/20261228T093614Z-nemochonk-r17-waveb11/qualify.json
[qualify-r2]: bench/results/20261226T223643Z-nemochonk-r2-fitq2/qualify.json
[kl-r2]: bench/results/20261226T223643Z-nemochonk-r2-fitq2/kl.json
[kl-mxfp8-head]: bench/results/20261227-nemochonk-kl-probes/kl-mxfp8-lmhead-vs-mxfp4.json
