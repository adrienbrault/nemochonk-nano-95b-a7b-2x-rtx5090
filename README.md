# Mistral 5 NemoChonk-Nano-95B-A7B on two RTX 5090s

<!-- sonde-llm:card:start variant=base -->

![Recipe card: Mistral 5 NemoChonk Nano (r14-waveb8), measured 2026-12-27](docs/img/recipe-card-f3c71fdd.png)

<!-- sonde-llm:card:end -->

Serving configuration, multi-stage vLLM Dockerfile, SM120 CUDA extensions, launch scripts and raw measurements for Mistral 5 NemoChonk-Nano-95B-A7B on two NVIDIA RTX 5090 cards.

**Goal.** Run up to 16 concurrent coding agents at 1M context on two RTX 5090s and 64 GB host RAM, balancing model fidelity, throughput and vision support.

- **Model** ([Sources and licences](THIRD_PARTY.md))
  - [abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw) merged with [chleba/breadchonk-nano-95b-lora](https://huggingface.co/chleba/breadchonk-nano-95b-lora) (41.0 GiB VRAM + 2.0 GiB host RAM)
    - Canonical mixed FITQ 2.0 routed experts (`fq2p5`/`fq3`/`fq3p5`/`fq4`, 3.15 bpw average) with dead-neuron output masks folded in and MTP `s125` `fq3` head
    - BreadChonk v3 JEPA rsLoRA merged in FP32 onto all 88 DSA and shared-expert targets via [tools/export_ml5_fitq2.py](tools/export_ml5_fitq2.py)
    - Online MXFP8 on dense trunk, Gated DeltaNet projections and Pixtral vision encoder; **100% bit-exact lossless BF12+CSR target `lm_head`** (`-191.2 MiB`/GPU, `1.35–1.41×` faster vs cuBLAS); BF16 `embed_tokens` in pinned host RAM over CUDA UVA
- **Engine** ([Docker build](docker/README.md) · [Configuration](docs/CONFIGURATION.md))
  - [vLLM nightly](https://hub.docker.com/r/vllm/vllm-openai) with [Mistral 5 NemoChonk preview](https://github.com/mistral/Mistral5-NemoChonk-Preview) (TP=2), extended by [docker/Dockerfile](docker/Dockerfile)
    - Nine `sm_120a` CUDA extensions (0 register spills): lossless BF12+CSR `lm_head` (`-191.2 MiB`/GPU), native NVFP4 Sparse-MQA (0 DtoH syncs), Copy-Engine PCIe DMA + BF12-wire AllReduce (`32.4 GB/s`) + distributed radix `top_p`/`min_p`/`top_k` sampler w/ delta-hist tail, 3-CTA/SM FITQ 2.0 prefill TC + v3 decode TC, transpose-free MXFP8 TC w/ `M<=4` reg-direct GEMV, fused BF16 router+topk, TP=2 sharded 4H FP8 MQA indexer, hybrid per-row top-k, and fused GDP prefill
    - Odd-row `chunk_fwd_kernel_o_odd` + eager `gate_out` skip, MTP L40 atomic cache-only prefill + HBM embed reuse + draft steps 1–2 top-k reuse, rebalanced CUDA Green Context (`128` SMs decode / `96` SMs eager prefill), GDN `MAX_GEMV_BATCH=4`, prefill MoE overlap, and fail-closed pointer-preserving Level 2 sleep/wake (proven under 26 GiB/GPU VRAM overwrite)
  - [Launcher](scripts/serve.sh): Mistral native tokenizer/config loader, 288-byte NVFP4 sparse-MQA KV cache with FP8 indexer, batch-sharded sampling
- **Window and KV pool** ([Boot audit][boot-r15] · [Gate report][gate-r15])
  - **1,048,576** tokens per request
  - **16** concurrent slots
  - **1,756,794** NVFP4 KV tokens on GPU (1.68× window, 6.33 GiB per card)
- **Enabled features** ([All switches](docs/CONFIGURATION.md))
  - Native 3-step MTP speculative decoding with fused graph, cache-only L40 prefill, draft steps 1–2 top-k reuse, 65K Tekken-Latin MXFP8 draft shortlist, and lossless BF12+CSR target verification
  - Prefix caching with `cached_tokens` in usage, chunked prefill (3,072 tokens), and Level 2 sleep/wake (`0.25 s` sleep / `9.1 s` wake)
  - Pixtral vision up to **256** images per prompt

## Numbers

Measured on 2026-12-27 UTC at stock GPU power limits (`575 W` / `600 W`, GPU 0 `+120 MHz` SM clock offset) using `sonde-llm v0.1.2`'s non-greedy default (`temperature=1.0`, `top_p=0.95`). [Qualify receipt][qualify-r15] · [Gate report][gate-r15] · [Waivers][waiver-r15]

Benchmarks bracket coding-agent throughput between a **floor** (uncached writing and reasoning prompts with mixed prefill and decode) and a **ceiling** (64K cached code prompts).

<p align="center">
  <img src="docs/img/decode.svg" alt="Decode throughput: aggregate output tok/s at 1, 4, 8 and 16 streams for floor, floor + long context, and cached code" width="49%" />
  <img src="docs/img/prefill.svg" alt="Prefill and decode by context depth: appended prefill tok/s (left axis) and single-stream decode tok/s (right axis) from 4K to 1M tokens" width="49%" />
</p>

<details>
<summary>Fresh prompts and cached code full tables (2026-12-27 UTC, T=1.0, top_p=0.95)</summary>

**Fresh prompts (floor cells):** ~2,100-token uncached writing and reasoning prompts, 1,024 forced output tokens (`floor-deep@c1` adds a 131K cached prefix; `floor-long@c16` mixes one cached 524K stream into the 16 concurrent streams). **Cached code (ceiling cells):** ~64K cached code prompts per stream, 2,048 forced output tokens. All cells run at `temperature=1.0, top_p=0.95` (earlier releases in the progression table ran at `T=0`, which accepts more MTP drafts per step). [Qualify receipt][qualify-r15]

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

Step is the engine's median decode step; tokens per step is the mean number of output tokens per step. Evidence: `receipt=bench/results/20261227T213952Z-nemochonk-r15-waveb9/qualify.json`.

</details>

<details>
<summary>Prefill and decode at depth full table (2026-12-27 UTC, 4K→1M)</summary>

One prompt grown in doubling steps from 4K to 1,003K tokens, each a prefix of the next so each step prefills only the appended suffix; each step then decodes 256 tokens at one stream (`temperature=1.0, top_p=0.95`; [method](bench/README.md#what-sonde-llm-qualify-measures)). [Qualify receipt][qualify-r15]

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

Appended prefill reaches **17,011 tok/s** at 128K (`+18.8%` over `r14-waveb8`), holds **16,500 tok/s** at 256K (`+18.1%`), **14,727 tok/s** at 512K (`+15.9%`, TTFT `20.7 s → 17.9 s`), and **11,857 tok/s** at 1,003K (`+14.0%`, TTFT `48.5 s → 42.5 s`, `6.04 ms` decode step).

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

- **Trade-off**: replacing raw BF16 `lm_head` with 100% bit-exact BF12+CSR saves `382.4 MiB` total VRAM (`191.2 MiB`/GPU) and speeds up `lm_head` `1.35–1.41×` while matching BF16 fidelity (`0.0181` vs `0.0180` nats, lower `max_kl` `0.3240` vs `0.4729`, `0/923` high-confidence flips; [KL r15][kl-r15]), whereas online MXFP8 `lm_head` regresses KL to `0.0201` ([KL MXFP8 head][kl-mxfp8-head]). Post-wake KL holds `0.0182` (`code 0.0092`, `0/923` high-confidence flips; [KL post-wake][kl-r15-wake]).

### Serving checks and probes

- **Long context and prefill contention** ([Gate report][gate-r15])
  - **160 ms** p99 (160 ms max) inter-token gap across 15 decode streams during a 33.3K cold prefill (2.1 s); 1 decode stream held `10.0 steps/s` beside a 60.8K cold prefill (3.6 s; `217.6 steps/s` uncontended, ratio `0.05×` above the `0.04` floor)
  - 0 preemptions across the full gate and qualify ramp; warm-turn prefix cache hit rate `85.9%`
- **Vision** ([Qualify receipt][qualify-r15] · [Gate report][gate-r15])
  - `16 × 1280×800` screenshots ingested in **4.35 s** cold TTFT (`272 ms/img`) and **1.70 s** warm TTFT (`106 ms/img`, `21,824` of `22,041` tokens cached); 33-screenshot conversation history answered cleanly
- **Batch-shape numerics and Level 2 sleep/wake** ([Numerics c1/c16][num-r15-c1] · [Numerics post-wake][num-r15-wake])
  - Both cold `c1` vs calibrated 3-run `c16` (`mean_kl 0.0059–0.0075`, `96.1–97.7%` top-1) and post-wake `c16` vs cold `c16` (`mean_kl 0.0052–0.0091`, `95.6–97.0%` top-1) pass `WITHIN_FLOOR`, with **0.000000 nats** `pos0` prefill KL across all `16/16` streams; Level 2 sleep takes `0.25 s` and wakes in `9.1 s` (also verified across a 26 GiB/GPU `0xAB` VRAM overwrite)
- **Verification gate** ([Gate report][gate-r15] · [Waivers][waiver-r15])
  - **83 / 84** live checks passed (`0` warn, `1` skip for `reasoning_history=none`, `1` waived): `live/prefix-append` and the new `N12` sampling-sanity probe (`T=0`, `T=1.0`, `seed=42`) both pass with zero waivers; only `live/chat-reverse` (known greedy GDN oscillation on BPE letter reversal) is waived. Lowest free VRAM across 84 samples during the 1M deep prefill was **`1,342 MiB` / `1,344 MiB`** per GPU (`0` Xids, `44,088 MiB` host RAM available, `0` swap growth)

## Quick start

Requires x86-64 Linux, two RTX 5090s (32 GB each), 64 GB host RAM, CUDA 13 driver, Docker with BuildKit and the NVIDIA Container Toolkit, `huggingface_hub`, PyTorch, NumPy, and `safetensors`. First boot compiles kernels into `CACHE_ROOT`; warm boots start in `~48 s`.

```sh
cp scripts/host.env.example scripts/host.env   # set RAW_FITQ2_DIR, RAW_META_DIR, RAW_LORA_DIR, MODEL_DIR, CACHE_ROOT
. scripts/host.env
scripts/fetch.sh                               # downloads pinned repos and exports merged trunk + fitq2-shards/
docker pull ghcr.io/adrienbrault/nemochonk-nano-95b-a7b-2x-rtx5090@sha256:4f6c42e8f9578ccb504c2a81056f232a85094fa5a268653b6d3bb3e6b9ffb1bc
scripts/serve.sh                               # listens on 127.0.0.1:18022 (no API key)
docker logs -f nemochonk-nano-95b-a7b
```

To build the image from source instead of pulling the pinned GHCR digest (`:2026-12-27-r15-waveb9` / `:latest`), see [docker/README.md](docker/README.md); to resume an export or serve base FITQ 2.0 without BreadChonk v3, see [docs/CHECKPOINT.md](docs/CHECKPOINT.md).

**Agent clients must drop prior-turn `reasoning_content` across turns (`reasoning_history=none`).** Upstream Mistral 5 NemoChonk-Nano Preview loops on verbatim reasoning history past 200K context (Mistral HF issue #68).

## Changes, configs, and patches applied

Layered on top of `vllm/vllm-openai` nightly (`f8d35134`) + `mistral/Mistral5-NemoChonk-Preview` (`16916ca8d`), newest first ([Dockerfile](docker/Dockerfile) · [launcher](scripts/serve.sh) · [all switches](docs/CONFIGURATION.md)):

- **r15-waveb9 — Wave B9+ audited: lossless SM120 BF12+CSR `lm_head`, zero-SM Copy-Engine PCIe DMA + BF12-wire AllReduce, native SM120 NVFP4 Sparse-MQA CUDA, 3-CTA/SM FITQ2 prefill TC + `chunk=3072` + Green-96/128, MXFP8 `M<=4` reg-direct GEMV, delta-hist tail sampler** ([Qualify][qualify-r15] · [Gate][gate-r15] · [KL][kl-r15])
  - Adds bit-exact lossless SM120 BF12+CSR `lm_head` (`-191.2 MiB`/GPU, `1.35–1.41×` vs cuBLAS, pointer-preserving L2 wake), zero-SM Copy-Engine PCIe DMA + BF12-wire AllReduce (`32.4 GB/s` effective, auto-blocks `26/48/64`, min `49,152`), native NVFP4 Sparse-MQA CUDA (eliminates Triton compaction and all 21 DtoH syncs), 3-CTA/SM 4-tile prefetch FITQ 2.0 prefill TC w/ 16-CTA routing, MXFP8 `M<=4` reg-direct GEMV, delta-hist tail sampler, and `chunk=3072` / Green-96/128 (9 extensions, `0/0/0` spills)
  - Sweeps every decode concurrency and prefill depth over `r14-waveb8`: `floor@c4` **+14.1%** (`1,098`, p50 `282`), `c8` **+8.9%** (`1,549`), `c16` **+7.2%** (`2,057`, p50 `129`, step `13.90 ms` `-10.1%`), `floor-deep@c1` **+8.3%** (`332`), `floor-long@c16` **+5.2%** (`1,901`), `ceiling@c16` **+8.5%** (`2,628`, p50 `163`), and prefill `64K` `16.6k` (`+16.4%`), `128K` `17.0k` (**+18.8%**), `512K` `14.7k` (`+15.9%`), **1M `11.9k` (`+14.0%`, TTFT `42.5 s`)**, cutting L2 wake to `9.1 s` at `0.0181` KL and `1,342 MiB`/GPU free

- **r14-waveb8 — Wave B8 audited: zero-fallback distributed radix `top_p` sampler, transpose-free SM120 MXFP8 W8A16 TC, TP=2 sharded sparse indexer via PCIe IPC `all_gather_i32`, MTP draft top-k reuse, fused SM120 GDP prefill + odd-row `chunk_fwd_o`, Green-112/128** ([Qualify][qualify-r14] · [Gate][gate-r14] · [KL][kl-r14])
  - Fixes `any_explicit_seed()` detection in batch-sharded stochastic sampling and adds TP-identical `all_unseeded` PRNG + zero-fallback zero-D2H-sync bit-exact 256-bin distributed radix `top_p`/`min_p`/`top_k` + MTP rejection (`_flan_pcie_tp2_bulk_C`), eliminating full-vocab `all_to_all` and stock grammar/rejection on non-greedy `T=1.0, top_p=0.95` decode
  - Upgrades `_flan_mxfp8_smallm_C` with transpose-free W8A16 TC weight loading (0 `SHFL`/`PRMT`, 4× fewer SMEM loads via 0-bank-conflict `LDS.128`, halved scales), adds TP=2 query-sharded sparse indexer + top-k over 1-shot/4-subslot pipelined `all_gather_i32` (`39.6–49.9 GB/s` bi-dir), enables MTP draft steps 1–2 top-k reuse, adds fused SM120 GDP prefill (`_flan_gdp_prefill_C`) + skip-even-row `chunk_fwd_kernel_o_odd` + eager `gate_out` skip, and rebalances Green Context SM splits (`128` decode / `112` eager prefill; all 7 SM120 extensions `0/0/0` spills)
  - Sweeps all nine prefill ramp points over `r13-waveb7` (`32K` `+8.8%` to `13,984`, `128K` `+12.2%` to `14,321`, `256K` `+15.0%` to `13,975`, `512K` `+18.8%` to `12,711`, and **1M `+35.9%`** `7,652 → 10,398 tok/s`, TTFT `65.7 s → 48.5 s`, 1M step `6.38 ms`) while lifting `ceiling@c1` `+24.6%` (`481.8`), `ceiling@c16` `+5.3%` (`2,421`, step `14.51 ms`), and `floor@c16` `+3.2%` (`1,919`, TTFT `-10.1%`), improving KL to `0.0180` (`code 0.0094`) and min free VRAM to `1,364 MiB`/GPU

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

The chart follows every qualify measurement from the initial FITQ 2.0 baseline (`r2-fitq2`, 2026-12-26) through `r15-waveb9` (2026-12-27). [r2 baseline][qualify-r2] · [r10 Wave B5][qualify-r10] · [r10 per-row][qualify-r10-perrow] · [r11 Wave B5][qualify-r11] · [r12 Wave B6][qualify-r12] · [r13 Wave B7][qualify-r13] · [r14 Wave B8][qualify-r14] · [r15 served][qualify-r15] · [Chart inputs](bench/history-chart.json)

<p align="center">
  <img src="docs/img/release-history.svg" width="900" alt="r2-fitq2 through r15-waveb9 on two RTX 5090s: per-stream decode, aggregate decode, TTFT, prefill, KV pool and KL progression." />
</p>

[Wide PNG](docs/img/release-history-wide.png) · [Wide SVG](docs/img/release-history-wide.svg) · [How to regenerate](bench/README.md#regenerating-charts)

Newest first. `r2-fitq2` ran up to `c8`, `r10` through `r12` qualified at `T=0`, and `r13-waveb7` onward qualified under `sonde-llm`'s non-greedy default (`T=1.0, top_p=0.95`) with a `4K→1M` prefill ramp.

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
| GPUs | <ul><li>Two NVIDIA RTX 5090 (`32,607 MiB` GDDR7 each), PCIe Gen5 x8/x8, **PCIe P2P enabled**, no NVLink</li><li>Stock power limits (`575 W` and `600 W`, GPU 0 `+120 MHz` SM clock offset); power draw not logged</li></ul> |
| Host and memory | <ul><li>AMD Ryzen 7 9800X3D, 64 GB DDR5 (`61,824 MiB` visible)</li><li>`~2.0 GiB` pinned host memory for BF16 `embed_tokens` (CUDA UVA), leaving `44,088 MiB` (`43.1 GiB`) available after the 1M qualify ramp</li></ul> |

## Method, caveats and repository map

- **Method** ([Benchmark docs](bench/README.md))
  - `## Numbers` comes from the 2026-12-27 `21:39 UTC` qualify boot of `r15-waveb9` (`83/84` strict gate, 1 waived, `temperature=1.0, top_p=0.95`; [receipt][qualify-r15]) and the same-boot 1,642-position KL pass against stock MXFP4 ([KL receipt][kl-r15]).
- **GDN non-determinism**
  - Mistral 5 Gated DeltaNet kernels are not batch-invariant across concurrent batch shapes; identical greedy prompts can fork at near-ties. Both cold `c1` vs `c16` and post-wake `c16` vs cold `c16` numerics stay inside the empirical 3-run `c16` repeat floor (`pos0` prefill KL `0.000000`, `16/16`; [Numerics c1/c16][num-r15-c1] · [Numerics post-wake][num-r15-wake]).
- **Waived gate probe**
  - Only `live/chat-reverse` is waived: greedy GDN near-ties cause BPE letter reversal (`ELEPHANT -> TNAHPELE`) to oscillate near the 1024-token reasoning cap ([Waivers][waiver-r15]). `live/prefix-append` and `live/sampling-sanity` both pass in `sonde-llm v0.1.2`.
- **Reasoning history and Level 2 sleep security**
  - Clients must omit prior-turn `reasoning_content` to avoid upstream >200K context loops (Mistral HF issue #68). `scripts/serve.sh` binds `127.0.0.1:18022` with `VLLM_SERVER_DEV_MODE=1` for `/sleep` and `/wake_up`; keep that port loopback-only and never expose it directly to untrusted networks.
- **Repository map**
  - **Build and config:** [Docker & SM120 kernels](docker/README.md) · [Launcher & profile](scripts) · [Checkpoint exporter](tools/export_ml5_fitq2.py) · [Switches & rollback](docs/CONFIGURATION.md) · [Checkpoint guide](docs/CHECKPOINT.md)
  - **Benchmarks and licences:** [Benchmark docs & receipts](bench/README.md) · [Third-party licences](THIRD_PARTY.md)

Original work in this repository uses the [MIT licence](LICENSE). Third-party components and model weights keep their respective licences in [THIRD_PARTY.md](THIRD_PARTY.md).

[boot-r15]: bench/results/20261227T213952Z-nemochonk-r15-waveb9/boot-audit.json
[qualify-r15]: bench/results/20261227T213952Z-nemochonk-r15-waveb9/qualify.json
[gate-r15]: bench/results/20261227T213952Z-nemochonk-r15-waveb9/gate.json
[waiver-r15]: bench/results/20261227T213952Z-nemochonk-r15-waveb9/qualify.waivers.json
[kl-r15]: bench/results/20261227T213952Z-nemochonk-r15-waveb9/kl.json
[kl-r15-wake]: bench/results/20261227T213952Z-nemochonk-r15-waveb9/kl-postwake.json
[num-r15-c1]: bench/results/20261227T213952Z-nemochonk-r15-waveb9/numerics-c1-vs-calibrated-c16.json
[num-r15-wake]: bench/results/20261227T213952Z-nemochonk-r15-waveb9/numerics-postwake-vs-cold.json
[boot-r14]: bench/results/20261227T180735Z-nemochonk-r14-waveb8/boot-audit.json
[qualify-r14]: bench/results/20261227T180735Z-nemochonk-r14-waveb8/qualify.json
[gate-r14]: bench/results/20261227T180735Z-nemochonk-r14-waveb8/gate.json
[waiver-r14]: bench/results/20261227T180735Z-nemochonk-r14-waveb8/qualify.waivers.json
[publish-r14]: bench/results/20261227T180735Z-nemochonk-r14-waveb8/publish.json
[kl-r14]: bench/results/20261227T180735Z-nemochonk-r14-waveb8/kl.json
[kl-r14-wake]: bench/results/20261227T180735Z-nemochonk-r14-waveb8/kl-postwake.json
[num-c1-c16]: bench/results/20261227T180735Z-nemochonk-r14-waveb8/numerics-c1-vs-calibrated-c16.json
[num-postwake]: bench/results/20261227T180735Z-nemochonk-r14-waveb8/numerics-postwake-vs-cold.json
[boot-r13]: bench/results/20261227T160105Z-nemochonk-r13-waveb7/boot-audit.json
[qualify-r13]: bench/results/20261227T160105Z-nemochonk-r13-waveb7/qualify.json
[gate-r13]: bench/results/20261227T160105Z-nemochonk-r13-waveb7/gate.json
[waiver-r13]: bench/results/20261227T160105Z-nemochonk-r13-waveb7/qualify.waivers.json
[publish-r13]: bench/results/20261227T160105Z-nemochonk-r13-waveb7/publish.json
[kl-r13]: bench/results/20261227T160105Z-nemochonk-r13-waveb7/kl.json
[kl-r13-wake]: bench/results/20261227T160105Z-nemochonk-r13-waveb7/kl-postwake.json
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
