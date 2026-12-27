# Mistral 5 NemoChonk-Nano-95B-A7B on two RTX 5090s

<!-- sonde-llm:card:start variant=base -->

![Recipe card: Mistral 5 NemoChonk Nano (r11-waveb5), measured 2026-12-27](docs/img/recipe-card-e9f037ba.png)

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
    - Four `sm_120a` CUDA extensions (88 kernels, 0 register spills): persistent swap-AB FITQ 2.0 v3 decode TC + grouped TC prefill, lossless small-M W8A16 MXFP8 TC, fused BF16 router+topk, and TP=2 PCIe Gen5 bidirectional bulk IPC collectives with fused distributed top-64 stochastic MTP sampling
    - Local-shard grammar bitmask, per-row sparse-indexer top-k, CUDA Green Context (144 SMs), prefill MoE overlap, fused 3-step MTP CUDA graph with 65K Tekken-Latin draft shortlist, and pointer-preserving Level 2 sleep/wake
  - [Launcher](scripts/serve.sh): Mistral native tokenizer/config loader, 288-byte NVFP4 sparse-MQA KV cache with FP8 indexer, batch-sharded sampling
- **Window and KV pool** ([Boot audit][boot-r11] · [Gate report][gate-r11])
  - **1,048,576** tokens per request
  - **16** concurrent slots
  - **1,756,794** NVFP4 KV tokens on GPU (1.68× window, 6.33 GiB per card)
- **Enabled features** ([All switches](docs/CONFIGURATION.md))
  - Native 3-step MTP speculative decoding with 65K Tekken-Latin MXFP8 draft shortlist and lossless BF16 target verification
  - Prefix caching with `cached_tokens` in usage, chunked prefill (2,048 tokens), and Level 2 sleep/wake
  - Pixtral vision up to **256** images per prompt

## Numbers

Measured on 2026-12-27 UTC at stock GPU power limits (`575 W` / `600 W`, GPU 0 `+120 MHz` SM clock offset, `T=0`). [Qualify receipt][qualify-r11] · [Gate report][gate-r11] · [Waiver][waiver-r11]

Benchmarks bracket coding-agent throughput between a **floor** (uncached writing and reasoning prompts with mixed prefill and decode) and a **ceiling** (66K cached code prompts).

<p align="center">
  <img src="docs/img/decode.svg" alt="Decode throughput: aggregate output tok/s at 1, 4, 8 and 16 streams for floor, floor + long context, and cached code" width="49%" />
  <img src="docs/img/prefill.svg" alt="Prefill and decode by context depth: appended prefill tok/s (left axis) and single-stream decode tok/s (right axis) from 32K to 508K tokens" width="49%" />
</p>

<details>
<summary>Fresh prompts and cached code full tables (2026-12-27 UTC)</summary>

**Fresh prompts (floor cells):** ~2,100-token uncached writing and reasoning prompts, 1,024 forced output tokens (`floor-long@c16` mixes one cached 520K stream into the 16 concurrent streams). **Cached code (ceiling cells):** ~66K cached code prompts per stream, 2,048 forced output tokens. Both run at temperature 0. [Qualify receipt][qualify-r11]

| Workload | Streams | Requests | Per-stream p50 (tok/s) | Aggregate decode (tok/s) | Burst (tok/s) | TTFT p50 / p99 (s) | Step (ms) | Tokens per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh prompts | 1 | 12 | 479.0 | 466.8 | 403.9 | 0.34 / 0.36 | 5.07 | 2.39 |
| Fresh prompts | 4 | 40 | 284.0 | 1,152.4 | 993.3 | 0.38 / 1.08 | 7.39 | 2.64 |
| Fresh prompts | 8 | 40 | 210.4 | 1,571.6 | 1,328.1 | 0.40 / 1.98 | 10.47 | 2.87 |
| Fresh prompts | 16 | 40 | 137.7 | 2,187.8 | 1,683.6 | 0.66 / 3.68 | 14.03 | 2.75 |
| Fresh + 1 long stream (`520K`) | 16 | 43 | 126.3 | 2,043.0 | 1,604.6 | 0.69 / 3.65 | 15.16 | 2.85 |
| Cached code (`66K`) | 1 | 1 | 452.9 | 452.9 | 426.8 | 0.28 / 0.28 | 5.30 | 2.40 |
| Cached code (`66K`) | 16 | 16 | 162.4 | 2,634.9 | 1,895.9 | 2.77 / 3.15 | 16.23 | 2.58 |

Step is the engine's median decode step; tokens per step is the mean number of output tokens per step. Evidence: `receipt=bench/results/20261227T051122Z-nemochonk-r11-waveb5/qualify.json`.

</details>

<details>
<summary>Prefill and decode at depth full table (2026-12-27 UTC)</summary>

One prompt grown in doubling steps from 32K to 508K tokens, each a prefix of the next so each step prefills only the appended suffix; each step then decodes 256 tokens at one stream ([method](bench/README.md#what-sonde-llm-qualify-measures)). [Qualify receipt][qualify-r11]

| Prompt tokens | TTFT (s) | Appended tok/s | Decode (tok/s) | Step (ms) | Tokens per step |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32,482 | 2.54 | 12,809 | 297.6 | 5.28 | 1.57 |
| 64,957 | 2.96 | 11,003 | 374.5 | 5.38 | 2.00 |
| 129,876 | 6.51 | 9,999 | 391.6 | 5.47 | 2.13 |
| 259,898 | 16.28 | 8,010 | 317.5 | 5.71 | 1.80 |
| 507,621 | 40.34 | 6,144 | 361.2 | 6.18 | 2.21 |

Appended prefill holds `6,144–12,809 tok/s` from 32K to 508K context (+42–94% over the initial FITQ 2.0 baseline) with single-stream decode steps at `5.28–6.18 ms`.

</details>

### Quality against stock MXFP4

Mean next-token KL divergence (nats, lower is better) and top-1 agreement across 1,642 prompt-logprob positions against stock `mistralai/NemoChonk-Nano-95B-A7B-Preview` MXFP4 on the same Mistral 5 vLLM engine ([method](bench/README.md#quality-and-numerical-invariance-checks)).

| Configuration | Mean KL | Top-1 | Code KL (Top-1) | KV pool | Receipt |
| --- | ---: | ---: | ---: | ---: | --- |
| **Served FITQ 2.0 + BreadChonk v3 + BF16 lm\_head (r11, cold)** | **0.0182** | **95.25%** | **0.0099 (97.74%)** | **1.76M** | [KL r11][kl-r11] |
| Served r11 after Level 2 sleep/wake cycle | 0.0182 | 95.37% | 0.0097 (97.55%) | 1.76M | [KL post-wake][kl-r11-wake] |
| Base FITQ 2.0 3.15 bpw without BreadChonk v3 (r2) | 0.0149 | 95.43% | 0.0076 (97.36%) | 1.87M | [KL base][kl-r2] |
| Rejected probe: online MXFP8 `lm_head` (r6 probe) | 0.0201 | 94.95% | 0.0103 (96.61%) | 1.76M | [KL MXFP8 head][kl-mxfp8-head] |

- **Trade-off**: keeping the target `lm_head` in BF16 instead of online MXFP8 saves `+0.0019` nats KL (`0.0182` vs `0.0201`; [KL MXFP8 head][kl-mxfp8-head]) while retaining a `1.76M`-token KV pool; BreadChonk v3 adds `+0.0033` nats against base MXFP4 as expected from its JEPA rsLoRA update, and a Level 2 sleep/wake cycle changes KL by `0.0000` nats (`0.018207` vs `0.018214`; [KL post-wake][kl-r11-wake]).

### Serving checks and probes

- **Long context and prefill contention** ([Gate report][gate-r11])
  - 103,182-token deep-context needle recalled in 16-agent replay; 16,827-token prefix reuse matched cold output verbatim
  - **122 ms** p99 inter-token gap (`216 ms` max) across 15 decode streams during a 32.7K cold prefill (2.8 s); 1 decode stream held `10.9 steps/s` beside a 61.3K cold prefill (5.1 s)
- **Vision** ([Qualify receipt][qualify-r11] · [Gate report][gate-r11])
  - `16 × 1280×800` screenshots ingested in **3.87 s** cold TTFT (`242 ms/img`) and **0.61 s** warm TTFT (`38 ms/img`, `21,824` of `22,041` tokens cached); 33-screenshot conversation history answered in `0.37 s` TTFT
- **Batch-shape numerics and Level 2 sleep/wake** ([Numerics c1/c16][num-c1-c16] · [KL post-wake][kl-r11-wake])
  - `c1` vs calibrated `c16` repeat floor passes `WITHIN_FLOOR` (`mean_kl 0.0045–0.0050`, `96.83–96.98%` top-1 against `0.0054` empirical `c16` repeat floor); Level 2 sleep completes in `~0.23 s` (`~2.1 GiB`/GPU residual) and wakes in `~5.7 s`
- **Verification gate** ([Gate report][gate-r11] · [Waiver][waiver-r11])
  - **82 / 83** live checks passed (`0` warn, `1` skip for `reasoning_history=none`, `1` waived): `live/prefix-append` sends `max_tokens=1`, which emits `[THINK]` that the Mistral reasoning parser strips while caching `17,600` of `18,227` prefix tokens; lowest free VRAM across the 508K ramp was `1,226 MiB`/GPU (`0` Xids, `40,490 MiB` host RAM available)

## Quick start

Requires x86-64 Linux, two RTX 5090s (32 GB each), 64 GB host RAM, CUDA 13 driver, Docker with BuildKit and the NVIDIA Container Toolkit, `huggingface_hub`, PyTorch, NumPy, and `safetensors`. First boot compiles kernels into `CACHE_ROOT`; warm boots start in `~44 s`.

```sh
cp scripts/host.env.example scripts/host.env   # set RAW_FITQ2_DIR, RAW_META_DIR, RAW_LORA_DIR, MODEL_DIR, CACHE_ROOT
. scripts/host.env
scripts/fetch.sh                               # downloads pinned repos and exports merged trunk + fitq2-shards/
docker pull ghcr.io/adrienbrault/nemochonk-nano-95b-a7b-2x-rtx5090@sha256:ea7e3d7ac469965277e1e974bee745c9e93c366a1cd33ea70adfd37913c37ef0
scripts/serve.sh                               # listens on 127.0.0.1:18022 (no API key)
docker logs -f nemochonk-nano-95b-a7b
```

To build the image from source instead of pulling the pinned GHCR digest (`:2026-12-27-r11-waveb5` / `:latest`, [publish record][publish-r11]), see [docker/README.md](docker/README.md); to resume an export or serve base FITQ 2.0 without BreadChonk v3, see [docs/CHECKPOINT.md](docs/CHECKPOINT.md).

**Agent clients must drop prior-turn `reasoning_content` across turns (`reasoning_history=none`).** Upstream Mistral 5 NemoChonk-Nano Preview loops on verbatim reasoning history past 200K context (Mistral HF issue #68).

## Changes, configs, and patches applied

Layered on top of `vllm/vllm-openai` nightly (`f8d35134`) + `mistral/Mistral5-NemoChonk-Preview` (`16916ca8d`), newest first ([Dockerfile](docker/Dockerfile) · [launcher](scripts/serve.sh) · [all switches](docs/CONFIGURATION.md)):

- **r11-waveb5 — Hardened Wave B5.2 + local-shard grammar bitmask + `per_row` top-k** ([Qualify][qualify-r11] · [Gate][gate-r11] · [KL][kl-r11])
  - Adds local-shard grammar bitmasking, resolves CUDA kernel edge-case bounds across all four `sm_120a` extensions (88/88 kernels, 0 spills), fixes `live/chat-reverse` (`82/83` gate, 1 waived), and hardens Level 2 sleep/wake pointer-fingerprint checks
  - Raises `floor@c8` `+4.2%` (`1,507.6 → 1,571.6`), `floor@c16` `+3.5%` (`2,114.4 → 2,187.8`), `ceiling@c1` `+19.3%` (`379.7 → 452.9`), and `ceiling@c16` `+6.2%` (`2,480.2 → 2,634.9 tok/s`) over `r10-waveb5-perrow` at `1.76M` KV and `0.0182` KL
- **r10-waveb5-perrow — Per-row sparse-indexer top-k backend** ([Qualify][qualify-r10-perrow] · [KL][kl-r10-perrow])
  - Switches `sparse_indexer_topk_backend` from persistent to `per_row`: lifts `ceiling@c16` **+12.9%** (`2,196.9 → 2,480.2 tok/s`), `floor-long@c16` `+2.4%` (`1,950.6 → 1,997.4`), and `floor@c16` `+1.3%` (`2,087.9 → 2,114.4 tok/s`) at `0.0182` KL
- **r10-waveb5 — SM120 FITQ 2.0 v3, small-M MXFP8 TC, BF16 router+topk, TP=2 PCIe bulk IPC + fused distributed sampler, Green Context 144, prefill overlap, Level 2 sleep/wake** ([Qualify][qualify-r10] · [KL][kl-r10])
  - Consolidates Wave B1–B5 kernels and runtime patches: doubles single-stream and concurrent decode over `r2-fitq2` (`floor@c1` `+94.6%` `240.0 → 467.2`, `floor@c4` `+128.1%` `512.4 → 1,168.9`, `floor@c8` `+105.6%` `727.2 → 1,495.3 tok/s`) and adds 16-stream qualification (`floor@c16` `2,087.9`, `prefill@32k` `+95.5%` `6,596 → 12,899`, `prefill@500k` `+41.7%` `4,329 → 6,136 tok/s`)
- **r2-fitq2 — Initial FITQ 2.0 3.15 bpw + BreadChonk v3 + MTP=3 + Vision baseline** ([Qualify][qualify-r2] · [KL][kl-r2])
  - First qualified FITQ 2.0 serving build (`floor@c1` `240.0`, `floor@c4` `512.4`, `floor@c8` `727.2 tok/s`, `prefill@32k` `6,596`, `prefill@500k` `4,329 tok/s`, `1.87M` KV, `0.0149` base KL)
- **Base (`day0`)**: pinned `vllm/vllm-openai` nightly (`f8d35134`) + `mistral/Mistral5-NemoChonk-Preview` (`16916ca8d`) with online MXFP8 trunk/vision, CPU UVA `embed_tokens`, and 288-byte NVFP4 sparse-MQA KV cache

## Progression across served configurations

The chart follows every qualify measurement from the initial FITQ 2.0 baseline (`r2-fitq2`, 2026-12-26) through `r11-waveb5` (2026-12-27). [r2 baseline][qualify-r2] · [r10 Wave B5][qualify-r10] · [r10 per-row][qualify-r10-perrow] · [r11 served][qualify-r11] · [Chart inputs](bench/history-chart.json)

<p align="center">
  <img src="docs/img/release-history.svg" width="900" alt="r2-fitq2 through r11-waveb5 on two RTX 5090s: per-stream decode, aggregate decode, TTFT, prefill, KV pool and KL progression." />
</p>

[Wide PNG](docs/img/release-history-wide.png) · [Wide SVG](docs/img/release-history-wide.svg) · [How to regenerate](bench/README.md#regenerating-charts)

Newest first. `r2-fitq2` ran up to `c8`; `r10` and `r11` qualified through `c16`.

<!-- sonde-llm:progression:start variant=base -->

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **r11-waveb5**<br>`26-12-27` | 466.8 (479.0) | 1,152.4 (284.0) | 1,571.6 (210.4) | 2,187.8 (137.7) | 0.34<br>0.66 | 8.79k | 1.76M | `8a274d4a` | Wave B5.2+ (hardened): SM120 FITQ2 v3, MXFP8 small-M TC, BF16 fused router+topk, TP2 PCIe IPC bulk & fused C++ dist stochastic MTP sampler, local-shard grammar bitmask, per_row top-k, Green Context 144, hardened L2 sleep/wake |
| **r10-waveb5-perrow**<br>`26-12-27` | 446.5 (439.3) | 1,162.9 (300.2) | 1,507.6 (192.1) | 2,114.4 (129.1) | 0.34<br>0.71 | 8.80k | 1.76M | `a98893e3` | Wave B5.2 + sparse_indexer_topk_backend=per_row (6.7x faster topk at 1M stride) |
| **r10-waveb5**<br>`26-12-27` | 467.2 (513.9) | 1,168.9 (306.4) | 1,495.3 (192.2) | 2,087.9 (132.3) | 0.34<br>0.51 | 8.81k | 1.76M | `8ecb2131` | Wave B5.2: SM120 FITQ2 v3, MXFP8 small-M TC, BF16 fused router+topk, TP2 PCIe IPC bulk & fused C++ dist stochastic MTP sampler, Green Context 144, L2 sleep/wake |
| *Workload changed between the rows above and below (ceiling.concurrency, floor.concurrency, floor\_long.concurrency): not comparable* |  |  |  |  |  |  |  |  |  |
| **r2-fitq2**<br>`26-12-26` | 240.0 (243.6) | 512.4 (134.7) | 727.2 (93.7) | — | 0.52<br>— | 5.36k | 1.87M | `466a7a1b` | FITQ 2.0 3.15bpw (abliter8 canonical mixed fq2p5..fq4 + output_mask) + BreadChonk v3 rsLoRA + MTP s125 FITQ2 fq3 + Vision MXFP8 + 1.87M KV |

Release is the release label, else the image tag, above the date measured (UTC). Floor columns hold the floor cell's decode aggregate with its per-stream decode p50 in parentheses (tok/s); TTFT is the p50 at each concurrency its header lists, in seconds. Prefill is the mean appended prefill rate over the ramp steps on a cached prefix (tok/s), or the mean cold prefill rate, marked cold, without them. KV pool is the served pool in tokens. Receipt is the first eight hex digits of the receipt file's hash.
A workload-changed row, or the summary of the earlier releases when it names one, separates receipts that measured different workloads (the named components differ): numbers above it do not compare with numbers below.

<!-- sonde-llm:progression:end -->

## Hardware

| Part | Details |
| --- | --- |
| GPUs | <ul><li>Two NVIDIA RTX 5090 (`32,607 MiB` GDDR7 each), PCIe Gen5 x8/x8, **PCIe P2P enabled**, no NVLink</li><li>Stock power limits (`575 W` and `600 W`, GPU 0 `+120 MHz` SM clock offset); power draw not logged</li></ul> |
| Host and memory | <ul><li>AMD Ryzen 7 9800X3D, 64 GB DDR5 (`61,824 MiB` visible)</li><li>`~2.0 GiB` pinned host memory for BF16 `embed_tokens` (CUDA UVA), leaving `40,490 MiB` (`39.5 GiB`) available after the 508K gate run</li></ul> |

## Method, caveats and repository map

- **Method** ([Benchmark docs](bench/README.md))
  - `## Numbers` comes from the 2026-12-27 `05:11 UTC` qualify boot of `r11-waveb5` (`82/83` strict gate, 1 waived; [receipt][qualify-r11]) and the same-boot 1,642-position KL pass against stock MXFP4 ([KL receipt][kl-r11]).
- **GDN non-determinism**
  - Mistral 5 Gated DeltaNet kernels are not batch-invariant across concurrent batch shapes; identical greedy prompts can fork at near-ties. Calibrated `c1` vs `c16` numerics stay inside the empirical `c16` repeat floor ([Numerics receipt][num-c1-c16]).
- **Prefix-append probe waiver**
  - `live/prefix-append` requests `max_tokens=1`, which emits `[THINK]` that the Mistral reasoning parser strips, reporting zero visible tokens even while caching `17,600` of `18,227` prefix tokens ([Waiver][waiver-r11]). Full multi-token prefix reuse passes in `live/prefix-cache`.
- **Reasoning history and Level 2 sleep security**
  - Clients must omit prior-turn `reasoning_content` to avoid upstream >200K context loops (Mistral HF issue #68). `scripts/serve.sh` binds `127.0.0.1:18022` with `VLLM_SERVER_DEV_MODE=1` for `/sleep` and `/wake_up`; keep that port loopback-only and never expose it directly to untrusted networks.
- **Repository map**
  - **Build and config:** [Docker & SM120 kernels](docker/README.md) · [Launcher & profile](scripts) · [Checkpoint exporter](tools/export_ml5_fitq2.py) · [Switches & rollback](docs/CONFIGURATION.md) · [Checkpoint guide](docs/CHECKPOINT.md)
  - **Benchmarks and licences:** [Benchmark docs & receipts](bench/README.md) · [Third-party licences](THIRD_PARTY.md)

Original work in this repository uses the [MIT licence](LICENSE). Third-party components and model weights keep their respective licences in [THIRD_PARTY.md](THIRD_PARTY.md).

[boot-r11]: bench/results/20261227T051122Z-nemochonk-r11-waveb5/boot-audit.json
[qualify-r11]: bench/results/20261227T051122Z-nemochonk-r11-waveb5/qualify.json
[gate-r11]: bench/results/20261227T051122Z-nemochonk-r11-waveb5/gate.json
[waiver-r11]: bench/results/20261227T051122Z-nemochonk-r11-waveb5/qualify.waivers.json
[publish-r11]: bench/results/20261227T051122Z-nemochonk-r11-waveb5/publish.json
[kl-r11]: bench/results/20261227T051122Z-nemochonk-r11-waveb5/kl.json
[kl-r11-wake]: bench/results/20261227T051122Z-nemochonk-r11-waveb5/kl-postwake.json
[num-c1-c16]: bench/results/20261227T051122Z-nemochonk-r11-waveb5/numerics-c1-vs-calibrated-c16.json
[qualify-r10-perrow]: bench/results/20261227T041702Z-nemochonk-r10-waveb5-perrow/qualify.json
[kl-r10-perrow]: bench/results/20261227T041702Z-nemochonk-r10-waveb5-perrow/kl.json
[qualify-r10]: bench/results/20261227T035806Z-nemochonk-r10-waveb5/qualify.json
[kl-r10]: bench/results/20261227T035806Z-nemochonk-r10-waveb5/kl.json
[qualify-r2]: bench/results/20261226T223643Z-nemochonk-r2-fitq2/qualify.json
[kl-r2]: bench/results/20261226T223643Z-nemochonk-r2-fitq2/kl.json
[kl-mxfp8-head]: bench/results/20261227-nemochonk-kl-probes/kl-mxfp8-lmhead-vs-mxfp4.json
