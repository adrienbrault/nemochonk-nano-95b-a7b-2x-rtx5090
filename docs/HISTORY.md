# Serving history

Release-by-release changelog and full qualification history for Mistral 5 NemoChonk-Nano-95B-A7B on two NVIDIA RTX 5090 cards, newest first.

All overlay builds sit on top of `vllm/vllm-openai` nightly (`f8d35134`, `sha256:962500dbd74500dcedbb3fa25ade51912e33fe06794fb2dc58b2432acf5ae344`) and `mistral/Mistral5-NemoChonk-Preview` (`16916ca8d`). See [Docker build stages](../docker/README.md), [Configuration](CONFIGURATION.md), and [Benchmarks and receipts](../bench/README.md).

## Full qualification table

All thirteen qualification receipts under [bench/results](../bench/results), newest first. `r2-fitq2` ran up to `c8`, `r10` through `r12` qualified at `T=0`, and `r13-waveb7` onward qualified under `sonde-llm`'s non-greedy default (`T=1.0, top_p=0.95`) with a `4K→1M` prefill ramp.

| Measured (UTC) | Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT p50<br>c1 / c16 (s) | Prefill | KV pool | KL (nats) | Receipt |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2026-12-29 05:07 | **r20-waveb14** | 464.8 (461.5) | 1,309.0 (315.3) | 1,860.2 (224.6) | 2,619.8 (169.2) | 0.28 / 1.02 | 19.9k | 1.76M | 0.0184 | [Qualify][qualify-r20] (`d4418154`) |
| 2026-12-29 04:18 | **r19-waveb13** | 510.6 (511.4) | 1,311.9 (329.0) | 1,808.8 (216.8) | 2,431.1 (152.8) | 0.31 / 0.57 | 19.7k | 1.76M | 0.0181 | [Qualify][qualify-r19] (`7ef46f7f`) |
| 2026-12-29 02:31 | **r18-waveb12** | 507.7 (517.7) | 1,277.9 (295.7) | 1,773.2 (216.2) | 2,355.6 (145.3) | 0.28 / 0.62 | 19.3k | 1.76M | 0.0183 | [Qualify][qualify-r18] (`3f57d041`) |
| 2026-12-28 09:36 | **r17-waveb11** | 451.4 (426.5) | 1,174.9 (285.8) | 1,570.4 (194.5) | 2,311.3 (142.8) | 0.31 / 0.48 | 18.1k | 1.76M | 0.0187 | [Qualify][qualify-r17] (`903ceca9`) |
| 2026-12-28 01:03 | **r16-waveb10** | 446.1 (425.2) | 1,153.0 (293.5) | 1,620.3 (204.1) | 2,175.1 (138.5) | 0.30 / 0.58 | 15.6k | 1.76M | 0.0188 | [Qualify][qualify-r16] (`0ec43fbe`) |
| 2026-12-27 21:39 | **r15-waveb9** | 433.3 (414.3) | 1,098.0 (282.1) | 1,549.0 (196.6) | 2,057.1 (129.4) | 0.31 / 1.17 | 14.3k | 1.76M | 0.0181 | [Qualify][qualify-r15] (`4e02af7f`) |
| 2026-12-27 18:07 | **r14-waveb8** | 423.1 (421.3) | 962.5 (240.7) | 1,422.5 (182.8) | 1,919.5 (115.3) | 0.33 / 0.78 | 12.7k | 1.76M | 0.0180 | [Qualify][qualify-r14] (`17379a32`) |
| 2026-12-27 16:01 | **r13-waveb7** | 423.3 (421.2) | 998.4 (255.1) | 1,389.6 (171.3) | 1,859.6 (112.9) | 0.34 / 0.86 | 11.2k | 1.76M | 0.0184 | [Qualify][qualify-r13] (`b119e347`) |
| *Workload changed between rows above and below (`floor_deep`, `generator`, `prefill.depths`, `temperature`, `top_p`): not comparable* | | | | | | | | | | |
| 2026-12-27 12:23 | **r12-waveb6** | 483.0 (496.3) | 1,203.9 (318.7) | 1,659.0 (210.6) | 2,141.0 (136.7) | 0.34 / 0.63 | 9.33k | 1.76M | 0.0173 | [Qualify][qualify-r12] (`235619ac`) |
| 2026-12-27 05:11 | **r11-waveb5** | 466.8 (479.0) | 1,152.4 (284.0) | 1,571.6 (210.4) | 2,187.8 (137.7) | 0.34 / 0.66 | 8.79k | 1.76M | 0.0182 | [Qualify][qualify-r11] (`8a274d4a`) |
| 2026-12-27 04:17 | **r10-waveb5-perrow** | 446.5 (439.3) | 1,162.9 (300.2) | 1,507.6 (192.1) | 2,114.4 (129.1) | 0.34 / 0.71 | 8.85k | 1.76M | 0.0182 | [Qualify][qualify-r10-perrow] (`a98893e3`) |
| 2026-12-27 03:58 | **r10-waveb5** | 467.2 (513.9) | 1,168.9 (306.4) | 1,495.3 (192.2) | 2,087.9 (132.3) | 0.34 / 0.51 | 8.95k | 1.76M | 0.0175 | [Qualify][qualify-r10] (`8ecb2131`) |
| *Workload changed between rows above and below (`ceiling.concurrency`, `floor.concurrency`, `floor_long.concurrency`): not comparable* | | | | | | | | | | |
| 2026-12-26 22:36 | **r2-fitq2** | 240.0 (243.6) | 512.4 (134.7) | 727.2 (93.7) | — | 0.52 / — | 5.44k | 1.87M | 0.0149 | [Qualify][qualify-r2] (`466a7a1b`) |

Floor columns report aggregate decode with per-stream p50 in parentheses; Prefill is the mean appended prefill rate across ramp steps. Chart inputs live in [bench/history-chart.json](../bench/history-chart.json); see [Benchmarks and receipts](../bench/README.md#regenerating-charts) to regenerate the history charts.

## Wave-by-wave changelog

### r20-waveb14 (2026-12-29, served)

`sha256:4ac51a8e330098da11308feecb6dd82bfa5008ae34353d339d1ea38e680f64f1` · [Boot audit][boot-r20] · [Qualify][qualify-r20] · [Gate][gate-r20] · [Waiver][waiver-r20] · [Publish][publish-r20] · [KL cold][kl-r20] · [KL post-wake][kl-r20-wake] · [KL extended][kl-r20-ext] · [KL sampled][kl-r20-samp] · [Numerics c1/c16][num-r20-c1] · [Numerics post-wake][num-r20-wake] · [Numerics r20 vs r19][num-r20-r19]

- Wave B14 Track 4B (`_flan_pcie_tp2_bulk_C`, 189 compiled entries, `0/0/0` spills): adds Aux Slot 1 (`+4 MiB` double-buffered offset inside the existing `16 MiB` `PcieTp2Workspace`, `0 B` extra VRAM, `SHARED_W2_PEER_MIN_M=24`) covering all 28 MoE `shared_experts.w2 -> wide_norm` calls (hiding PCIe latency behind `ar_f32_to_bf16_rmsnorm + up_proj`) plus Dynamo-safe `mistral_large5_attn_only_tail` covering all 8 attention-only GDN `o_proj -> wide_norm` layers, reaching **72/72 (100%)** fused MXFP8 epilogue direct peer-store coverage.
- Lifts `floor@c16` `+7.8%` over `r19` to **2,619.8 tok/s** (p50 `169.2` `+10.8%`, `11.84 ms` step), `floor@c8` `+2.9%` to **1,860.2 tok/s** (`8.39 ms` step), `floor-deep@c1` `+5.1%` to **388.5 tok/s**, `ceiling@c1` `+7.0%` to **524.4 tok/s**, `ceiling@c16` `+2.6%` to **3,113.1 tok/s** (p50 `194.9`, `11.39 ms` step), and appended prefill to `32K` `20,224`, `128K` `23,188` (`2.87 s` TTFT), `256K` `23,277`, `512K` `22,364`, and 1M `21,159 tok/s` (`23.92 s` TTFT).
- Holds `1,610 / 1,610 MiB`/GPU min free VRAM during 1M prefill (`0` Xids, `0` swap growth), passes `84/85` strict gate checks (`0` warn, `0` skip, `N13` `reasoning_history=all` PASS; `live/chat-reverse` 1024-tok reasoning-cap fork waived), passes all three calibrated numerics checks `WITHIN_FLOOR` (`pos0` `0.000000`, `16/16`), and holds `0.0184` cold / `0.0179` post-wake KL (`0/923` high-confidence flips; extended `0.0216`, sampled-v2 `0.0451`) after `26 GiB`/GPU `0xAB` Level 2 sleep/wake (`0.22 s` / `12.0 s`).

### r19-waveb13 (2026-12-29)

`sha256:bd630623fc7541db458b90e6561bd0e04a23505b8bbf13692f2dfa0a422ba1b5` · [Boot audit][boot-r19] · [Qualify][qualify-r19] · [Gate][gate-r19] · [Waiver][waiver-r19] · [Publish][publish-r19] · [KL cold][kl-r19] · [KL post-wake][kl-r19-wake] · [Numerics r19 vs r18][num-r19-r18]

- Wave B13 audited (5 rebuilt SM120 extensions, 523 entries, `0/0/0` spills): adds direct paged 4H FP8 indexer prefill (`_flan_fp8_mqa_4h_paged_C`: single-barrier 3-stage `cp.async` + `ldmatrix.x4` + `L<=2048` short-context bypass, freeing `+216 MiB`/GPU VRAM), Sparse-MQA Packed-K `29 KiB` SMEM (`3 CTAs/SM` prefill-only), indexer-before-QKV + overlapped local-shard Sparse-MQA with deferred `tp2_all_gather_i32_packed`, replicated CPU-pinned embedding, direct FP32 FITQ 2.0 v3 → `ws.ar_f32_to_bf16_rmsnorm`, fused MTP MoE AR+RMSNorm, Track 4 fused MXFP8 epilogue direct peer-store (40 `o_proj` + 12 dense `w2`, `MIN_M=24`), SM120 PTX 9.2 `cvt.rn.bf16x2.e4m3x2`, and `M16_MODE=1`.
- Sweeps `r18-waveb12`: `floor@c1` `510.6` (`4.31 ms`), `floor@c4` `1,311.9` (`6.18 ms`), `floor@c8` `1,808.8` (`8.54 ms`), `floor@c16` `2,431.1` (`+3.2%`, `11.90 ms`), `floor-long@c16` `2,324.2` (`+6.0%`, `12.23 ms`), `ceiling@c16` `3,034.3` (`11.65 ms`), and prefill `64K` `21,993` / `128K` `22,704` / `256K` `23,124` / `512K` `22,333` / `1M` `21,192 tok/s` (`23.77 s` TTFT) with `+432 MiB` total free VRAM (`1,613 MiB`/GPU), `0.0181` cold / `0.0183` post-wake KL (`0/923` flips), and `84/85` strict checks (`live/chat-reverse` waived).

### r18-waveb12 (2026-12-29)

`sha256:392871eddcb37f2462ac33202802af3c55088926b2112dd1f2982eeef11a4947` · [Boot audit][boot-r18] · [Qualify][qualify-r18] · [Gate][gate-r18] · [Waiver][waiver-r18] · [Publish][publish-r18] · [KL cold][kl-r18] · [KL post-wake][kl-r18-wake] · [Numerics r18 vs r17][num-r18-r17]

- Wave B12 audited (7 rebuilt SM120 extensions, `0/0/0` spills): adds single-kernel persistent fused FITQ 2.0 v3 decode (`61` regs, 4-stage K-ring + PDL, `MIN_M=8`), FITQ 2.0 B12 prefill TC (B-decode-before-A-wait + 8-bit `mb_mask` + 3-buf retired-slab epilogue), Sparse-MQA PTX 9.2 BF16x2 direct dequant, fused SM120 GDP prefill `5A` (`conv1d+expand+L2norm`) & `5B+` (`kkt+inv+recompute_wu`) + cached `chunk_indices` + exact `gdp_decode_prep` `SPLIT_K=12`, PCIe TP2 `BUF_MIB=16` 2-slot FIFO async CE-DMA + 2-microbatch prefill ping-pong + fused decode MTP AR+RMSNorm, and MXFP8 `LARGE_M_MAX_ELEMS=28311552`.
- Lifts `floor@c1` `+12.5%` over `r17` (`507.7`, `4.38 ms`), `floor@c4` `+8.8%` (`1,277.9`, `6.33 ms`), `floor@c8` `+12.9%` (`1,773.2`, `8.79 ms`), `ceiling@c16` `+6.4%` (`3,021.0`, `12.22 ms`), and prefill across every depth (`64K` `21,372`, `128K` `22,300`, `256K` `22,606`, `512K` `21,638`, `1M` `20,349`, TTFT `24.75 s`) with `0.0183` cold / `0.0178` post-wake KL (`0/923` flips) and `84/85` strict checks (`live/chat-reverse` waived).

### r17-waveb11 (2026-12-28)

`sha256:79edfc866a0fcbdad016bdcfa4035697149232249572215317b02fd369e24d4d` · [Boot audit][boot-r17] · [Qualify][qualify-r17] · [Gate][gate-r17] · [KL cold][kl-r17] · [KL post-wake][kl-r17-wake] · [Numerics c1/c16][num-r17-c1] · [Numerics post-wake][num-r17-wake] · [Numerics r17 vs r16][num-r17-r16]

- Wave B11 audited (all 4 rebuilt SM120 extensions verified `0/0/0` ptxas spills across 337 compiled entries): adds per-device FlashInfer CUTLASS `mm_mxfp8` autotuning across all 209 prefill GEMMs including `QuantizedActivation` (`-27.0 ms`/chunk, cached per rank), generalized 256-bit `v8.b32` SM120 MXFP8 W8A16 decode for `BM=16/32/64` & 170-SM grid saturation (zero Split-K on served shapes), async cross-sublayer prefill CE-DMA Pair A (routed MoE overlapped with shared experts) & Pair B (`shared_output` overlapped with routed norm+up_proj) + uncapped 2-CTA/SM `dma2_bf12_unpack` + `3×21`-bit packed `all_gather_i32` (`-33%` wire) + fused decode routed-MoE AR+RMSNorm (`0 ULP` bit-exact), zero-alloc K-parallel 3-stage indexer overflow fixup/merge + 1-wave 128T `slab_prune` + L2-capped wave-snapped schedule, single-launch fused BF16 router+topk (`M<=8` and `M=33..64`), and rebalanced Green Contexts (`144` decode / `128` prefill SMs).
- Lifts appended prefill across every depth (`64K` `19,966` `+14.8%`, `128K` `21,022` `+18.1%` / `3.09 s` TTFT, `256K` `21,047` `+20.6%`, `512K` `20,253` `+23.1%` / `12.8 s` TTFT, and 1M `19,181` `+24.5%` / `25.9 s` TTFT `-7.0 s`) and cuts decode step latency across all concurrencies (`floor@c4` `6.55 ms` `-4.4%`, `c8` `9.07 ms` `-3.5%`, `c16` `2,311.3` `+6.3%` at `12.45 ms` `-7.0%`, `floor-long@c16` `2,215.7` `+11.3%` / p50 `143.4` `+14.1%`, `ceiling@c16` `2,840.1` `+2.9%` at `12.43 ms` `-5.2%`).
- Passes **85/85** strict gate checks with **zero waivers** (`0` fail, `0` warn, `0` skip, including `N13` `reasoning_history=all` PASS), retains `1,394 / 1,392 MiB`/GPU free VRAM during 1M deep prefill (`0` Xids, `0` swap growth), passes cold & post-wake `c1`/`c16` and `r17-vs-r16` calibrated `c16` numerics `WITHIN_FLOOR` (`pos0` KL `0.000000`, `16/16`), and holds `0.0187` cold / `0.0188` post-wake KL (`code 0.0093`, `0/923` high-confidence flips) after `26 GiB`/GPU `0xAB` VRAM-poisoned Level 2 sleep/wake (`0.24 s` / `14.9 s`).

### r16-waveb10 (2026-12-28)

`sha256:da9a21ebf965518fda62bead1456216bebb5e6be1f67d05d775c32bd9ce6a45c` · [Boot audit][boot-r16] · [Qualify][qualify-r16] · [Gate][gate-r16] · [KL cold][kl-r16] · [KL post-wake][kl-r16-wake] · [Numerics c1/c16][num-r16-c1] · [Numerics post-wake][num-r16-wake] · [Numerics r16 vs r15][num-r16-r15]

- Wave B10 audited (all 7 rebuilt SM120 extensions verified `0/0/0` ptxas spills across 301 compiled entries): adds 1-pass streaming fused 4-head FP8 indexer + exact per-row top-2048 prefill (`_flan_fp8_mqa_4h_C`: Sinks `[0..512)` + recency-first + right-to-left geometric slabs + hardened 4-row/CTA 2-stage `cp.async` overflow fixup, eliminating `out_logits` allocation and freeing `209.5 MiB`/GPU peak scratch), SM120 PCIe-IPC & CE-DMA BF12 fused AllReduce + native BF16 `S=3` wide-residual write/read + RMSNorm (+ MXFP8 quant) across all 72/72 decode and prefill sites (`_flan_pcie_tp2_bulk_C`, moving `dma2_bf12_pack` pre-copy wait to a 1-thread helper to eliminate rank-skew SM pinning), 4-CTA/SM non-persistent FITQ 2.0 v3-TC decode (`M>=4`) + v2 `M=1` 8-way unroll + unified FITQ2 prefill `chunk=3072`, 100% native SM120 NVFP4 Sparse-MQA prefill (`WS_ROWS=1`, freeing `32 MiB`/GPU and removing Triton fallback), 256-bit `v8.b32` MXFP8 small-M TC + single-launch `v8.b32` BF16 router+topk (`1.84–2.45×`), and GDP `NH=3` `compact_q` prefill + `chunk_fwd_kernel_o_last_step` (`1.97×`/`1.90×`).
- Sweeps all 17 qualify cells over `r15-waveb9` (`T=1.0, top_p=0.95`): `floor@c1` `446.1` (`4.51 ms`, `-3.0%`), `floor@c4` `+5.0%` (`1,153.0`, p50 `293.5`, `6.85 ms` `-5.8%`), `floor@c8` `+4.6%` (`1,620.3`, p10 `+10.7%`), `floor@c16` `+5.7%` (`2,175.1`, p50 `138.5` `+7.0%`, `13.38 ms`, TTFT `0.58 s` `-50.2%`), `floor-deep@c1` `+5.9%` (`351.7`), `floor-long@c16` `+4.7%` (`1,991.0`, p50 `125.7`), `ceiling@c16` `+5.0%` (`2,759.8`, p50 `172.9` `+6.1%`), and appended prefill `64K` `17,390` (`+5.0%`), `128K` `17,803` (`+4.7%`), `256K` `17,449` (`+5.8%`), `512K` `16,452` (`+11.7%`, TTFT `17.9 s → 16.1 s`), and 1M (`1,034K`) `15,403` (`+29.9%`, TTFT `42.5 s → 32.9 s`, `5.81 ms` step).
- Passes **84/84** strict gate checks with **zero waivers** (`0` fail, `0` warn, `1` skip), holds `1,460 / 1,460 MiB` minimum free VRAM per GPU during 1M deep prefill (`+118 MiB`/GPU over `r15-waveb9`, `0` Xids, `0` swap growth), passes cold & post-wake `c1`/`c16` and `r16-vs-r15` calibrated `c16` numerics `WITHIN_FLOOR` (`pos0` KL `0.000000`, `16/16`), and holds `0.0188` cold / `0.0183` post-wake KL (`code 0.0089`, `0/923` high-confidence flips) after `26 GiB`/GPU `0xAB` VRAM-poisoned Level 2 sleep/wake (`0.23 s` / `10.7 s`).

### r15-waveb9 (2026-12-27)

`sha256:4f6c42e8f9578ccb504c2a81056f232a85094fa5a268653b6d3bb3e6b9ffb1bc` · [Boot audit][boot-r15] · [Qualify][qualify-r15] · [Gate][gate-r15] · [Waivers][waiver-r15] · [Publish][publish-r15] · [KL cold][kl-r15] · [KL post-wake][kl-r15-wake] · [Numerics c1/c16][num-r15-c1] · [Numerics post-wake][num-r15-wake]

- Wave B9+ audited: adds 100% bit-exact SM120 BF12+CSR target `lm_head` (`_flan_bf12_csr_lm_head_C`, `-191.2 MiB`/GPU, `1.35–1.41×` faster vs cuBLAS, pointer-preserving Level 2 wake proven under `26 GiB`/GPU `0xAB` VRAM overwrite), zero-SM Copy-Engine PCIe DMA + bit-exact BF12-wire AllReduce (`32.4 GB/s` effective over Gen5 x8 PCIe, auto-blocks `26/48/64`, bulk min `49,152`), native SM120 NVFP4 Sparse-MQA CUDA (`_flan_sparse_mqa_nvfp4_C`, eliminates Triton prefill compaction and all 21 DtoH syncs), 3-CTA/SM 3-stage `cp.async` 4-tile prefetch + 16-CTA parallel-routing FITQ 2.0 prefill TC (`_flan_fitq2_prefill_tc_C`), MXFP8 `M<=4` reg-direct streaming GEMV (`_flan_mxfp8_smallm_C`), delta-hist tail sampler (`_flan_pcie_tp2_bulk_C`), and rebalanced `chunk=3072` / Green Context `96/128` (9 SM120 CUDA extensions, `0/0/0` register spills).
- Sweeps every decode concurrency and prefill depth over `r14-waveb8` (`T=1.0, top_p=0.95`): `floor@c1` `433.3` (`4.65 ms`, `-6.2%`), `floor@c4` `+14.1%` (`1,098.0`, p50 `282.1`), `floor@c8` `+8.9%` (`1,549.0`), `floor@c16` `+7.2%` (`2,057.1`, p50 `129.4`, step `13.90 ms` `-10.1%`), `floor-deep@c1` `+8.3%` (`332.0`), `floor-long@c16` `+5.2%` (`1,900.5`, `14.83 ms` `-8.7%`), `ceiling@c16` `+8.5%` (`2,627.6`, p50 `162.8`, `13.70 ms`), and appended prefill `64K` `16,569` (`+16.4%`), `128K` `17,011` (`+18.8%`), `256K` `16,500` (`+18.1%`), `512K` `14,727` (`+15.9%`, TTFT `20.7 s → 17.9 s`), and 1M (`1,030K`) `11,857` (`+14.0%`, TTFT `48.5 s → 42.5 s`, `6.04 ms` step).
- Cuts Level 2 wake time to `9.1 s` (`0.25 s` sleep), holds `0.0181` cold KL (`code 0.0093`, `max 0.3240`, `0/923` high-confidence flips) and `0.0182` post-wake KL (`code 0.0092`), passes `83/84` strict gate checks (`live/prefix-append` and `N12` `live/sampling-sanity` both pass with zero waivers; only `live/chat-reverse` waived), and retains `1,342 / 1,344 MiB` minimum free VRAM per GPU during the 1M deep prefill.

### r14-waveb8 (2026-12-27)

`sha256:cfd6de2ed795ba23de0eee98e76509bc1e77dad1a74a838ef3037e6c5cb33afd` · [Boot audit][boot-r14] · [Qualify][qualify-r14] · [Gate][gate-r14] · [Waivers][waiver-r14] · [Publish][publish-r14] · [KL cold][kl-r14] · [KL post-wake][kl-r14-wake] · [Numerics c1/c16][num-r14-c1] · [Numerics post-wake][num-r14-wake]

- Fixes `any_explicit_seed()` detection in batch-sharded stochastic sampling and adds TP-identical `all_unseeded` PRNG plus zero-fallback zero-D2H-sync bit-exact 256-bin distributed radix `top_p`/`min_p`/`top_k` and MTP rejection (`_flan_pcie_tp2_bulk_C`), eliminating full-vocab `all_to_all` and stock grammar/rejection on non-greedy `T=1.0, top_p=0.95` decode.
- Upgrades `_flan_mxfp8_smallm_C` with transpose-free W8A16 TC weight loading (`0` `SHFL`/`PRMT`, 4× fewer SMEM loads via 0-bank-conflict `LDS.128`, halved scales), adds TP=2 query-sharded sparse indexer and top-k over 1-shot/4-subslot pipelined `all_gather_i32` (`39.6–49.9 GB/s` bidirectional), enables MTP draft steps 1–2 top-k reuse, adds fused SM120 GDP prefill (`_flan_gdp_prefill_C`) plus skip-even-row `chunk_fwd_kernel_o_odd` and eager `gate_out` skip, and rebalances Green Context SM splits (`128` decode / `112` eager prefill; all 7 SM120 extensions `0/0/0` spills).
- Sweeps all nine prefill ramp points over `r13-waveb7` (`32K` `+8.8%` to `13,984`, `128K` `+12.2%` to `14,321`, `256K` `+15.0%` to `13,975`, `512K` `+18.8%` to `12,711`, and 1M `+35.9%` `7,652 → 10,398 tok/s`, TTFT `65.7 s → 48.5 s`, 1M step `6.38 ms`) while lifting `ceiling@c1` `+24.6%` (`481.8`), `ceiling@c16` `+5.3%` (`2,421`, step `14.51 ms`), and `floor@c16` `+3.2%` (`1,919`, TTFT `-10.1%`), improving KL to `0.0180` (`code 0.0094`) and minimum free VRAM to `1,364 MiB`/GPU.

### r13-waveb7 (2026-12-27)

`sha256:3ee59c302c5a2e21cd4fed6a5ff8c4a5c220ea5d3d7cc1f4b5aa424cf233c6d6` · [Boot audit][boot-r13] · [Qualify][qualify-r13] · [Gate][gate-r13] · [Waivers][waiver-r13] · [Publish][publish-r13] · [KL cold][kl-r13] · [KL post-wake][kl-r13-wake]

- Adds persistent work-balanced SM120 4-head FP8 MQA sparse indexer (`_flan_fp8_mqa_4h_C`), hybrid Split-K/streaming per-row sparse top-k (`_flan_topk_per_row_C`, persistent raw `cudaMalloc` Split-K workspace plus self-resetting `arrived[]` safe inside 24-SM GreenCtx CUDA graphs and Level 2 sleep), `N>=256` guard on small-M MXFP8 TC, `ptxas`-tuned `cutlass` FITQ 2.0 grouped prefill TC, coalesced 256-word local-shard grammar bitmask, Green Context `144` on eager prefill, GDN `MAX_GEMV_BATCH=4`, MTP HBM embed reuse, and NVFP4 prefill gather `min_subchunk=512` (all 6 SM120 extensions `0/0/0` spills).
- Lifts deep-context prefill across the board over `r12-waveb6`: `64K` `+11.4%` (`11,468 → 12,776`), `128K` `+21.1%` (`10,543 → 12,764`), `256K` `+41.1%` (`8,607 → 12,148`), `512K` `+59.5%` (`6,708 → 10,701 tok/s`, TTFT `37.3 s → 24.5 s`), and qualifies the full 1M ramp (`7,652 tok/s`, `65.7 s` TTFT, `6.78 ms` decode step, `1,222 MiB`/GPU minimum free VRAM).
- First release qualified under `sonde-llm`'s non-greedy default (`T=1.0, top_p=0.95`); a greedy `T=0` spot-check confirmed pure engine gains (`floor@c4` `+3.9%` to `1,251 tok/s`, `ceiling@c1` `+17.5%` to `456 tok/s`).

### r12-waveb6 (2026-12-27)

`sha256:9d083820f7349e0d94344f2d283d23f35798c08e3b38134187ddf444de4bec44` · [Qualify][qualify-r12] · [Gate][gate-r12] · [KL][kl-r12]

- Adds MXFP8 W8A16 `kSafeScale` certification (fail-closed on Level 2 wake), dedicated 2-warp `M=1` GEMV, XOR-swizzled `BM=32/64` tiles, `8 MiB` stream/capture-disjoint Split-K pool, 4-subslot chunk-pipelined bit-exact BF16 TP=2 PCIe all-reduce (`M>=48`), SM120 PTX `cvt.rn.f16x2.e2m1x2` NVFP4 KV dequant, single-pass `214 KiB` bit-packed unique-row BF16 Sparse-MQA prefill gather past 32K, and atomic MTP L40 cache-only prefill.
- Lifts `floor@c1` `+3.5%` (`466.8 → 483.0`), `floor@c4` `+4.5%` (`1,152.4 → 1,203.9`), `floor@c8` `+5.6%` (`1,571.6 → 1,659.0`), `ceiling@c16` `+7.7%` (`2,634.9 → 2,838.1 tok/s`, step `-4.5%`), and all five prefill ramp points (`32K` `+4.1%` to `13,337`, `128K` `+5.4%` to `10,543`, `512K` `+9.2%` to `6,708 tok/s`, TTFT `-3.0 s`) while improving KL to `0.0173` and raising minimum free VRAM to `1,254 MiB`.

### r11-waveb5 (2026-12-27)

[Qualify][qualify-r11] · [Gate][gate-r11] · [KL][kl-r11]

- Adds local-shard grammar bitmasking, resolves CUDA kernel edge-case bounds across all four `sm_120a` extensions (88/88 kernels, 0 spills), and hardens Level 2 sleep/wake pointer-fingerprint checks.
- Raises `floor@c8` `+4.2%` (`1,507.6 → 1,571.6`), `floor@c16` `+3.5%` (`2,114.4 → 2,187.8`), `ceiling@c1` `+19.3%` (`379.7 → 452.9`), and `ceiling@c16` `+6.2%` (`2,480.2 → 2,634.9 tok/s`) over `r10-waveb5-perrow` at `1.76M` KV and `0.0182` KL.

### r10-waveb5-perrow (2026-12-27)

[Qualify][qualify-r10-perrow] · [KL][kl-r10-perrow]

- Switches `sparse_indexer_topk_backend` from persistent to `per_row`: lifts `ceiling@c16` `+12.9%` (`2,196.9 → 2,480.2 tok/s`), `floor-long@c16` `+2.4%` (`1,950.6 → 1,997.4`), and `floor@c16` `+1.3%` (`2,087.9 → 2,114.4 tok/s`) at `0.0182` KL.

### r10-waveb5 (2026-12-27)

[Qualify][qualify-r10] · [KL][kl-r10]

- Consolidates Wave B1–B5 kernels and runtime patches (SM120 FITQ 2.0 v3, small-M MXFP8 TC, BF16 router+topk, TP=2 PCIe bulk IPC plus fused distributed sampler, Green Context `144`, prefill overlap, and Level 2 sleep/wake).
- Doubles single-stream and concurrent decode over `r2-fitq2` (`floor@c1` `+94.6%` `240.0 → 467.2`, `floor@c4` `+128.1%` `512.4 → 1,168.9`, `floor@c8` `+105.6%` `727.2 → 1,495.3 tok/s`) and adds 16-stream qualification (`floor@c16` `2,087.9`, `prefill@32k` `+95.5%` `6,596 → 12,899`, `prefill@500k` `+41.7%` `4,329 → 6,136 tok/s`).

### r2-fitq2 and day0 base (2026-12-26)

[Qualify][qualify-r2] · [KL base][kl-r2] · [KL MXFP8 head probe][kl-mxfp8-head]

- **`r2-fitq2`**: first qualified FITQ 2.0 3.15 bpw + BreadChonk v3 + MTP=3 + Vision build (`floor@c1` `240.0`, `floor@c4` `512.4`, `floor@c8` `727.2 tok/s`, `prefill@32k` `6,596`, `prefill@500k` `4,329 tok/s`, `1.87M` KV, `0.0149` base KL without BreadChonk v3).
- **`day0` base**: pinned `vllm/vllm-openai` nightly (`f8d35134`) + `mistral/Mistral5-NemoChonk-Preview` (`16916ca8d`) with online MXFP8 trunk/vision, CPU UVA `embed_tokens`, and 288-byte NVFP4 sparse-MQA KV cache.

[boot-r20]: ../bench/results/20261229T050759Z-nemochonk-r20-waveb14/boot-audit.json
[qualify-r20]: ../bench/results/20261229T050759Z-nemochonk-r20-waveb14/qualify.json
[gate-r20]: ../bench/results/20261229T050759Z-nemochonk-r20-waveb14/gate.json
[waiver-r20]: ../bench/results/20261229T050759Z-nemochonk-r20-waveb14/qualify.waivers.json
[publish-r20]: ../bench/results/20261229T050759Z-nemochonk-r20-waveb14/publish.json
[kl-r20]: ../bench/results/20261229T050759Z-nemochonk-r20-waveb14/kl.json
[kl-r20-wake]: ../bench/results/20261229T050759Z-nemochonk-r20-waveb14/kl-postwake.json
[kl-r20-ext]: ../bench/results/20261229T050759Z-nemochonk-r20-waveb14/kl-extended-v013.json
[kl-r20-samp]: ../bench/results/20261229T050759Z-nemochonk-r20-waveb14/kl-sampled-v2.json
[num-r20-c1]: ../bench/results/20261229T050759Z-nemochonk-r20-waveb14/numerics-c1-vs-calibrated-c16.json
[num-r20-wake]: ../bench/results/20261229T050759Z-nemochonk-r20-waveb14/numerics-postwake-vs-cold.json
[num-r20-r19]: ../bench/results/20261229T050759Z-nemochonk-r20-waveb14/numerics-r20-vs-r19-c16.json
[boot-r19]: ../bench/results/20261229T041801Z-nemochonk-r19-waveb13/boot-audit.json
[qualify-r19]: ../bench/results/20261229T041801Z-nemochonk-r19-waveb13/qualify.json
[gate-r19]: ../bench/results/20261229T041801Z-nemochonk-r19-waveb13/gate.json
[waiver-r19]: ../bench/results/20261229T041801Z-nemochonk-r19-waveb13/qualify.waivers.json
[publish-r19]: ../bench/results/20261229T041801Z-nemochonk-r19-waveb13/publish.json
[kl-r19]: ../bench/results/20261229T041801Z-nemochonk-r19-waveb13/kl.json
[kl-r19-wake]: ../bench/results/20261229T041801Z-nemochonk-r19-waveb13/kl-postwake.json
[num-r19-r18]: ../bench/results/20261229T041801Z-nemochonk-r19-waveb13/numerics-r19-vs-r18-c16.json
[boot-r18]: ../bench/results/20261229T023142Z-nemochonk-r18-waveb12/boot-audit.json
[qualify-r18]: ../bench/results/20261229T023142Z-nemochonk-r18-waveb12/qualify.json
[gate-r18]: ../bench/results/20261229T023142Z-nemochonk-r18-waveb12/gate.json
[waiver-r18]: ../bench/results/20261229T023142Z-nemochonk-r18-waveb12/qualify.waivers.json
[publish-r18]: ../bench/results/20261229T023142Z-nemochonk-r18-waveb12/publish.json
[kl-r18]: ../bench/results/20261229T023142Z-nemochonk-r18-waveb12/kl.json
[kl-r18-wake]: ../bench/results/20261229T023142Z-nemochonk-r18-waveb12/kl-postwake.json
[num-r18-r17]: ../bench/results/20261229T023142Z-nemochonk-r18-waveb12/numerics-r18-vs-r17-c16.json
[boot-r15]: ../bench/results/20261227T213952Z-nemochonk-r15-waveb9/boot-audit.json
[qualify-r15]: ../bench/results/20261227T213952Z-nemochonk-r15-waveb9/qualify.json
[gate-r15]: ../bench/results/20261227T213952Z-nemochonk-r15-waveb9/gate.json
[waiver-r15]: ../bench/results/20261227T213952Z-nemochonk-r15-waveb9/qualify.waivers.json
[boot-r17]: ../bench/results/20261228T093614Z-nemochonk-r17-waveb11/boot-audit.json
[qualify-r17]: ../bench/results/20261228T093614Z-nemochonk-r17-waveb11/qualify.json
[gate-r17]: ../bench/results/20261228T093614Z-nemochonk-r17-waveb11/gate.json
[kl-r17]: ../bench/results/20261228T093614Z-nemochonk-r17-waveb11/kl.json
[kl-r17-wake]: ../bench/results/20261228T093614Z-nemochonk-r17-waveb11/kl-postwake.json
[num-r17-c1]: ../bench/results/20261228T093614Z-nemochonk-r17-waveb11/numerics-c1-vs-calibrated-c16.json
[num-r17-wake]: ../bench/results/20261228T093614Z-nemochonk-r17-waveb11/numerics-postwake-vs-cold.json
[num-r17-r16]: ../bench/results/20261228T093614Z-nemochonk-r17-waveb11/numerics-r17-vs-r16-c16.json
[boot-r16]: ../bench/results/20261228T010311Z-nemochonk-r16-waveb10/boot-audit.json
[qualify-r16]: ../bench/results/20261228T010311Z-nemochonk-r16-waveb10/qualify.json
[gate-r16]: ../bench/results/20261228T010311Z-nemochonk-r16-waveb10/gate.json
[kl-r16]: ../bench/results/20261228T010311Z-nemochonk-r16-waveb10/kl.json
[kl-r16-wake]: ../bench/results/20261228T010311Z-nemochonk-r16-waveb10/kl-postwake.json
[num-r16-c1]: ../bench/results/20261228T010311Z-nemochonk-r16-waveb10/numerics-c1-vs-calibrated-c16.json
[num-r16-wake]: ../bench/results/20261228T010311Z-nemochonk-r16-waveb10/numerics-postwake-vs-cold.json
[num-r16-r15]: ../bench/results/20261228T010311Z-nemochonk-r16-waveb10/numerics-r16-vs-r15-c16.json
[publish-r15]: ../bench/results/20261227T213952Z-nemochonk-r15-waveb9/publish.json
[kl-r15]: ../bench/results/20261227T213952Z-nemochonk-r15-waveb9/kl.json
[kl-r15-wake]: ../bench/results/20261227T213952Z-nemochonk-r15-waveb9/kl-postwake.json
[num-r15-c1]: ../bench/results/20261227T213952Z-nemochonk-r15-waveb9/numerics-c1-vs-calibrated-c16.json
[num-r15-wake]: ../bench/results/20261227T213952Z-nemochonk-r15-waveb9/numerics-postwake-vs-cold.json
[boot-r14]: ../bench/results/20261227T180735Z-nemochonk-r14-waveb8/boot-audit.json
[qualify-r14]: ../bench/results/20261227T180735Z-nemochonk-r14-waveb8/qualify.json
[gate-r14]: ../bench/results/20261227T180735Z-nemochonk-r14-waveb8/gate.json
[waiver-r14]: ../bench/results/20261227T180735Z-nemochonk-r14-waveb8/qualify.waivers.json
[publish-r14]: ../bench/results/20261227T180735Z-nemochonk-r14-waveb8/publish.json
[kl-r14]: ../bench/results/20261227T180735Z-nemochonk-r14-waveb8/kl.json
[kl-r14-wake]: ../bench/results/20261227T180735Z-nemochonk-r14-waveb8/kl-postwake.json
[num-r14-c1]: ../bench/results/20261227T180735Z-nemochonk-r14-waveb8/numerics-c1-vs-calibrated-c16.json
[num-r14-wake]: ../bench/results/20261227T180735Z-nemochonk-r14-waveb8/numerics-postwake-vs-cold.json
[boot-r13]: ../bench/results/20261227T160105Z-nemochonk-r13-waveb7/boot-audit.json
[qualify-r13]: ../bench/results/20261227T160105Z-nemochonk-r13-waveb7/qualify.json
[gate-r13]: ../bench/results/20261227T160105Z-nemochonk-r13-waveb7/gate.json
[waiver-r13]: ../bench/results/20261227T160105Z-nemochonk-r13-waveb7/qualify.waivers.json
[publish-r13]: ../bench/results/20261227T160105Z-nemochonk-r13-waveb7/publish.json
[kl-r13]: ../bench/results/20261227T160105Z-nemochonk-r13-waveb7/kl.json
[kl-r13-wake]: ../bench/results/20261227T160105Z-nemochonk-r13-waveb7/kl-postwake.json
[qualify-r12]: ../bench/results/20261227T122357Z-nemochonk-r12-waveb6/qualify.json
[gate-r12]: ../bench/results/20261227T122357Z-nemochonk-r12-waveb6/gate.json
[kl-r12]: ../bench/results/20261227T122357Z-nemochonk-r12-waveb6/kl.json
[qualify-r11]: ../bench/results/20261227T051122Z-nemochonk-r11-waveb5/qualify.json
[gate-r11]: ../bench/results/20261227T051122Z-nemochonk-r11-waveb5/gate.json
[kl-r11]: ../bench/results/20261227T051122Z-nemochonk-r11-waveb5/kl.json
[qualify-r10-perrow]: ../bench/results/20261227T041702Z-nemochonk-r10-waveb5-perrow/qualify.json
[kl-r10-perrow]: ../bench/results/20261227T041702Z-nemochonk-r10-waveb5-perrow/kl.json
[qualify-r10]: ../bench/results/20261227T035806Z-nemochonk-r10-waveb5/qualify.json
[kl-r10]: ../bench/results/20261227T035806Z-nemochonk-r10-waveb5/kl.json
[qualify-r2]: ../bench/results/20261226T223643Z-nemochonk-r2-fitq2/qualify.json
[kl-r2]: ../bench/results/20261226T223643Z-nemochonk-r2-fitq2/kl.json
[kl-mxfp8-head]: ../bench/results/20261227-nemochonk-kl-probes/kl-mxfp8-lmhead-vs-mxfp4.json
