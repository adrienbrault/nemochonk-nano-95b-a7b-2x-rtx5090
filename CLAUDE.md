# Working agreement: Mistral 5 NemoChonk-Nano-95B-A7B on two RTX 5090s

Read this agreement before changing the repository. `AGENTS.md` is a symlink to this file.

## Scope

This repository holds the serving recipe for Mistral 5 NemoChonk-Nano-95B-A7B (FITQ 2.0 3.15 bpw + BreadChonk v3 rsLoRA + MTP=3 + Pixtral Vision) on one host with two RTX 5090 cards at tensor parallel 2: the multi-stage Docker build, SM120 CUDA extensions and runtime patch scripts (`docker/`), the checkpoint exporter (`tools/`), the launcher, downloader, hygiene check and `sonde-llm` profile (`scripts/`), and the qualification receipts behind every published number (`bench/results/`). The README describes the served release `r20-waveb14`: pinned vLLM nightly base with Mistral's NemoChonk preview plugin (`16916ca8d`), ten `sm_120a` CUDA extensions (0 register spills: persistent PDL FITQ 2.0 v3 decode + B12 prefill TC, bit-exact BF12+CSR target `lm_head`, 100% native NVFP4 Sparse-MQA with Packed-K prefill & overlapped local AG, direct paged 4H FP8 indexer prefill w/ single-barrier `cp.async` + `ldmatrix.x4` & `L<=2048` short-context bypass, 256-bit `v8.b32` MXFP8 small-M TC + per-device autotuned CUTLASS `mm_mxfp8` + 72/72 fused MXFP8 epilogue peer-store via Slot 0 / Aux Slot 1 / attn-only tail, single-launch BF16 router+topk, TP=2 PCIe Gen5 16 MiB 2-slot async CE-DMA BF12-wire AllReduce + ping-pong + 3×21-bit packed AG + fused MTP AR+RMSNorm + zero-fallback radix sampler, and fused SM120 GDP 5A/5B+ prefill), `chunk=3072`, Green Context `144/128`, `reasoning_history=all`, and pointer-preserving Level 2 sleep/wake.

## Visibility

Treat every file and every commit as public-grade even while this repository is private. Commit identity: `Adrien Brault <adrien.brault@gmail.com>`.

- Run `scripts/check-public-hygiene.sh` before every commit (staged diff) and `scripts/check-public-hygiene.sh --tree` before pushing. It reads the private pattern list from `~/.config/public-hygiene/patterns` (or `$PUBLIC_HYGIENE_PATTERNS`); contributors without that list set `PUBLIC_HYGIENE_PATTERNS=none` for built-in patterns only. Never copy private patterns into this repository.
- Stage explicit paths only; never `git add .` or `git add -A`.
- Keep host paths, private hostnames and addresses, credentials, machine identifiers (GPU UUIDs included), session links and assistant attribution out of files and commit messages. Only the archived receipts (`bench/results/`) and the measured build inputs (`docker/csrc/`, `docker/patches/`, `docker/flan_ml5_1m.py`) retain recorded build markers byte for byte.
- `scripts/host.env` is local and ignored by git; `scripts/host.env.example` documents its keys.
- Keep `LICENSE` (MIT for original work) and `THIRD_PARTY.md`. Credit every patch, kernel and checkpoint with its origin, full commit hash and licence.
- Every file under `docker/` carries an `SPDX-License-Identifier` header in its first 10 lines or is listed by path with its SPDX expression in `SOURCE-INVENTORY.json`; `sonde-llm recipe lint` checks it.

## README

- The section order is fixed: recipe card, one line on the repository, **Goal** with its Model, Engine, Window and KV pool, and Enabled features bullets, `## Numbers` (charts, collapsible tables, `### Quality against stock MXFP4`, `### Serving checks and probes`), `## Quick start`, `## Changes, configs, and patches applied` (newest first), `## Progression across served configurations` (newest first), `## Hardware`, `## Method, caveats and repository map` (ending with the licence line).
- Every section except `## Changes` and `## Progression` describes only the current release. Every served flag and environment switch, with its reason and memory breakdown, lives in `docs/CONFIGURATION.md`; checkpoint export details live in `docs/CHECKPOINT.md`.
- Managed `sonde-llm:card` and `sonde-llm:progression` blocks are generated with `sonde-llm` (`release ship` / `render`), never by hand.
- Report per-stream decode p50 and measured decode aggregate (sum of concurrent streams' rates); never multiply a per-stream rate by concurrency. Report TTFT separately.

## Prose

- `sonde-llm recipe lint` must print `RECIPE_LINT_OK` before every commit: plain declarative prose, SHA-256-named recipe card image, well-formed managed blocks, README link text without backticks, and zero scaffold markers.
- `sonde-llm preflight --launcher scripts/serve.sh --profile scripts/profile.json --strict` must print `PREFLIGHT_OK`.
- Every performance number carries its UTC date, workload, concurrency and configuration.

## Image

`docker/Dockerfile` follows `sonde-llm`'s recipe image layout: base pinned by digest, one stage per release with the served release last (`r20-waveb14`), every overlay checked against `docker/SHA256SUMS`, and the engine proven by import at build time.
