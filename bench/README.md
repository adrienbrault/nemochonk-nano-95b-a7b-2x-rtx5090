# Benchmarks and receipts

Every number in the README comes from a committed `sonde-llm` receipt under `bench/results/`.

## What `sonde-llm qualify` measures

- **Floor (`floor@c1`, `floor@c4`, `floor@c8`, `floor@c16`)**: uncached ~2,100-token writing and reasoning prompts, `1,024` forced output tokens (`min_tokens`), `temperature=0`, 12 requests at c1 and 40 requests at c4/c8/c16. `floor-long@c16` mixes one cached 520K stream into the 16 concurrent streams.
- **Ceiling (`ceiling@c1`, `ceiling@c16`)**: ~66K cached code prompts per stream, `2,048` forced output tokens, `temperature=0`.
- **Prefill and decode at depth (`prefill@32k`..`prefill@500k`)**: one prompt grown in doubling steps from `32,482` to `507,621` tokens, each a prefix of the next so only the appended suffix is prefilled; each step then decodes `256` tokens at one stream.
- **Vision**: `16 × 1280×800` screenshots (`22,041` prompt tokens), cold and warm TTFT.
- **Verification gate (`gate.json`)**: static preflight, discovery, live known-answer/vision/prefix/tool/reasoning probes, 16-agent concurrent replay with a 103K deep-context turn and mid-stream cancellation, prefill-contention cliff checks, host memory, and GPU VRAM/Xid telemetry.

## Quality and numerical invariance checks

- **KL divergence (`kl.json`)**: `sonde-llm kl` evaluates `prompt_logprobs` (`top_logprobs=20`, matched by `token_id`) across `1,642` positions in four categories (`code`, `math`, `prose`, `structured`) against the stock `mistralai/NemoChonk-Nano-95B-A7B-Preview` MXFP4 reference running on the same Mistral 5 vLLM engine (`16916ca8d`).
- **Post-wake KL (`kl-postwake.json`)**: repeats the identical 1,642-position KL pass after a Level 2 `/sleep?level=2` and `/wake_up` cycle (`0.018207` vs `0.018214` nats).
- **Batch-shape numerics (`numerics-c1-vs-calibrated-c16.json`)**: calibrates the empirical `c16` repeat-to-repeat GDN non-determinism floor (`mean_kl 0.00535`, `top-1 97.82%`, median fork `19.0`) and compares `c1` against both `c16` runs (`mean_kl 0.00446–0.00497`, `top-1 96.83–96.98%`, verdict `WITHIN_FLOOR`).

## Regenerating charts

From the repository root:

```sh
sonde-llm render --receipt bench/results/20261227T051122Z-nemochonk-r11-waveb5/qualify.json \
  --out docs/img --theme dark
sonde-llm history bench/results \
  --chart-spec bench/history-chart.json \
  --chart-out docs/img
```

## Archived result directories

- `bench/results/20261226T223643Z-nemochonk-r2-fitq2/`: initial FITQ 2.0 3.15 bpw + BreadChonk v3 + MTP=3 baseline (`r2-fitq2`, c1/c4/c8 sweep + base FITQ 2.0 KL)
- `bench/results/20261227-nemochonk-kl-probes/`: intermediate KL probes for BreadChonk v3 (`r5-waveb2`), rejected online MXFP8 `lm_head` (`r6-lmhead-probe`), and Wave B4 (`r7-waveb4`)
- `bench/results/20261227T035806Z-nemochonk-r10-waveb5/`: Wave B5.2 full 16-stream qualify with persistent sparse-indexer top-k (`r10-waveb5`)
- `bench/results/20261227T041702Z-nemochonk-r10-waveb5-perrow/`: Wave B5.2 + `sparse_indexer_topk_backend=per_row` (`r10-waveb5-perrow`)
- `bench/results/20261227T051122Z-nemochonk-r11-waveb5/`: served release `r11-waveb5` qualify, gate, waiver, boot audit, cold and post-wake KL, and calibrated `c1/c16` numerics
