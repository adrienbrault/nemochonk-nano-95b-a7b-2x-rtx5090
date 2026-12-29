#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Launch Mistral 5 NemoChonk-Nano-95B-A7B (FITQ 2.0 3.15 bpw + BreadChonk v3 + Vision + MTP=3)
# in vLLM (TP=2 on 2x RTX 5090, SM120, Wave B14 audited + Level 2 sleep/wake).
#
# Paths come from scripts/host.env (copy scripts/host.env.example and source it):
#   MODEL_DIR        exported Mistral-format checkpoint dir, mounted read-only
#   FITQ_DIR         pre-packed TP2 FITQ 2.0 shard dir (default: $MODEL_DIR/fitq2-shards)
#   CACHE_ROOT       per-image compile and kernel cache root
#   NEMOCHONK_IMAGE  image ref or sha256 ID; defaults to the pinned GHCR r20-waveb14 digest
#
# All overlay switches and rollbacks are documented in docs/CONFIGURATION.md.
# Validate before booting:
#   sonde-llm preflight --launcher scripts/serve.sh --profile scripts/profile.json --strict

set -euo pipefail

NAME=nemochonk-nano-95b-a7b
PORT=18022
IMAGE_REPO=ghcr.io/adrienbrault/nemochonk-nano-95b-a7b-2x-rtx5090
IMAGE_DIGEST=${NEMOCHONK_IMAGE_DIGEST:-sha256:4ac51a8e330098da11308feecb6dd82bfa5008ae34353d339d1ea38e680f64f1}
[[ $IMAGE_DIGEST =~ ^sha256:[0-9a-f]{64}$ ]] || {
  echo "NEMOCHONK_IMAGE_DIGEST=$IMAGE_DIGEST: expected sha256:..." >&2
  exit 1
}

# Pin to an immutable sha256 digest so the compile cache is strictly per-image.
IMAGE=${NEMOCHONK_IMAGE:-$IMAGE_REPO@$IMAGE_DIGEST}
IMAGE_SHA256=${IMAGE_DIGEST#sha256:}

CACHE_ROOT=${CACHE_ROOT:-$HOME/.cache/nemochonk-nano-95b-a7b}
CACHE_DIR=$CACHE_ROOT/vllm-$IMAGE_SHA256
MODEL_DIR=${MODEL_DIR:-$HOME/models/nemochonk-nano-fitq2-breadchonk}
FITQ_DIR=${FITQ_DIR:-$MODEL_DIR/fitq2-shards}

mkdir -p "$CACHE_DIR"

DOCKER=(
  -d
  --name "$NAME"
  --gpus 2
  --ipc host
  -p "127.0.0.1:$PORT:$PORT" # loopback only (no API key); front with an auth gateway

  # Per-image persistent kernel caches (torch.compile, Inductor, FlashInfer, Triton, Humming)
  -v "$CACHE_DIR:/root/.cache"
  -e TRITON_CACHE_DIR=/root/.cache/triton
  -e HUMMING_CACHE_DIR=/root/.cache/humming

  # FlashInfer PCIe IPC all-reduce (5090s have no NVLink), startup timeout, and dev sleep endpoints
  -e VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1
  -e VLLM_ENGINE_READY_TIMEOUT_S=1800
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256
  -e VLLM_SERVER_DEV_MODE=1
  -e NCCL_P2P_LEVEL=SYS
  -e VLLM_MISTRAL_ROUTED_MOE_OVERLAP=1
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

  # Online MXFP8 (trunk, GDP, vision), lossless BF12+CSR lm_head (-191 MiB/GPU), CPU UVA embeddings,
  # 288B NVFP4 KV + native SM120 NVFP4 Sparse-MQA CUDA (Packed-K prefill, overlapped local AG, 0 DtoH syncs)
  -e FLAN_ML5_VRAM_CAP_FRAC=0
  -e FLAN_ML5_ONLINE_MXFP8_GDP=1
  -e FLAN_ML5_ONLINE_MXFP8_VISION=1
  -e FLAN_ML5_ONLINE_MXFP8_TRUNK=1
  -e FLAN_ML5_ONLINE_MXFP8_LM_HEAD=0
  -e FLAN_ML5_BF12_LM_HEAD=1
  -e FLAN_ML5_CPU_EMBED=1
  -e FLAN_ML5_CPU_EMBED_REPLICATED=1
  -e FLAN_ML5_NVFP4_KV=1
  -e FLAN_ML5_NVFP4_PREFILL_WS_ROWS=1
  -e FLAN_ML5_NVFP4_PTX_DEQUANT=1
  -e FLAN_ML5_SPARSE_MQA_NVFP4_CUDA=1
  -e FLAN_ML5_SMQA_FAST_DEQUANT=1
  -e FLAN_ML5_SMQA_PACKED_K=1
  -e FLAN_ML5_SMQA_LOCAL_AG_OVERLAP=1
  -e FLAN_ML5_SMQA_INDEXER_BEFORE_QKV=1
  -e FLAN_ML5_NVFP4_PREFILL_COMPACT=0

  # SM120 FITQ 2.0 v3 persistent + B12 prefill TC, MXFP8 small-M TC + 100% epilogue peer-store, BF16 fused router+topk
  -e FLAN_ML5_FAST_MXFP8_GEMV=1
  -e FLAN_ML5_MXFP8_TC=1
  -e FLAN_ML5_MXFP8_TC_MODE=w8a16
  -e FLAN_ML5_MXFP8_SAFE_SCALES=1
  -e FLAN_ML5_FAST_MXFP8_MAX_M=64
  -e FLAN_ML5_FAST_MXFP8_LARGE_M_MAX_ELEMS=28311552
  -e FLAN_ML5_MXFP8_B12_M64_MODE=0
  -e FLAN_ML5_MXFP8_B12_M16_MODE=1
  -e FLAN_ML5_MXFP8_B12_M32_MODE=0
  -e FLAN_ML5_MXFP8_EPILOGUE_PEER_STORE=1
  -e FLAN_ML5_MXFP8_EPILOGUE_PEER_MIN_M=24
  -e FLAN_ML5_MXFP8_SHARED_W2_PEER_STORE=1
  -e FLAN_ML5_MXFP8_SHARED_W2_PEER_MIN_M=24
  -e FLAN_ML5_MXFP8_ATTN_ONLY_PEER_STORE=1
  -e FLAN_ML5_MXFP8_AUTOTUNE=1
  -e FLAN_ML5_FAST_FP32_GATE=1
  -e FLAN_ML5_BF16_GATE_SM120=1
  -e FLAN_ML5_FUSED_ROUTER_TOPK=1
  -e FLAN_ML5_FITQ_DIR=/fitq-shards
  -e FLAN_ML5_FITQ2_PREFILL_TC=1
  -e FLAN_ML5_FITQ2_PREFILL_B12=1
  -e FLAN_ML5_FITQ2_PREFILL_CHUNK=3072
  -e FLAN_ML5_FITQ2_V3=1
  -e FLAN_ML5_FITQ2_V3_FUSED_PERSIST=1
  -e FLAN_ML5_FITQ2_V3_FUSED_PERSIST_MIN_M=8
  -e FLAN_ML5_FITQ2_V3_PDL=1
  -e FLAN_ML5_FITQ2_V3_FP32_OUT=1
  -e FLAN_ML5_FITQ2_V3_MIN_M=4
  -e FLAN_ML5_FITQ2_V3_TC_MIN_M=4
  -e FLAN_ML5_FITQ2_V3_SIDE_MAX_CTAS=0

  # Fused MTP=3 graph, cache-only L40 prefill, Tekken-Latin shortlist, dist sampling + delta-hist, local grammar
  -e FLAN_ML5_FUSED_MTP_GRAPH=1
  -e FLAN_ML5_MTP_FUSE_MOE_AR=1
  -e FLAN_ML5_MTP_CACHE_ONLY_PREFILL=1
  -e FLAN_ML5_MTP_PREFILL_REUSE_EMBED=1
  -e FLAN_ML5_MTP_LOCAL_ARGMAX=1
  -e FLAN_ML5_MTP_DRAFT_SHORTLIST_MODE=latin
  -e FLAN_ML5_MTP_DRAFT_SHORTLIST_V=65536
  -e FLAN_ML5_MTP_DRAFT_SHORTLIST_MXFP8=1
  -e FLAN_ML5_MTP_SHORTLIST_W8A8=0
  -e FLAN_ML5_MTP_REUSE_DRAFT_TOPK=1
  -e FLAN_ML5_TARGET_GREEDY_LOCAL_ARGMAX=1
  -e FLAN_ML5_TARGET_DIST_STOCHASTIC=1
  -e FLAN_ML5_TARGET_DIST_STOCHASTIC_SYNC_MIN_REQS=1
  -e FLAN_ML5_TAIL_FAST_DELTA=1
  -e FLAN_ML5_LOCAL_GRAMMAR_MASK=1

  # TP2 PCIe Gen5 16 MiB 2-slot async CE-DMA BF12-wire AR + ping-pong + 3x21b AG + Green-144/128 + direct paged indexer
  -e FLAN_ML5_PCIE_BULK_BUF_MIB=16
  -e FLAN_ML5_PCIE_BULK_AR=1
  -e FLAN_ML5_PCIE_BULK_AR_MIN_ELEMS=49152
  -e FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI=1
  -e FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI_ELEMS=49152
  -e FLAN_ML5_PCIE_BULK_AR_PREFILL_BLOCKS=
  -e FLAN_ML5_PCIE_BULK_AR_DMA_BF12=1
  -e FLAN_ML5_PCIE_BULK_AR_DMA_BF12_MIN_ELEMS=786432
  -e FLAN_ML5_PCIE_BULK_AR_DMA=0
  -e FLAN_ML5_PCIE_BULK_AR_EXP12=0
  -e FLAN_ML5_PCIE_BULK_AR_INT8_PREFILL=0
  -e FLAN_ML5_PCIE_BULK_PDL=1
  -e FLAN_ML5_PCIE_BULK_AG=1
  -e FLAN_ML5_PCIE_PACKED_AG=1
  -e FLAN_ML5_PCIE_BULK_A2A=1
  -e FLAN_ML5_PCIE_FUSED_AR_WIDE=1
  -e FLAN_ML5_PCIE_FUSED_ROUTED_AR_NORM=1
  -e FLAN_ML5_PCIE_FUSED_MTP_AR_NORM=1
  -e FLAN_ML5_PCIE_ASYNC_PREFILL_DMA=1
  -e FLAN_ML5_PCIE_PREFILL_PINGPONG=1
  -e FLAN_ML5_DMA_UNPACK_WIDE_MAX_CTAS=256
  -e FLAN_ML5_SKIP_VISION_WS_LINEAR=1
  -e FLAN_ML5_MOE_OVERLAP_HIGH_PRIO_SIDE=1
  -e FLAN_ML5_MOE_OVERLAP_MAX_TOKENS=64
  -e FLAN_ML5_MOE_OVERLAP_SIDE_AR_MAX_TOKENS=16
  -e FLAN_ML5_MOE_OVERLAP_GREEN_SM_COUNT=144
  -e FLAN_ML5_MOE_OVERLAP_GREEN_MIN_TOKENS=16
  -e FLAN_ML5_PREFILL_MOE_OVERLAP=1
  -e FLAN_ML5_PREFILL_GREEN_SM_COUNT=128
  -e FLAN_ML5_PREFILL_GREEN_MIN_TOKENS=129
  -e FLAN_ML5_PREFILL_SIDE_EPILOGUE=0
  -e FLAN_ML5_GDP_ZERO_COPY=1
  -e FLAN_ML5_GDP_MAX_GEMV_BATCH=4
  -e FLAN_ML5_GDP_PREP_EXACT_SPLITK=1
  -e FLAN_ML5_GDP_PREFILL_FUSED=1
  -e FLAN_ML5_GDP_PREFILL_B12_CONV=1
  -e FLAN_ML5_GDP_PREFILL_B12_WY_MODE=2
  -e FLAN_ML5_GDP_PREFILL_ODD_O=1
  -e FLAN_ML5_INDEXER_NATIVE_NEXT_N=1
  -e FLAN_ML5_INDEXER_4H_SM120=1
  -e FLAN_ML5_INDEXER_4H_PREFILL_SM120=1
  -e FLAN_ML5_INDEXER_4H_FUSED_TOPK=1
  -e FLAN_ML5_INDEXER_4H_PAGED_PREFILL=1
  -e FLAN_ML5_INDEXER_4H_PAGED_LDM=1
  -e FLAN_ML5_INDEXER_SHORT_CTX_BYPASS=1
  -e FLAN_ML5_INDEXER_4H_BMQ64=0
  -e FLAN_ML5_INDEXER_PRUNE_DEFER_MARGIN=64
  -e FLAN_ML5_INDEXER_4H_FUSED_TOPK_MIN_KV=49152
  -e FLAN_ML5_INDEXER_TP2_SHARD=1
  -e FLAN_ML5_INDEXER_TP2_SHARD_PREFILL_MIN_TOKENS=64
  -e FLAN_ML5_INDEXER_TP2_SHARD_DECODE_MIN_TOKENS=16
  -e FLAN_ML5_TOPK_SM120=1

  # Disable telemetry
  -e DO_NOT_TRACK=1
  -e VLLM_NO_USAGE_STATS=1
  -e VLLM_DO_NOT_TRACK=1
  -e HF_HUB_DISABLE_TELEMETRY=1

  # Read-only model trunk and pre-packed FITQ 2.0 routed-expert shards
  -v "$MODEL_DIR:/model:ro"
  -v "$FITQ_DIR:/fitq-shards:ro"
)

VLLM=(
  /model
  --served-model-name nemochonk-nano-95b-a7b
  --port "$PORT"
  --tokenizer-mode mistral
  --config-format mistral
  --load-format mistral

  # Window (1M), concurrency, parallelism, and fixed 6.80 GB KV pool (1,756,794 tokens)
  --tensor-parallel-size 2
  --max-model-len 1048576
  --max-num-seqs 16
  --no-enable-extensible-kv-cache
  --kv-cache-memory-bytes 6800000000
  --max-num-batched-tokens 3072
  --disable-custom-all-reduce

  # Per-row sparse indexer top-k, CUDA graph sizes, and native MTP=3 speculative decoding
  --kernel-config '{"sparse_indexer_topk_backend":"per_row"}'
  --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,32,64]}'
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'

  # Vision (up to 256 images/prompt), reasoning, and tool calling
  --limit-mm-per-prompt '{"image":256}'
  --reasoning-parser mistral
  --tool-call-parser mistral
  --enable-auto-tool-choice

  # Prefix caching, async scheduling, chunked prefill, Level 2 sleep mode, sharded sampling
  --enable-prefix-caching
  --enable-prompt-tokens-details
  --async-scheduling
  --enable-chunked-prefill
  --enable-sleep-mode
  --enable-batch-sharded-sampling
)

docker run "${DOCKER[@]}" "$IMAGE" "${VLLM[@]}"
echo "$NAME: starting on http://127.0.0.1:$PORT (logs: docker logs -f $NAME)" >&2
