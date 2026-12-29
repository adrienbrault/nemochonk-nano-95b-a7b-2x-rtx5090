# SPDX-License-Identifier: MIT
# Mistral 5 NemoChonk-Nano-95B-A7B on two RTX 5090s (TP=2, SM120): multi-stage serving image.
# `docker build docker/` builds the final stage (`r12-waveb6`), the served release; earlier targets
# (`day0`, `r2-fitq2`, `r4-waveb1`, `r5-waveb2`, `r6-waveb3`, `r7-waveb4`, `r11-waveb5`) stay
# reproducible and `r11-waveb5` / `r2-fitq2` are rollback targets.
# Nothing host-specific goes inside: weights, FITQ 2.0 shards, caches, device pins and ports are
# run-time mounts and flags.

# Base image: vllm/vllm-openai:nightly-f8d35134050854e7f3fabae9d16a070d98132e05 (pulled 2026-12-05).
# Provides Python 3.14, PyTorch 2.14.0+cu130, CUDA 13.0, FlashInfer 0.7.6.post1, Triton 3.8.0.
FROM vllm/vllm-openai@sha256:962500dbd74500dcedbb3fa25ade51912e33fe06794fb2dc58b2432acf5ae344 AS day0

ENV DO_NOT_TRACK=1 \
    VLLM_NO_USAGE_STATS=1 \
    VLLM_DO_NOT_TRACK=1 \
    HF_HUB_DISABLE_TELEMETRY=1

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir --upgrade \
        'mistral_common[image]>=2.0.0rc1' \
        ijson \
        'setuptools>=78.1.1,<81.0.0' \
        'setuptools-rust>=1.9.0,<1.14' \
        'fastsafetensors>=0.3.3'

ARG MISTRAL_REPO=https://github.com/mistral/Mistral5-NemoChonk-Preview.git
ARG MISTRAL_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3
ARG VLLM_PRECOMPILED_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2

RUN git init /opt/vllm-mistral && \
    cd /opt/vllm-mistral && \
    git remote add origin "${MISTRAL_REPO}" && \
    git fetch --depth 1 origin "${MISTRAL_COMMIT}" && \
    git checkout FETCH_HEAD && \
    VLLM_USE_PRECOMPILED=1 \
    VLLM_PRECOMPILED_WHEEL_COMMIT="${VLLM_PRECOMPILED_COMMIT}" \
    pip install --no-cache-dir --no-build-isolation --no-deps . && \
    rm -rf /opt/vllm-mistral/.git

RUN pip install --no-cache-dir meteorjson

COPY SHA256SUMS /tmp/docker-src/SHA256SUMS
COPY flan_ml5_1m.py /tmp/docker-src/flan_ml5_1m.py
COPY csrc/fitq_ml5_moe.cu /tmp/docker-src/csrc/fitq_ml5_moe.cu
COPY patches/patch-sm120.py /tmp/docker-src/patches/patch-sm120.py
RUN cd /tmp/docker-src && grep -E ' (flan_ml5_1m\.py|csrc/fitq_ml5_moe\.cu|patches/patch-sm120\.py)$' SHA256SUMS | sha256sum -c - && \
    cp /tmp/docker-src/flan_ml5_1m.py /usr/local/lib/python3.14/dist-packages/vllm/models/mistral/mistral_large5/nvidia/flan_ml5_1m.py && \
    python3 -c "import os; from torch.utils.cpp_extension import load; os.environ['TORCH_CUDA_ARCH_LIST']='12.0'; load(name='_flan_fitq_ml5_C', sources=['/tmp/docker-src/csrc/fitq_ml5_moe.cu'], extra_cuda_cflags=['-O3', '--use_fast_math', '-gencode=arch=compute_120,code=sm_120'], build_directory='/tmp/fitq_build', verbose=False)" && \
    cp /tmp/fitq_build/_flan_fitq_ml5_C.so /usr/local/lib/python3.14/dist-packages/vllm/models/mistral/mistral_large5/nvidia/_flan_fitq_ml5_C.so && \
    python3 /tmp/docker-src/patches/patch-sm120.py && \
    rm -rf /tmp/fitq_build /tmp/docker-src

LABEL org.opencontainers.image.title="nemochonk-vllm" \
      org.opencontainers.image.version="day0" \
      org.opencontainers.image.base.digest="sha256:962500dbd74500dcedbb3fa25ade51912e33fe06794fb2dc58b2432acf5ae344"

# Stage r2-fitq2: FITQ 2.0 3.15 bpw + BreadChonk v3 baseline (rollback target).
FROM day0 AS r2-fitq2

COPY SHA256SUMS /tmp/docker-src/SHA256SUMS
COPY flan_ml5_1m.py /tmp/docker-src/flan_ml5_1m.py
COPY csrc/fitq2_ml5_moe.cu /tmp/docker-src/csrc/fitq2_ml5_moe.cu
COPY patches/patch-fitq2.py /tmp/docker-src/patches/patch-fitq2.py
RUN cd /tmp/docker-src && grep -E ' (flan_ml5_1m\.py|csrc/fitq2_ml5_moe\.cu|patches/patch-fitq2\.py)$' SHA256SUMS | sha256sum -c - && \
    python3 -c "import os; from torch.utils.cpp_extension import load; os.environ['TORCH_CUDA_ARCH_LIST']='12.0'; load(name='_flan_fitq2_ml5_C', sources=['/tmp/docker-src/csrc/fitq2_ml5_moe.cu'], extra_cuda_cflags=['-O3', '--use_fast_math', '-gencode=arch=compute_120,code=sm_120'], build_directory='/tmp/fitq2_build', verbose=False)" && \
    cp /tmp/fitq2_build/_flan_fitq2_ml5_C.so /usr/local/lib/python3.14/dist-packages/vllm/models/mistral/mistral_large5/nvidia/_flan_fitq2_ml5_C.so && \
    cp /tmp/docker-src/flan_ml5_1m.py /usr/local/lib/python3.14/dist-packages/vllm/models/mistral/mistral_large5/nvidia/flan_ml5_1m.py && \
    python3 /tmp/docker-src/patches/patch-fitq2.py && \
    rm -rf /tmp/fitq2_build /tmp/docker-src

LABEL org.opencontainers.image.title="nemochonk-vllm" \
      org.opencontainers.image.version="r2-fitq2"

# Stage r4-waveb1: Wave B1 runtime patches.
FROM r2-fitq2 AS r4-waveb1

COPY SHA256SUMS /tmp/docker-src/SHA256SUMS
COPY patches/patch-waveb1.py /tmp/docker-src/patches/patch-waveb1.py
RUN cd /tmp/docker-src && grep -E ' patches/patch-waveb1\.py$' SHA256SUMS | sha256sum -c - && \
    python3 /tmp/docker-src/patches/patch-waveb1.py && \
    rm -rf /tmp/docker-src

LABEL org.opencontainers.image.title="nemochonk-vllm" \
      org.opencontainers.image.version="r4-waveb1"

# Stage r5-waveb2: SM120 FITQ 2.0 v2 + grouped TC prefill + MXFP8 small-M TC + fused MTP graph.
FROM r4-waveb1 AS r5-waveb2

COPY SHA256SUMS /tmp/docker-src/SHA256SUMS
COPY csrc/fitq2_ml5_moe_v2.cu /tmp/docker-src/csrc/fitq2_ml5_moe_v2.cu
COPY csrc/fitq2_ml5_prefill_tc.cu /tmp/docker-src/csrc/fitq2_ml5_prefill_tc.cu
COPY csrc/mxfp8_smallm_sm120.cu /tmp/docker-src/csrc/mxfp8_smallm_sm120.cu
COPY patches/patch-waveb2.py /tmp/docker-src/patches/patch-waveb2.py
RUN cd /tmp/docker-src && grep -E ' (csrc/fitq2_ml5_moe_v2\.cu|csrc/fitq2_ml5_prefill_tc\.cu|csrc/mxfp8_smallm_sm120\.cu|patches/patch-waveb2\.py)$' SHA256SUMS | sha256sum -c -
RUN python3 - <<'PY'
import os, shutil, sysconfig
from torch.utils.cpp_extension import load

os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
dst = os.path.join(sysconfig.get_paths()["purelib"], "vllm/models/mistral/mistral_large5/nvidia")
specs = [
    ("_flan_fitq2_ml5_C", "/tmp/docker-src/csrc/fitq2_ml5_moe_v2.cu", ["-O3", "--use_fast_math", "-gencode=arch=compute_120a,code=sm_120a"]),
    ("_flan_fitq2_prefill_tc_C", "/tmp/docker-src/csrc/fitq2_ml5_prefill_tc.cu", ["-O3", "--use_fast_math", "-gencode=arch=compute_120a,code=sm_120a"]),
    ("_flan_mxfp8_smallm_C", "/tmp/docker-src/csrc/mxfp8_smallm_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a"]),
]
for name, src, flags in specs:
    bdir = f"/tmp/b_{name}"
    os.makedirs(bdir, exist_ok=True)
    load(name=name, sources=[src], extra_cflags=["-O3", "-std=c++20"], extra_cuda_cflags=flags, build_directory=bdir, verbose=False)
    shutil.copy2(os.path.join(bdir, f"{name}.so"), os.path.join(dst, f"{name}.so"))
PY
RUN python3 /tmp/docker-src/patches/patch-waveb2.py && rm -rf /tmp/b_* /tmp/docker-src

LABEL org.opencontainers.image.title="nemochonk-vllm" \
      org.opencontainers.image.version="r5-waveb2"

# Stage r6-waveb3: pointer-preserving vLLM Level 2 sleep/wake.
FROM r5-waveb2 AS r6-waveb3

COPY SHA256SUMS /tmp/docker-src/SHA256SUMS
COPY patches/patch-sleep-l2.py /tmp/docker-src/patches/patch-sleep-l2.py
RUN cd /tmp/docker-src && grep -E ' patches/patch-sleep-l2\.py$' SHA256SUMS | sha256sum -c - && \
    python3 /tmp/docker-src/patches/patch-sleep-l2.py && \
    rm -rf /tmp/docker-src

LABEL org.opencontainers.image.title="nemochonk-vllm" \
      org.opencontainers.image.version="r6-waveb3"

# Stage r7-waveb4: Wave B4 persistent swap-AB FITQ 2.0 v3 + TP2 PCIe bulk IPC + runtime patches.
FROM r6-waveb3 AS r7-waveb4

COPY SHA256SUMS /tmp/docker-src/SHA256SUMS
COPY csrc/fitq2_ml5_moe_v3.cu /tmp/docker-src/csrc/fitq2_ml5_moe_v3.cu
COPY csrc/pcie_tp2_bulk_ar.cu /tmp/docker-src/csrc/pcie_tp2_bulk_ar.cu
COPY patches/patch-mxfp8-lmhead.py /tmp/docker-src/patches/patch-mxfp8-lmhead.py
COPY patches/patch-waveb4.py /tmp/docker-src/patches/patch-waveb4.py
RUN cd /tmp/docker-src && grep -E ' (csrc/fitq2_ml5_moe_v3\.cu|csrc/pcie_tp2_bulk_ar\.cu|patches/patch-mxfp8-lmhead\.py|patches/patch-waveb4\.py)$' SHA256SUMS | sha256sum -c - && \
    python3 /tmp/docker-src/patches/patch-mxfp8-lmhead.py && \
    python3 /tmp/docker-src/patches/patch-waveb4.py && \
    rm -rf /tmp/docker-src

LABEL org.opencontainers.image.title="nemochonk-vllm" \
      org.opencontainers.image.version="r7-waveb4"

# Stage r11-waveb5: all 4 sm_120a CUDA extensions (88/88 kernels, 0 spills),
# hardened Level 2 sleep/wake, fused BF16 router+topk, TP2 PCIe bulk IPC + distributed stochastic
# MTP sampler, local-shard grammar bitmask, Green Context 144, and prefill MoE overlap.
FROM r7-waveb4 AS r11-waveb5

ARG RECIPE_SOURCE=unset
ARG RECIPE_REVISION=unset

ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    FLAN_ML5_ONLINE_MXFP8_LM_HEAD=0 \
    FLAN_ML5_BF16_GATE_SM120=1 \
    FLAN_ML5_FUSED_ROUTER_TOPK=1 \
    FLAN_ML5_FITQ2_V3_SIDE_MAX_CTAS=0 \
    FLAN_ML5_MOE_OVERLAP_SIDE_AR_MAX_TOKENS=16 \
    FLAN_ML5_MOE_OVERLAP_GREEN_SM_COUNT=144 \
    FLAN_ML5_MOE_OVERLAP_GREEN_MIN_TOKENS=16 \
    FLAN_ML5_PREFILL_MOE_OVERLAP=1 \
    FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI=0 \
    FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI_ELEMS=131072 \
    FLAN_ML5_PCIE_BULK_PDL=1 \
    FLAN_ML5_PCIE_BULK_A2A=1 \
    FLAN_ML5_TARGET_DIST_STOCHASTIC=1 \
    FLAN_ML5_TARGET_DIST_STOCHASTIC_SYNC_MIN_REQS=2 \
    FLAN_ML5_LOCAL_GRAMMAR_MASK=1 \
    FLAN_ML5_MTP_SHORTLIST_W8A8=0 \
    FLAN_ML5_MTP_SHORTLIST_W8A8_MIN_M=16

COPY SHA256SUMS /tmp/docker-src/SHA256SUMS
COPY csrc/fitq2_ml5_moe_v3.cu /tmp/docker-src/csrc/fitq2_ml5_moe_v3.cu
COPY csrc/mxfp8_smallm_sm120.cu /tmp/docker-src/csrc/mxfp8_smallm_sm120.cu
COPY csrc/pcie_tp2_bulk_ar.cu /tmp/docker-src/csrc/pcie_tp2_bulk_ar.cu
COPY csrc/bf16_router_topk_sm120.cu /tmp/docker-src/csrc/bf16_router_topk_sm120.cu
COPY patches/patch-sleep-l2.py /tmp/docker-src/patches/patch-sleep-l2.py
COPY patches/patch-waveb5.py /tmp/docker-src/patches/patch-waveb5.py

RUN cd /tmp/docker-src && grep -E ' (csrc/(fitq2_ml5_moe_v3|mxfp8_smallm_sm120|pcie_tp2_bulk_ar|bf16_router_topk_sm120)\.cu|patches/patch-(sleep-l2|waveb5)\.py)$' SHA256SUMS | sha256sum -c -
RUN python3 - <<'PY'
import os, shutil, sysconfig
from torch.utils.cpp_extension import load

os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
dst = os.path.join(sysconfig.get_paths()["purelib"], "vllm/models/mistral/mistral_large5/nvidia")
specs = [
    ("_flan_fitq2_ml5_v3_C", "/tmp/docker-src/csrc/fitq2_ml5_moe_v3.cu", ["-O3", "-std=c++20", "--use_fast_math", "-gencode=arch=compute_120a,code=sm_120a"]),
    ("_flan_mxfp8_smallm_C", "/tmp/docker-src/csrc/mxfp8_smallm_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a"]),
    ("_flan_pcie_tp2_bulk_C", "/tmp/docker-src/csrc/pcie_tp2_bulk_ar.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a"]),
    ("_flan_bf16_router_C", "/tmp/docker-src/csrc/bf16_router_topk_sm120.cu", ["-O3", "-std=c++20", "--use_fast_math", "-gencode=arch=compute_120a,code=sm_120a"]),
]
for name, src, flags in specs:
    bdir = f"/tmp/b_{name}"
    os.makedirs(bdir, exist_ok=True)
    load(name=name, sources=[src], extra_cflags=["-O3", "-std=c++20"], extra_cuda_cflags=flags, build_directory=bdir, verbose=False)
    shutil.copy2(os.path.join(bdir, f"{name}.so"), os.path.join(dst, f"{name}.so"))
PY
RUN python3 /tmp/docker-src/patches/patch-sleep-l2.py && \
    python3 /tmp/docker-src/patches/patch-waveb5.py && \
    rm -rf /tmp/b_* /tmp/docker-src

# Prove the engine and custom SM120 runtime module import cleanly at build time.
RUN python3 -c "import importlib.metadata as m, torch, vllm; import vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m as ml5; print('vllm', m.version('vllm'), 'torch', torch.__version__, 'cuda', torch.version.cuda, 'ml5', ml5.__file__)"

LABEL org.opencontainers.image.title="nemochonk-vllm" \
      org.opencontainers.image.version="r11-waveb5" \
      org.opencontainers.image.source="$RECIPE_SOURCE" \
      org.opencontainers.image.revision="$RECIPE_REVISION" \
      org.opencontainers.image.base.digest="sha256:962500dbd74500dcedbb3fa25ade51912e33fe06794fb2dc58b2432acf5ae344"

# Stage r12-waveb6 (served release): Wave B6.4 audited SM120 upgrades on top of r11-waveb5:
# MXFP8 W8A16 kSafeScale (UE8M0 [10,142] + E4M3 finite weight certification, fail-closed L2 wake,
# 8 MiB stream/capture-disjoint Split-K pool) + dedicated 2-warp M=1 GEMV + XOR-swizzled BM=32/64;
# 4-subslot chunk-pipelined bit-exact BF16 TP2 PCIe bulk AR (b=64 decode @ M>=48);
# MTP L40 atomic cache-only prefill; SM120 PTX cvt.rn.f16x2.e2m1x2 NVFP4 KV dequant;
# single-pass bit-packed unique-row BF16 Sparse-MQA prefill gather past 32K.
FROM r11-waveb5 AS r12-waveb6

ARG RECIPE_SOURCE=unset
ARG RECIPE_REVISION=unset

ENV FLAN_ML5_MXFP8_SAFE_SCALES=1 \
    FLAN_ML5_NVFP4_PTX_DEQUANT=1 \
    FLAN_ML5_NVFP4_PREFILL_COMPACT=1 \
    FLAN_ML5_NVFP4_PREFILL_COMPACT_MIN_TOKENS=128 \
    FLAN_ML5_NVFP4_PREFILL_COMPACT_MIN_SUBCHUNK=2048 \
    FLAN_ML5_MTP_CACHE_ONLY_PREFILL=1 \
    FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI=1 \
    FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI_ELEMS=147456 \
    FLAN_ML5_PCIE_BULK_AR_INT8_PREFILL=0 \
    FLAN_ML5_PCIE_BULK_AR_INT8_MIN_ELEMS=786432 \
    FLAN_ML5_PCIE_BULK_AR_INT8_SYMMETRIC=1

COPY SHA256SUMS /tmp/docker-src/SHA256SUMS
COPY csrc/mxfp8_smallm_sm120.cu /tmp/docker-src/csrc/mxfp8_smallm_sm120.cu
COPY csrc/pcie_tp2_bulk_ar.cu /tmp/docker-src/csrc/pcie_tp2_bulk_ar.cu
COPY patches/patch-waveb6.py /tmp/docker-src/patches/patch-waveb6.py

RUN cd /tmp/docker-src && grep -E ' (csrc/(mxfp8_smallm_sm120|pcie_tp2_bulk_ar)\.cu|patches/patch-waveb6\.py)$' SHA256SUMS | sha256sum -c -
RUN python3 - <<'PY'
import os, re, shutil, sys, sysconfig, tempfile
from torch.utils.cpp_extension import load

os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
dst = os.path.join(sysconfig.get_paths()["purelib"], "vllm/models/mistral/mistral_large5/nvidia")
spill_re = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
specs = [
    ("_flan_mxfp8_smallm_C", "/tmp/docker-src/csrc/mxfp8_smallm_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_pcie_tp2_bulk_C", "/tmp/docker-src/csrc/pcie_tp2_bulk_ar.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
]
for name, src, flags in specs:
    bdir = f"/tmp/b_{name}"
    os.makedirs(bdir, exist_ok=True)
    orig_out, orig_err = os.dup(1), os.dup(2)
    with tempfile.NamedTemporaryFile(mode="w+", delete=False) as tf:
        log_path = tf.name
    try:
        log_fd = os.open(log_path, os.O_WRONLY | os.O_TRUNC)
        os.dup2(log_fd, 1); os.dup2(log_fd, 2); os.close(log_fd)
        load(name=name, sources=[src], extra_cflags=["-O3", "-std=c++20"], extra_cuda_cflags=flags, build_directory=bdir, verbose=True)
    finally:
        sys.stdout.flush(); sys.stderr.flush()
        os.dup2(orig_out, 1); os.dup2(orig_err, 2); os.close(orig_out); os.close(orig_err)
        build_log = open(log_path, "r", errors="replace").read()
        os.unlink(log_path)
    matches = spill_re.findall(build_log)
    bad = [(i, int(a), int(b), int(c)) for i, (a, b, c) in enumerate(matches) if int(a) or int(b) or int(c)]
    if not matches or bad:
        raise RuntimeError(f"{name} ptxas spill check failed: matches={len(matches)} bad={bad}")
    shutil.copy2(os.path.join(bdir, f"{name}.so"), os.path.join(dst, f"{name}.so"))
PY
RUN python3 /tmp/docker-src/patches/patch-waveb6.py && \
    python3 /tmp/docker-src/patches/patch-waveb6.py && \
    rm -rf /tmp/b_* /tmp/docker-src

# ---------------------------------------------------------------------------
# Stage 4 (r13-waveb7): Wave B7.1 — persistent work-balanced SM120 4H FP8 MQA
# indexer, hybrid Split-K/streaming SM120 per-row top-k (persistent raw
# cudaMalloc workspace + self-resetting arrived[]), MXFP8 N>=256 guard, ptxas
# cutlass FITQ2 prefill TC, coalesced 256-word grammar bitmask, eager prefill
# Green-144 overlap, GDN MAX_GEMV_BATCH=4, and Target->MTP HBM embed reuse.
# ---------------------------------------------------------------------------
FROM r12-waveb6 AS r13-waveb7

ENV FLAN_ML5_NVFP4_PREFILL_COMPACT_MIN_SUBCHUNK=512 \
    FLAN_ML5_FAST_MXFP8_LARGE_M_MAX_ELEMS=12582912 \
    FLAN_ML5_GDP_MAX_GEMV_BATCH=4 \
    FLAN_ML5_PREFILL_GREEN_SM_COUNT=144 \
    FLAN_ML5_PCIE_BULK_AR_PREFILL_BLOCKS=26 \
    FLAN_ML5_INDEXER_NATIVE_NEXT_N=1 \
    FLAN_ML5_INDEXER_4H_SM120=1 \
    FLAN_ML5_INDEXER_4H_PREFILL_SM120=1 \
    FLAN_ML5_TOPK_SM120=1 \
    FLAN_ML5_MTP_PREFILL_REUSE_EMBED=1

COPY csrc/fp8_mqa_logits_4h_sm120.cu \
     csrc/mxfp8_smallm_sm120.cu \
     csrc/topk_per_row_sm120.cu \
     csrc/pcie_tp2_bulk_ar.cu \
     csrc/fitq2_ml5_prefill_tc.cu /tmp/docker-src/csrc/
COPY patches/patch-waveb7.py /tmp/docker-src/patches/patch-waveb7.py

RUN python3 - <<'PY'
import os, re, shutil, sys, sysconfig, tempfile
from torch.utils.cpp_extension import load
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
dst = os.path.join(sysconfig.get_paths()["purelib"], "vllm/models/mistral/mistral_large5/nvidia")
spill_re = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
specs = [
    ("_flan_fp8_mqa_4h_C", "/tmp/docker-src/csrc/fp8_mqa_logits_4h_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_mxfp8_smallm_C", "/tmp/docker-src/csrc/mxfp8_smallm_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_topk_per_row_C", "/tmp/docker-src/csrc/topk_per_row_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_pcie_tp2_bulk_C", "/tmp/docker-src/csrc/pcie_tp2_bulk_ar.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_fitq2_prefill_tc_C", "/tmp/docker-src/csrc/fitq2_ml5_prefill_tc.cu", ["-O3", "--use_fast_math", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
]
for name, src, flags in specs:
    bdir = f"/tmp/b_{name}"
    os.makedirs(bdir, exist_ok=True)
    orig_out, orig_err = os.dup(1), os.dup(2)
    with tempfile.NamedTemporaryFile(mode="w+", delete=False) as tf:
        log_path = tf.name
    try:
        log_fd = os.open(log_path, os.O_WRONLY | os.O_TRUNC)
        os.dup2(log_fd, 1); os.dup2(log_fd, 2); os.close(log_fd)
        load(name=name, sources=[src], extra_cflags=["-O3", "-std=c++20"], extra_cuda_cflags=flags, build_directory=bdir, verbose=True)
    finally:
        sys.stdout.flush(); sys.stderr.flush()
        os.dup2(orig_out, 1); os.dup2(orig_err, 2); os.close(orig_out); os.close(orig_err)
        build_log = open(log_path, "r", errors="replace").read()
        os.unlink(log_path)
    matches = spill_re.findall(build_log)
    bad = [(i, int(a), int(b), int(c)) for i, (a, b, c) in enumerate(matches) if int(a) or int(b) or int(c)]
    if not matches or bad:
        raise RuntimeError(f"{name} ptxas spill check failed: matches={len(matches)} bad={bad}")
    shutil.copy2(os.path.join(bdir, f"{name}.so"), os.path.join(dst, f"{name}.so"))
PY
RUN python3 - <<'PY'
import importlib.util, py_compile, sysconfig
from pathlib import Path
vllm_root = Path(sysconfig.get_paths()["purelib"]) / "vllm"
spec = importlib.util.spec_from_file_location("patch_waveb7", "/tmp/docker-src/patches/patch-waveb7.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
touched = mod.patch_all(vllm_root)
mod.patch_all(vllm_root)
for p in touched:
    py_compile.compile(str(p), doraise=True)
PY
RUN rm -rf /tmp/b_* /tmp/docker-src

# ---------------------------------------------------------------------------
# Stage 5 (r14-waveb8): Wave B8 — zero-fallback zero-D2H-sync bit-exact
# 256-bin distributed radix top_p/min_p/top_k sampler with TP-identical
# all_unseeded PRNG & any_explicit_seed() fix, transpose-free SM120 MXFP8
# W8A16 TC, TP=2 query-sharded sparse indexer via 4-subslot pipelined PCIe
# IPC all_gather_i32, MTP draft steps 1-2 top-k reuse, fused SM120 GDP
# prefill expand+gates+L2norm + odd-row chunk_fwd_o + eager gate_out skip,
# and rebalanced Green-112/128 SM split.
# ---------------------------------------------------------------------------
FROM r13-waveb7 AS r14-waveb8

ENV DO_NOT_TRACK=1 \
    VLLM_NO_USAGE_STATS=1 \
    VLLM_DO_NOT_TRACK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    FLAN_ML5_MOE_OVERLAP_GREEN_SM_COUNT=128 \
    FLAN_ML5_PREFILL_GREEN_SM_COUNT=112 \
    FLAN_ML5_TARGET_DIST_STOCHASTIC_SYNC_MIN_REQS=1 \
    FLAN_ML5_INDEXER_TP2_SHARD=1 \
    FLAN_ML5_INDEXER_TP2_SHARD_PREFILL_MIN_TOKENS=64 \
    FLAN_ML5_INDEXER_TP2_SHARD_DECODE_MIN_TOKENS=16 \
    FLAN_ML5_MTP_REUSE_DRAFT_TOPK=0 \
    FLAN_ML5_GDP_PREFILL_FUSED=1 \
    FLAN_ML5_GDP_PREFILL_ODD_O=1

COPY SHA256SUMS /tmp/docker-src/SHA256SUMS
COPY csrc/mxfp8_smallm_sm120.cu \
     csrc/pcie_tp2_bulk_ar.cu \
     csrc/gdp_prefill_sm120.cu /tmp/docker-src/csrc/
COPY patches/patch-waveb8.py /tmp/docker-src/patches/patch-waveb8.py
RUN cd /tmp/docker-src && grep -E ' (csrc/(mxfp8_smallm_sm120|pcie_tp2_bulk_ar|gdp_prefill_sm120)\.cu|patches/patch-waveb8\.py)$' SHA256SUMS | sha256sum -c -

RUN python3 - <<'PY'
import os, re, shutil, sys, sysconfig, tempfile
from torch.utils.cpp_extension import load
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
dst = os.path.join(sysconfig.get_paths()["purelib"], "vllm/models/mistral/mistral_large5/nvidia")
spill_re = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
specs = [
    ("_flan_mxfp8_smallm_C", "/tmp/docker-src/csrc/mxfp8_smallm_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_pcie_tp2_bulk_C", "/tmp/docker-src/csrc/pcie_tp2_bulk_ar.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_gdp_prefill_C", "/tmp/docker-src/csrc/gdp_prefill_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
]
for name, src, flags in specs:
    bdir = f"/tmp/b_{name}"
    os.makedirs(bdir, exist_ok=True)
    orig_out, orig_err = os.dup(1), os.dup(2)
    with tempfile.NamedTemporaryFile(mode="w+", delete=False) as tf:
        log_path = tf.name
    try:
        log_fd = os.open(log_path, os.O_WRONLY | os.O_TRUNC)
        os.dup2(log_fd, 1); os.dup2(log_fd, 2); os.close(log_fd)
        load(name=name, sources=[src], extra_cflags=["-O3", "-std=c++20"], extra_cuda_cflags=flags, build_directory=bdir, verbose=True)
    finally:
        sys.stdout.flush(); sys.stderr.flush()
        os.dup2(orig_out, 1); os.dup2(orig_err, 2); os.close(orig_out); os.close(orig_err)
        build_log = open(log_path, "r", errors="replace").read()
        os.unlink(log_path)
    matches = spill_re.findall(build_log)
    bad = [(i, int(a), int(b), int(c)) for i, (a, b, c) in enumerate(matches) if int(a) or int(b) or int(c)]
    if not matches or bad:
        raise RuntimeError(f"{name} ptxas spill check failed: matches={len(matches)} bad={bad}")
    shutil.copy2(os.path.join(bdir, f"{name}.so"), os.path.join(dst, f"{name}.so"))
PY
RUN python3 - <<'PY'
import importlib.util, py_compile, sysconfig
from pathlib import Path
vllm_root = Path(sysconfig.get_paths()["purelib"]) / "vllm"
spec = importlib.util.spec_from_file_location("patch_waveb8", "/tmp/docker-src/patches/patch-waveb8.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
touched = mod.patch_all(vllm_root)
mod.patch_all(vllm_root)
for p in touched:
    py_compile.compile(str(p), doraise=True)
PY
RUN rm -rf /tmp/b_* /tmp/docker-src

RUN python3 -c "import importlib.metadata as m, torch, vllm; import vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m as ml5; from vllm.models.mistral.mistral_large5.nvidia import _flan_gdp_prefill_C, _flan_mxfp8_smallm_C, _flan_pcie_tp2_bulk_C; print('vllm', m.version('vllm'), 'torch', torch.__version__, 'cuda', torch.version.cuda, 'ml5', ml5.__file__)"

LABEL org.opencontainers.image.title="nemochonk-vllm" \
      org.opencontainers.image.version="r14-waveb8" \
      org.opencontainers.image.source="$RECIPE_SOURCE" \
      org.opencontainers.image.revision="$RECIPE_REVISION" \
      org.opencontainers.image.base.digest="sha256:962500dbd74500dcedbb3fa25ade51912e33fe06794fb2dc58b2432acf5ae344"

# ---------------------------------------------------------------------------
# Stage 6 (r15-waveb9, served release): Wave B9+ — 100% bit-exact lossless
# SM120 BF12+CSR target lm_head (16-entry prmt LUT + lop3 + v8.b32 streaming
# + SMEM-fused CSR, -191.2 MiB/GPU, 1.35-1.41x vs cuBLAS BF16->FP32, L2 wake
# pointer-preserving), zero-SM Copy-Engine PCIe DMA + lossless BF12-wire
# AllReduce (32.4 GB/s effective over Gen5 x8 PCIe, auto-blocks 26/48/64,
# bulk min 49,152), native SM120 NVFP4 Sparse-MQA CUDA (eliminates Triton
# prefill compaction and all 21 DtoH syncs), 3-CTA/SM 3-stage cp.async
# 4-tile prefetch + 16-CTA parallel-routing FITQ 2.0 prefill TC, SM120
# MXFP8 M<=4 reg-direct streaming GEMV, delta-hist tail sampler, and
# rebalanced chunk=3072 / Green-96/128.
# ---------------------------------------------------------------------------
FROM r14-waveb8 AS r15-waveb9

ARG RECIPE_SOURCE=unset
ARG RECIPE_REVISION=unset

ENV DO_NOT_TRACK=1 \
    VLLM_NO_USAGE_STATS=1 \
    VLLM_DO_NOT_TRACK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    FLAN_ML5_BF12_LM_HEAD=1 \
    FLAN_ML5_SPARSE_MQA_NVFP4_CUDA=1 \
    FLAN_ML5_NVFP4_PREFILL_COMPACT=0 \
    FLAN_ML5_FAST_MXFP8_LARGE_M_MAX_ELEMS=18874368 \
    FLAN_ML5_TAIL_FAST_DELTA=1 \
    FLAN_ML5_PCIE_BULK_AR_MIN_ELEMS=49152 \
    FLAN_ML5_PCIE_BULK_AR_PREFER_OVER_FI_ELEMS=49152 \
    FLAN_ML5_PCIE_BULK_AR_PREFILL_BLOCKS="" \
    FLAN_ML5_PCIE_BULK_AR_DMA_BF12=1 \
    FLAN_ML5_PCIE_BULK_AR_DMA_BF12_MIN_ELEMS=786432 \
    FLAN_ML5_PCIE_BULK_AR_DMA=0 \
    FLAN_ML5_PCIE_BULK_AR_EXP12=0 \
    FLAN_ML5_PREFILL_GREEN_SM_COUNT=96 \
    FLAN_ML5_MOE_OVERLAP_GREEN_SM_COUNT=128

COPY SHA256SUMS /tmp/docker-src/SHA256SUMS
COPY csrc/mxfp8_smallm_sm120.cu \
     csrc/sparse_mqa_nvfp4_sm120.cu \
     csrc/bf12_csr_lm_head_sm120.cu \
     csrc/pcie_tp2_bulk_ar.cu \
     csrc/fitq2_ml5_prefill_tc.cu /tmp/docker-src/csrc/
COPY patches/patch-waveb9.py /tmp/docker-src/patches/patch-waveb9.py
RUN cd /tmp/docker-src && grep -E ' (csrc/(mxfp8_smallm_sm120|sparse_mqa_nvfp4_sm120|bf12_csr_lm_head_sm120|pcie_tp2_bulk_ar|fitq2_ml5_prefill_tc)\.cu|patches/patch-waveb9\.py)$' SHA256SUMS | sha256sum -c -

RUN python3 - <<'PY'
import os, re, shutil, sys, sysconfig, tempfile
from torch.utils.cpp_extension import load
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
dst = os.path.join(sysconfig.get_paths()["purelib"], "vllm/models/mistral/mistral_large5/nvidia")
spill_re = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
specs = [
    ("_flan_mxfp8_smallm_C", "/tmp/docker-src/csrc/mxfp8_smallm_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_sparse_mqa_nvfp4_C", "/tmp/docker-src/csrc/sparse_mqa_nvfp4_sm120.cu", ["-O3", "-std=c++20", "--use_fast_math", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_bf12_csr_lm_head_C", "/tmp/docker-src/csrc/bf12_csr_lm_head_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_pcie_tp2_bulk_C", "/tmp/docker-src/csrc/pcie_tp2_bulk_ar.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_fitq2_prefill_tc_C", "/tmp/docker-src/csrc/fitq2_ml5_prefill_tc.cu", ["-O3", "--use_fast_math", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
]
for name, src, flags in specs:
    bdir = f"/tmp/b_{name}"
    os.makedirs(bdir, exist_ok=True)
    orig_out, orig_err = os.dup(1), os.dup(2)
    with tempfile.NamedTemporaryFile(mode="w+", delete=False) as tf:
        log_path = tf.name
    try:
        log_fd = os.open(log_path, os.O_WRONLY | os.O_TRUNC)
        os.dup2(log_fd, 1); os.dup2(log_fd, 2); os.close(log_fd)
        load(name=name, sources=[src], extra_cflags=["-O3", "-std=c++20"], extra_cuda_cflags=flags, build_directory=bdir, verbose=True)
    finally:
        sys.stdout.flush(); sys.stderr.flush()
        os.dup2(orig_out, 1); os.dup2(orig_err, 2); os.close(orig_out); os.close(orig_err)
        build_log = open(log_path, "r", errors="replace").read()
        os.unlink(log_path)
    matches = spill_re.findall(build_log)
    bad = [(i, int(a), int(b), int(c)) for i, (a, b, c) in enumerate(matches) if int(a) or int(b) or int(c)]
    if not matches or bad:
        raise RuntimeError(f"{name} ptxas spill check failed: matches={len(matches)} bad={bad}")
    shutil.copy2(os.path.join(bdir, f"{name}.so"), os.path.join(dst, f"{name}.so"))
PY
RUN python3 - <<'PY'
import importlib.util, py_compile, sysconfig
from pathlib import Path
vllm_root = Path(sysconfig.get_paths()["purelib"]) / "vllm"
spec = importlib.util.spec_from_file_location("patch_waveb9", "/tmp/docker-src/patches/patch-waveb9.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
touched = mod.patch_all(vllm_root)
mod.patch_all(vllm_root)
for p in touched:
    py_compile.compile(str(p), doraise=True)
PY
RUN rm -rf /tmp/b_* /tmp/docker-src

RUN python3 -c "import importlib.metadata as m, torch, vllm; import vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m as ml5; from vllm.models.mistral.mistral_large5.nvidia import _flan_bf12_csr_lm_head_C, _flan_fitq2_prefill_tc_C, _flan_mxfp8_smallm_C, _flan_pcie_tp2_bulk_C, _flan_sparse_mqa_nvfp4_C; print('vllm', m.version('vllm'), 'torch', torch.__version__, 'cuda', torch.version.cuda, 'ml5', ml5.__file__)"

LABEL org.opencontainers.image.title="nemochonk-vllm" \
      org.opencontainers.image.version="r15-waveb9" \
      org.opencontainers.image.source="$RECIPE_SOURCE" \
      org.opencontainers.image.revision="$RECIPE_REVISION" \
      org.opencontainers.image.base.digest="sha256:962500dbd74500dcedbb3fa25ade51912e33fe06794fb2dc58b2432acf5ae344"

# ---------------------------------------------------------------------------
# Stage 7 (r16-waveb10, served release): Wave B10 — 1-pass streaming fused
# 4-head FP8 indexer + exact top-2048 prefill (Sinks+Recency+RTL geometric
# slabs + hardened 4-row/CTA pipelined fixup, zero out_logits allocation,
# -209.5 MiB/GPU peak scratch, 3.56x faster @ 1M), SM120 PCIe-IPC & CE-DMA
# BF12 fused AllReduce + native BF16 S=3 wide-residual write/read + RMSNorm
# (+ MXFP8 quant) across all 72/72 decode & prefill sites (zero SM pinning
# on dma2_bf12_pack), 4-CTA/SM non-persistent FITQ 2.0 v3-TC decode (M>=4) +
# v2 M=1 8-way unroll + unified FITQ2 prefill chunk=3072, 100% native SM120
# NVFP4 Sparse-MQA prefill (WS_ROWS=1, -32 MiB/GPU, 0 Triton fallback),
# 256-bit v8.b32 MXFP8 small-M TC + single-launch v8.b32 BF16 router+topk,
# and GDP NH=3 compact_q prefill + chunk_fwd_kernel_o_last_step.
# ---------------------------------------------------------------------------
FROM r15-waveb9 AS r16-waveb10

ARG RECIPE_SOURCE=unset
ARG RECIPE_REVISION=unset

ENV DO_NOT_TRACK=1 \
    VLLM_NO_USAGE_STATS=1 \
    VLLM_DO_NOT_TRACK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    FLAN_ML5_FITQ2_PREFILL_CHUNK=3072 \
    FLAN_ML5_FITQ2_V3_MIN_M=4 \
    FLAN_ML5_FITQ2_V3_TC_MIN_M=4 \
    FLAN_ML5_NVFP4_PREFILL_WS_ROWS=1 \
    FLAN_ML5_PCIE_FUSED_AR_WIDE=1 \
    FLAN_ML5_INDEXER_4H_FUSED_TOPK=1 \
    FLAN_ML5_INDEXER_4H_FUSED_TOPK_MIN_KV=49152

COPY SHA256SUMS /tmp/docker-src/SHA256SUMS
COPY csrc/fitq2_ml5_moe_v2.cu \
     csrc/fitq2_ml5_moe_v3.cu \
     csrc/bf16_router_topk_sm120.cu \
     csrc/mxfp8_smallm_sm120.cu \
     csrc/pcie_tp2_bulk_ar.cu \
     csrc/fp8_mqa_logits_4h_sm120.cu \
     csrc/gdp_prefill_sm120.cu /tmp/docker-src/csrc/
COPY patches/patch-waveb10.py /tmp/docker-src/patches/patch-waveb10.py
RUN cd /tmp/docker-src && grep -E ' (csrc/(fitq2_ml5_moe_v2|fitq2_ml5_moe_v3|bf16_router_topk_sm120|mxfp8_smallm_sm120|pcie_tp2_bulk_ar|fp8_mqa_logits_4h_sm120|gdp_prefill_sm120)\.cu|patches/patch-waveb10\.py)$' SHA256SUMS | sha256sum -c -

RUN python3 - <<'PY'
import concurrent.futures, json, os, re, shutil, subprocess, sys, sysconfig
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
dst = os.path.join(sysconfig.get_paths()["purelib"], "vllm/models/mistral/mistral_large5/nvidia")
spill_re = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
specs = [
    ("_flan_fitq2_ml5_C", "/tmp/docker-src/csrc/fitq2_ml5_moe_v2.cu", ["-O3", "--use_fast_math", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_fitq2_ml5_v3_C", "/tmp/docker-src/csrc/fitq2_ml5_moe_v3.cu", ["-O3", "--use_fast_math", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_bf16_router_C", "/tmp/docker-src/csrc/bf16_router_topk_sm120.cu", ["-O3", "--use_fast_math", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_mxfp8_smallm_C", "/tmp/docker-src/csrc/mxfp8_smallm_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_pcie_tp2_bulk_C", "/tmp/docker-src/csrc/pcie_tp2_bulk_ar.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_fp8_mqa_4h_C", "/tmp/docker-src/csrc/fp8_mqa_logits_4h_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_gdp_prefill_C", "/tmp/docker-src/csrc/gdp_prefill_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
]
WORKER = """
import json, os, sys
from torch.utils.cpp_extension import load
name, src, flags, bdir = json.loads(sys.argv[1])
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
os.makedirs(bdir, exist_ok=True)
load(name=name, sources=[src], extra_cflags=["-O3", "-std=c++20"], extra_cuda_cflags=flags, build_directory=bdir, verbose=True)
"""
def build_one(spec):
    name, src, flags = spec
    bdir = f"/tmp/b_{name}"
    p = subprocess.run([sys.executable, "-c", WORKER, json.dumps([name, src, flags, bdir])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return name, bdir, p.returncode, p.stdout
with concurrent.futures.ThreadPoolExecutor(max_workers=len(specs)) as ex:
    results = list(ex.map(build_one, specs))
for name, bdir, rc, log in results:
    if rc != 0:
        raise RuntimeError(f"{name} build failed:\n{log}")
    matches = spill_re.findall(log)
    bad = [(i, int(a), int(b), int(c)) for i, (a, b, c) in enumerate(matches) if int(a) or int(b) or int(c)]
    if not matches or bad:
        raise RuntimeError(f"{name} ptxas spill check failed: matches={len(matches)} bad={bad}")
    shutil.copy2(os.path.join(bdir, f"{name}.so"), os.path.join(dst, f"{name}.so"))
PY
RUN python3 - <<'PY'
import importlib.util, py_compile, sysconfig
from pathlib import Path
vllm_root = Path(sysconfig.get_paths()["purelib"]) / "vllm"
spec = importlib.util.spec_from_file_location("patch_waveb10", "/tmp/docker-src/patches/patch-waveb10.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
touched = mod.patch_all(vllm_root)
mod.patch_all(vllm_root)
for p in touched:
    py_compile.compile(str(p), doraise=True)
PY
RUN rm -rf /tmp/b_* /tmp/docker-src

RUN python3 -c "import importlib.metadata as m, torch, vllm; import vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m as ml5; from vllm.models.mistral.mistral_large5.nvidia import _flan_bf16_router_C, _flan_fitq2_ml5_C, _flan_fitq2_ml5_v3_C, _flan_fp8_mqa_4h_C, _flan_gdp_prefill_C, _flan_mxfp8_smallm_C, _flan_pcie_tp2_bulk_C; print('vllm', m.version('vllm'), 'torch', torch.__version__, 'cuda', torch.version.cuda, 'ml5', ml5.__file__)"

LABEL org.opencontainers.image.title="nemochonk-vllm" \
      org.opencontainers.image.version="r16-waveb10" \
      org.opencontainers.image.source="$RECIPE_SOURCE" \
      org.opencontainers.image.revision="$RECIPE_REVISION" \
      org.opencontainers.image.base.digest="sha256:962500dbd74500dcedbb3fa25ade51912e33fe06794fb2dc58b2432acf5ae344"

# ---------------------------------------------------------------------------
# Stage 8 (r17-waveb11, served release): Wave B11 — FlashInfer CUTLASS
# mm_mxfp8 per-device autotuner across all 209 prefill GEMMs (including
# QuantizedActivation calls, cached per rank, -27.0 ms/chunk), generalized
# SM120 256-bit v8.b32 MXFP8 W8A16 decode for BM=16/32/64 & 170-SM grid
# saturation (zero Split-K on served shapes), async cross-sublayer prefill
# CE-DMA Pair A (routed MoE overlapped with shared experts) & Pair B
# (shared_output overlapped with routed norm+up_proj), uncapped 2-CTA/SM
# dma2_bf12_unpack (1,550 GB/s), 3x21-bit packed tp2_all_gather_i32 (-33%
# wire), fused decode routed-MoE AR+RMSNorm (0 ULP bit-exact), zero-alloc
# K-parallel 3-stage indexer overflow fixup/merge + 1-wave 128T slab_prune
# + L2-capped wave-snapped schedule, single-launch fused BF16 router+topk
# (M<=8 & M=33..64), and rebalanced CUDA Green Contexts (144 decode / 128
# prefill SMs).
# ---------------------------------------------------------------------------
FROM r16-waveb10 AS r17-waveb11

ARG RECIPE_SOURCE=unset
ARG RECIPE_REVISION=unset

ENV DO_NOT_TRACK=1 \
    VLLM_NO_USAGE_STATS=1 \
    VLLM_DO_NOT_TRACK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    FLAN_ML5_MXFP8_AUTOTUNE=1 \
    FLAN_ML5_PCIE_PACKED_AG=1 \
    FLAN_ML5_PCIE_FUSED_ROUTED_AR_NORM=1 \
    FLAN_ML5_PCIE_ASYNC_PREFILL_DMA=1 \
    FLAN_ML5_DMA_UNPACK_WIDE_MAX_CTAS=256 \
    FLAN_ML5_MOE_OVERLAP_GREEN_SM_COUNT=144 \
    FLAN_ML5_PREFILL_GREEN_SM_COUNT=128

COPY SHA256SUMS /tmp/docker-src/SHA256SUMS
COPY csrc/mxfp8_smallm_sm120.cu \
     csrc/pcie_tp2_bulk_ar.cu \
     csrc/fp8_mqa_logits_4h_sm120.cu \
     csrc/bf16_router_topk_sm120.cu /tmp/docker-src/csrc/
COPY patches/patch-waveb11.py /tmp/docker-src/patches/patch-waveb11.py
RUN cd /tmp/docker-src && grep -E ' (csrc/(mxfp8_smallm_sm120|pcie_tp2_bulk_ar|fp8_mqa_logits_4h_sm120|bf16_router_topk_sm120)\.cu|patches/patch-waveb11\.py)$' SHA256SUMS | sha256sum -c -

RUN python3 - <<'PY'
import concurrent.futures, json, os, re, shutil, subprocess, sys, sysconfig
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
dst = os.path.join(sysconfig.get_paths()["purelib"], "vllm/models/mistral/mistral_large5/nvidia")
spill_re = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
specs = [
    ("_flan_mxfp8_smallm_C", "/tmp/docker-src/csrc/mxfp8_smallm_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_pcie_tp2_bulk_C", "/tmp/docker-src/csrc/pcie_tp2_bulk_ar.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_fp8_mqa_4h_C", "/tmp/docker-src/csrc/fp8_mqa_logits_4h_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_bf16_router_C", "/tmp/docker-src/csrc/bf16_router_topk_sm120.cu", ["-O3", "--use_fast_math", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
]
WORKER = """
import json, os, sys
from torch.utils.cpp_extension import load
name, src, flags, bdir = json.loads(sys.argv[1])
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
os.makedirs(bdir, exist_ok=True)
load(name=name, sources=[src], extra_cflags=["-O3", "-std=c++20"], extra_cuda_cflags=flags, build_directory=bdir, verbose=True)
"""
def build_one(spec):
    name, src, flags = spec
    bdir = f"/tmp/b_{name}"
    p = subprocess.run([sys.executable, "-c", WORKER, json.dumps([name, src, flags, bdir])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return name, bdir, p.returncode, p.stdout
with concurrent.futures.ThreadPoolExecutor(max_workers=len(specs)) as ex:
    results = list(ex.map(build_one, specs))
for name, bdir, rc, log in results:
    if rc != 0:
        raise RuntimeError(f"{name} build failed:\n{log}")
    matches = spill_re.findall(log)
    bad = [(i, int(a), int(b), int(c)) for i, (a, b, c) in enumerate(matches) if int(a) or int(b) or int(c)]
    if not matches or bad:
        raise RuntimeError(f"{name} ptxas spill check failed: matches={len(matches)} bad={bad}")
    shutil.copy2(os.path.join(bdir, f"{name}.so"), os.path.join(dst, f"{name}.so"))
PY
RUN python3 - <<'PY'
import importlib.util, py_compile, sysconfig
from pathlib import Path
vllm_root = Path(sysconfig.get_paths()["purelib"]) / "vllm"
spec = importlib.util.spec_from_file_location("patch_waveb11", "/tmp/docker-src/patches/patch-waveb11.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
touched = mod.patch_all(vllm_root)
mod.patch_all(vllm_root)
for p in touched:
    py_compile.compile(str(p), doraise=True)
PY
RUN rm -rf /tmp/b_* /tmp/docker-src

RUN python3 -c "import importlib.metadata as m, torch, vllm; import vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m as ml5; from vllm.models.mistral.mistral_large5.nvidia import _flan_bf16_router_C, _flan_fp8_mqa_4h_C, _flan_mxfp8_smallm_C, _flan_pcie_tp2_bulk_C; print('vllm', m.version('vllm'), 'torch', torch.__version__, 'cuda', torch.version.cuda, 'ml5', ml5.__file__)"

LABEL org.opencontainers.image.title="nemochonk-vllm" \
      org.opencontainers.image.version="r17-waveb11" \
      org.opencontainers.image.source="$RECIPE_SOURCE" \
      org.opencontainers.image.revision="$RECIPE_REVISION" \
      org.opencontainers.image.base.digest="sha256:962500dbd74500dcedbb3fa25ade51912e33fe06794fb2dc58b2432acf5ae344"

# ---------------------------------------------------------------------------
# Stage 9 (r18-waveb12): Wave B12 — single-kernel persistent fused FITQ 2.0
# v3 decode (61 regs, 4-stage K-ring + PDL, MIN_M=8), FITQ 2.0 B12 prefill TC
# (B-decode-before-A-wait + 8-bit mb_mask + 3-buf retired-slab epilogue),
# Sparse-MQA PTX 9.2 BF16x2 direct dequant (0-ULP), SM120 GDP prefill 5A
# (conv1d+expand+L2norm) & 5B+ (kkt+inv+recompute_wu) + cached chunk_indices
# + exact gdp_decode_prep SPLIT_K=12, PCIe TP2 BUF_MIB=16 2-slot FIFO async
# CE-DMA + 2-microbatch prefill ping-pong + fused decode MTP AR+RMSNorm, and
# MXFP8 LARGE_M_MAX_ELEMS=28311552.
# ---------------------------------------------------------------------------
FROM r17-waveb11 AS r18-waveb12

ARG RECIPE_SOURCE=unset
ARG RECIPE_REVISION=unset

ENV DO_NOT_TRACK=1 \
    VLLM_NO_USAGE_STATS=1 \
    VLLM_DO_NOT_TRACK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    FLAN_ML5_FAST_MXFP8_GEMV=1 \
    FLAN_ML5_FAST_MXFP8_LARGE_M_MAX_ELEMS=28311552 \
    FLAN_ML5_MXFP8_B12_M64_MODE=0 \
    FLAN_ML5_MXFP8_B12_M16_MODE=0 \
    FLAN_ML5_MXFP8_B12_M32_MODE=0 \
    FLAN_ML5_FITQ2_V3_FUSED_PERSIST=1 \
    FLAN_ML5_FITQ2_V3_FUSED_PERSIST_MIN_M=8 \
    FLAN_ML5_FITQ2_V3_PDL=1 \
    FLAN_ML5_FITQ2_PREFILL_B12=1 \
    FLAN_ML5_INDEXER_4H_BMQ64=0 \
    FLAN_ML5_INDEXER_PRUNE_DEFER_MARGIN=64 \
    FLAN_ML5_SMQA_FAST_DEQUANT=1 \
    FLAN_ML5_GDP_PREFILL_B12_CONV=1 \
    FLAN_ML5_GDP_PREFILL_B12_WY_MODE=2 \
    FLAN_ML5_GDP_PREP_EXACT_SPLITK=1 \
    FLAN_ML5_PCIE_BULK_BUF_MIB=16 \
    FLAN_ML5_PCIE_PREFILL_PINGPONG=1 \
    FLAN_ML5_PCIE_FUSED_MTP_AR_NORM=1

COPY SHA256SUMS /tmp/docker-src/SHA256SUMS
COPY csrc/mxfp8_smallm_sm120.cu \
     csrc/fitq2_ml5_moe_v3.cu \
     csrc/fitq2_ml5_prefill_tc.cu \
     csrc/fp8_mqa_logits_4h_sm120.cu \
     csrc/sparse_mqa_nvfp4_sm120.cu \
     csrc/gdp_prefill_sm120.cu \
     csrc/pcie_tp2_bulk_ar.cu /tmp/docker-src/csrc/
COPY patches/patch-waveb12.py /tmp/docker-src/patches/patch-waveb12.py
RUN cd /tmp/docker-src && grep -E ' (csrc/(mxfp8_smallm_sm120|fitq2_ml5_moe_v3|fitq2_ml5_prefill_tc|fp8_mqa_logits_4h_sm120|sparse_mqa_nvfp4_sm120|gdp_prefill_sm120|pcie_tp2_bulk_ar)\.cu|patches/patch-waveb12\.py)$' SHA256SUMS | sha256sum -c -

RUN python3 - <<'PY'
import concurrent.futures, json, os, re, shutil, subprocess, sys, sysconfig
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
dst = os.path.join(sysconfig.get_paths()["purelib"], "vllm/models/mistral/mistral_large5/nvidia")
spill_re = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
specs = [
    ("_flan_mxfp8_smallm_C", "/tmp/docker-src/csrc/mxfp8_smallm_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_fitq2_ml5_v3_C", "/tmp/docker-src/csrc/fitq2_ml5_moe_v3.cu", ["-O3", "--use_fast_math", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_fitq2_prefill_tc_C", "/tmp/docker-src/csrc/fitq2_ml5_prefill_tc.cu", ["-O3", "--use_fast_math", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_fp8_mqa_4h_C", "/tmp/docker-src/csrc/fp8_mqa_logits_4h_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_sparse_mqa_nvfp4_C", "/tmp/docker-src/csrc/sparse_mqa_nvfp4_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_gdp_prefill_C", "/tmp/docker-src/csrc/gdp_prefill_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_pcie_tp2_bulk_C", "/tmp/docker-src/csrc/pcie_tp2_bulk_ar.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
]
WORKER = """
import json, os, sys
from torch.utils.cpp_extension import load
name, src, flags, bdir = json.loads(sys.argv[1])
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
os.makedirs(bdir, exist_ok=True)
load(name=name, sources=[src], extra_cflags=["-O3", "-std=c++20"], extra_cuda_cflags=flags, build_directory=bdir, verbose=True)
"""
def build_one(spec):
    name, src, flags = spec
    bdir = f"/tmp/b_{name}"
    p = subprocess.run([sys.executable, "-c", WORKER, json.dumps([name, src, flags, bdir])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return name, bdir, p.returncode, p.stdout
with concurrent.futures.ThreadPoolExecutor(max_workers=len(specs)) as ex:
    results = list(ex.map(build_one, specs))
for name, bdir, rc, log in results:
    if rc != 0:
        raise RuntimeError(f"{name} build failed:\n{log}")
    matches = spill_re.findall(log)
    bad = [(i, int(a), int(b), int(c)) for i, (a, b, c) in enumerate(matches) if int(a) or int(b) or int(c)]
    if not matches or bad:
        raise RuntimeError(f"{name} ptxas spill check failed: matches={len(matches)} bad={bad}")
    shutil.copy2(os.path.join(bdir, f"{name}.so"), os.path.join(dst, f"{name}.so"))
PY
RUN python3 - <<'PY'
import importlib.util, py_compile, sysconfig
from pathlib import Path
vllm_root = Path(sysconfig.get_paths()["purelib"]) / "vllm"
spec = importlib.util.spec_from_file_location("patch_waveb12", "/tmp/docker-src/patches/patch-waveb12.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
touched = mod.patch_all(vllm_root)
mod.patch_all(vllm_root)
for p in touched:
    py_compile.compile(str(p), doraise=True)
PY
RUN rm -rf /tmp/b_* /tmp/docker-src

RUN python3 -c "import importlib.metadata as m, torch, vllm; from vllm.models.mistral.mistral_large5.nvidia import _flan_fitq2_ml5_v3_C, _flan_fitq2_prefill_tc_C, _flan_fp8_mqa_4h_C, _flan_gdp_prefill_C, _flan_mxfp8_smallm_C, _flan_pcie_tp2_bulk_C, _flan_sparse_mqa_nvfp4_C; print('vllm', m.version('vllm'), 'torch', torch.__version__, 'r18-waveb12 ok')"

LABEL org.opencontainers.image.title="nemochonk-vllm" \
      org.opencontainers.image.version="r18-waveb12" \
      org.opencontainers.image.source="$RECIPE_SOURCE" \
      org.opencontainers.image.revision="$RECIPE_REVISION" \
      org.opencontainers.image.base.digest="sha256:962500dbd74500dcedbb3fa25ade51912e33fe06794fb2dc58b2432acf5ae344"

# ---------------------------------------------------------------------------
# Stage 10 (r19-waveb13): Wave B13 — direct paged FP8 4H indexer prefill
# (_flan_fp8_mqa_4h_paged_C: single-barrier 3-stage cp.async + ldmatrix.x4 +
# L<=2048 short-context bypass, +216 MiB/GPU VRAM), Sparse-MQA Packed-K
# 29 KiB SMEM (3 CTAs/SM prefill-only), indexer-before-QKV + overlapped
# local-shard Sparse-MQA with deferred tp2_all_gather_i32_packed, replicated
# CPU-pinned embedding, direct FP32 FITQ 2.0 v3 -> ws.ar_f32_to_bf16_rmsnorm,
# fused MTP MoE AR+RMSNorm, Track 4 fused MXFP8 epilogue direct peer store
# (MIN_M=24, 32 o_proj + 4 dense w2), SM120 PTX 9.2 cvt.rn.bf16x2.e4m3x2,
# and M16_MODE=1 / PF_GREEN=128 / DEC_GREEN=144.
# ---------------------------------------------------------------------------
FROM r18-waveb12 AS r19-waveb13

ARG RECIPE_SOURCE=unset
ARG RECIPE_REVISION=unset

ENV DO_NOT_TRACK=1 \
    VLLM_NO_USAGE_STATS=1 \
    VLLM_DO_NOT_TRACK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    FLAN_ML5_MOE_OVERLAP_GREEN_SM_COUNT=144 \
    FLAN_ML5_PREFILL_GREEN_SM_COUNT=128 \
    FLAN_ML5_MXFP8_B12_M16_MODE=1 \
    FLAN_ML5_INDEXER_4H_PAGED_PREFILL=1 \
    FLAN_ML5_INDEXER_4H_PAGED_LDM=1 \
    FLAN_ML5_INDEXER_SHORT_CTX_BYPASS=1 \
    FLAN_ML5_SMQA_PACKED_K=1 \
    FLAN_ML5_SMQA_LOCAL_AG_OVERLAP=1 \
    FLAN_ML5_SMQA_INDEXER_BEFORE_QKV=1 \
    FLAN_ML5_CPU_EMBED_REPLICATED=1 \
    FLAN_ML5_FITQ2_V3_FP32_OUT=1 \
    FLAN_ML5_MTP_FUSE_MOE_AR=1 \
    FLAN_ML5_MXFP8_EPILOGUE_PEER_STORE=1 \
    FLAN_ML5_MXFP8_EPILOGUE_PEER_MIN_M=24

COPY SHA256SUMS /tmp/docker-src/SHA256SUMS
COPY csrc/fp8_mqa_4h_paged_prefill_sm120.cu \
     csrc/sparse_mqa_nvfp4_sm120.cu \
     csrc/fitq2_ml5_moe_v3.cu \
     csrc/mxfp8_smallm_sm120.cu \
     csrc/pcie_tp2_bulk_ar.cu /tmp/docker-src/csrc/
COPY patches/patch-waveb13.py /tmp/docker-src/patches/patch-waveb13.py
RUN cd /tmp/docker-src && grep -E ' (csrc/(fp8_mqa_4h_paged_prefill_sm120|sparse_mqa_nvfp4_sm120|fitq2_ml5_moe_v3|mxfp8_smallm_sm120|pcie_tp2_bulk_ar)\.cu|patches/patch-waveb13\.py)$' SHA256SUMS | sha256sum -c -

RUN python3 - <<'PY'
import concurrent.futures, json, os, re, shutil, subprocess, sys, sysconfig
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
dst = os.path.join(sysconfig.get_paths()["purelib"], "vllm/models/mistral/mistral_large5/nvidia")
spill_re = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
specs = [
    ("_flan_fp8_mqa_4h_paged_C", "/tmp/docker-src/csrc/fp8_mqa_4h_paged_prefill_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_sparse_mqa_nvfp4_C", "/tmp/docker-src/csrc/sparse_mqa_nvfp4_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_fitq2_ml5_v3_C", "/tmp/docker-src/csrc/fitq2_ml5_moe_v3.cu", ["-O3", "--use_fast_math", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_mxfp8_smallm_C", "/tmp/docker-src/csrc/mxfp8_smallm_sm120.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
    ("_flan_pcie_tp2_bulk_C", "/tmp/docker-src/csrc/pcie_tp2_bulk_ar.cu", ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]),
]
WORKER = """
import json, os, sys
from torch.utils.cpp_extension import load
name, src, flags, bdir = json.loads(sys.argv[1])
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
os.makedirs(bdir, exist_ok=True)
load(name=name, sources=[src], extra_cflags=["-O3", "-std=c++20"], extra_cuda_cflags=flags, build_directory=bdir, verbose=True)
"""
def build_one(spec):
    name, src, flags = spec
    bdir = f"/tmp/b_{name}"
    p = subprocess.run([sys.executable, "-c", WORKER, json.dumps([name, src, flags, bdir])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return name, bdir, p.returncode, p.stdout
with concurrent.futures.ThreadPoolExecutor(max_workers=len(specs)) as ex:
    results = list(ex.map(build_one, specs))
for name, bdir, rc, log in results:
    if rc != 0:
        raise RuntimeError(f"{name} build failed:\n{log}")
    matches = spill_re.findall(log)
    bad = [(i, int(a), int(b), int(c)) for i, (a, b, c) in enumerate(matches) if int(a) or int(b) or int(c)]
    if not matches or bad:
        raise RuntimeError(f"{name} ptxas spill check failed: matches={len(matches)} bad={bad}")
    shutil.copy2(os.path.join(bdir, f"{name}.so"), os.path.join(dst, f"{name}.so"))
PY
RUN python3 - <<'PY'
import importlib.util, py_compile, sysconfig
from pathlib import Path
vllm_root = Path(sysconfig.get_paths()["purelib"]) / "vllm"
spec = importlib.util.spec_from_file_location("patch_waveb13", "/tmp/docker-src/patches/patch-waveb13.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
touched = mod.patch_all(vllm_root)
mod.patch_all(vllm_root)
for p in touched:
    py_compile.compile(str(p), doraise=True)
PY
RUN rm -rf /tmp/b_* /tmp/docker-src

RUN python3 -c "import importlib.metadata as m, torch, vllm; from vllm.models.mistral.mistral_large5.nvidia import _flan_fitq2_ml5_v3_C, _flan_fp8_mqa_4h_paged_C, _flan_mxfp8_smallm_C, _flan_pcie_tp2_bulk_C, _flan_sparse_mqa_nvfp4_C; print('vllm', m.version('vllm'), 'torch', torch.__version__, 'r19-waveb13 ok')"

LABEL org.opencontainers.image.title="nemochonk-vllm" \
      org.opencontainers.image.version="r19-waveb13" \
      org.opencontainers.image.source="$RECIPE_SOURCE" \
      org.opencontainers.image.revision="$RECIPE_REVISION" \
      org.opencontainers.image.base.digest="sha256:962500dbd74500dcedbb3fa25ade51912e33fe06794fb2dc58b2432acf5ae344"

# ---------------------------------------------------------------------------
# Stage 11 (r20-waveb14, served release): Wave B14 Track 4B — completes
# 72/72 (100%) fused MXFP8 epilogue direct peer-store coverage via Aux Slot 1
# (+4 MiB double-buffered offset inside the existing 16 MiB PCIe workspace,
# 0 B extra VRAM) covering all 28 MoE shared_experts.w2 -> wide_norm calls
# (MIN_M=24, PCIe latency hidden behind ar_f32_to_bf16_rmsnorm + up_proj)
# plus Dynamo-safe mistral_large5_attn_only_tail covering all 8 attention-only
# GDN o_proj -> wide_norm layers.
# ---------------------------------------------------------------------------
FROM r19-waveb13 AS r20-waveb14

ARG RECIPE_SOURCE=unset
ARG RECIPE_REVISION=unset

ENV DO_NOT_TRACK=1 \
    VLLM_NO_USAGE_STATS=1 \
    VLLM_DO_NOT_TRACK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    FLAN_ML5_MXFP8_SHARED_W2_PEER_STORE=1 \
    FLAN_ML5_MXFP8_SHARED_W2_PEER_MIN_M=24 \
    FLAN_ML5_MXFP8_ATTN_ONLY_PEER_STORE=1

COPY SHA256SUMS /tmp/docker-src/SHA256SUMS
COPY csrc/pcie_tp2_bulk_ar.cu /tmp/docker-src/csrc/pcie_tp2_bulk_ar.cu
COPY patches/patch-waveb14.py /tmp/docker-src/patches/patch-waveb14.py
RUN cd /tmp/docker-src && grep -E ' (csrc/pcie_tp2_bulk_ar\.cu|patches/patch-waveb14\.py)$' SHA256SUMS | sha256sum -c -

RUN python3 - <<'PY'
import json, os, re, shutil, subprocess, sys, sysconfig
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
dst = os.path.join(sysconfig.get_paths()["purelib"], "vllm/models/mistral/mistral_large5/nvidia")
spill_re = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
name = "_flan_pcie_tp2_bulk_C"
src = "/tmp/docker-src/csrc/pcie_tp2_bulk_ar.cu"
flags = ["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas=-v"]
bdir = f"/tmp/b_{name}"
WORKER = """
import json, os, sys
from torch.utils.cpp_extension import load
name, src, flags, bdir = json.loads(sys.argv[1])
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
os.makedirs(bdir, exist_ok=True)
load(name=name, sources=[src], extra_cflags=["-O3", "-std=c++20"], extra_cuda_cflags=flags, build_directory=bdir, verbose=True)
"""
p = subprocess.run([sys.executable, "-c", WORKER, json.dumps([name, src, flags, bdir])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
if p.returncode != 0:
    raise RuntimeError(f"{name} build failed:\n{p.stdout}")
matches = spill_re.findall(p.stdout)
bad = [(i, int(a), int(b), int(c)) for i, (a, b, c) in enumerate(matches) if int(a) or int(b) or int(c)]
if not matches or bad:
    raise RuntimeError(f"{name} ptxas spill check failed: matches={len(matches)} bad={bad}")
shutil.copy2(os.path.join(bdir, f"{name}.so"), os.path.join(dst, f"{name}.so"))
PY
RUN python3 - <<'PY'
import importlib.util, py_compile, sysconfig
from pathlib import Path
vllm_root = Path(sysconfig.get_paths()["purelib"]) / "vllm"
spec = importlib.util.spec_from_file_location("patch_waveb14", "/tmp/docker-src/patches/patch-waveb14.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
touched = mod.patch_all(vllm_root)
mod.patch_all(vllm_root)
for p in touched:
    py_compile.compile(str(p), doraise=True)
PY
RUN rm -rf /tmp/b_* /tmp/docker-src

RUN python3 -c "import importlib.metadata as m, torch, vllm; from vllm.models.mistral.mistral_large5.nvidia import _flan_fp8_mqa_4h_paged_C, _flan_pcie_tp2_bulk_C; assert hasattr(torch.ops.vllm, 'mistral_large5_attn_only_tail'); print('vllm', m.version('vllm'), 'torch', torch.__version__, 'r20-waveb14 ok')"

LABEL org.opencontainers.image.title="nemochonk-vllm" \
      org.opencontainers.image.version="r20-waveb14" \
      org.opencontainers.image.source="$RECIPE_SOURCE" \
      org.opencontainers.image.revision="$RECIPE_REVISION" \
      org.opencontainers.image.base.digest="sha256:962500dbd74500dcedbb3fa25ade51912e33fe06794fb2dc58b2432acf5ae344"
