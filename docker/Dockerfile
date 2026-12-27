# SPDX-License-Identifier: MIT
# Mistral 5 NemoChonk-Nano-95B-A7B on two RTX 5090s (TP=2, SM120): multi-stage serving image.
# `docker build docker/` builds the final stage (`r11-waveb5`), the served release; earlier targets
# (`day0`, `r2-fitq2`, `r4-waveb1`, `r5-waveb2`, `r6-waveb3`, `r7-waveb4`) stay reproducible and
# `r2-fitq2` is the rollback target.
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

# Stage r11-waveb5 (served release): all 4 final sm_120a CUDA extensions (88/88 kernels, 0 spills),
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
