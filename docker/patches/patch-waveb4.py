#!/usr/bin/env python3
"""Wave B4 lossless runtime optimizations on top of nemochonk-vllm:r6-waveb3 + patch-mxfp8-lmhead.py.

Idempotent, env-gated patch script implementing five 100%-lossless runtime patches
for Mistral 5 NemoChonk-Nano-95B-A7B on flan (2x RTX 5090, SM120, TP=2, MTP=3,
NVFP4 288B KV, Level 2 sleep/wake):

1. Rank 1 — Fix `RoutedMoEOverlap` x `ipc_tp2_remote_push_kernel` SM-queue livelock
   (`routed_moe_overlap.py`):
   - `FLAN_ML5_MOE_OVERLAP_HIGH_PRIO_SIDE` (default "1"): allocate the overlap side
     stream with `torch.cuda.Stream(priority=-1)` so small communication / shared-branch
     kernels are never starved behind multi-wave `fitq2` CTAs.
   - `FLAN_ML5_MOE_OVERLAP_MAX_TOKENS` default bumped to "64" (per live flan A/B:
     +20% at c8, +12% at c16 vs OVL=16; still env-overridable for sweeps).
   - `FLAN_ML5_MOE_OVERLAP_SIDE_AR_MAX_TOKENS` default "16" (env-overridable, also
     honored when a JSON policy file is present).

2. Rank 5 — 100%-Exact Target-Verify Greedy Local-Argmax Fast-Path
   (`logits_processor.py`, `model_runner.py`, `mtp.py`):
   - `FLAN_ML5_TARGET_GREEDY_LOCAL_ARGMAX` (default "1"): strictly fail-closed fast
     path in `GPUModelRunner.sample()` when all active requests are pure greedy
     (`temperature == 0`, no logprobs/prompt_logprobs, no penalties, no logit_bias,
     no allowed_token_ids, no bad_words, no min_tokens, no logits_processors, no
     structured outputs / grammar, no extra_args, no watermarking, no custom sampler,
     no adaptive verification, no masked_token_ids, `tp_size > 1`, monotone `scale > 0`
     and `soft_cap is None or soft_cap > 0`).
   - Computes local `(max_val, global_id)` directly on each rank's 131,072-row shard
     (skipping the `[M, 262144]` FP32 AllGather AND monotone `soft_cap` tanh) and
     reduces via `_flan_pcie_tp2_bulk_C.PcieTp2Workspace.argmax_reduce_f32_i64`
     (1-CTA single-kernel tie-broken global argmax) when initialized, else
     `tensor_model_parallel_all_gather` on `[M, 2]` FP32.
   - Dynamically validates `SamplerOutput` schema from `_dummy_sampler_run` (fail-closed
     if any unexpected non-None field exists) and runs exact vectorized greedy
     speculative rejection verification (or 1-token greedy decode).
   - Routes `mtp.py`'s `_reduce_local_argmax` through the same TP=2 PCIe IPC pair
     exchange when available.

3. Rank 2 Wiring — TP=2 Bulk PCIe IPC AllReduce (`M > 64`) & Verify AllGather
   (`flan_ml5_1m.py`, `flashinfer_pcie_ipc_all_reduce.py`, `cuda_communicator.py`):
   - `FLAN_ML5_PCIE_BULK_AR` (default "1"), `FLAN_ML5_PCIE_BULK_AR_MIN_ELEMS` (default
     "131072", floor 65536), `FLAN_ML5_PCIE_BULK_AG` (default "1"),
     `FLAN_ML5_PCIE_BULK_BUF_MIB` (default "8").
   - Clean adapter in `flan_ml5_1m.py` wrapping `_flan_pcie_tp2_bulk_C` (8 MiB/GPU raw
     `cudaMalloc` workspace, Level 2 sleep/wake safe, IPC handle exchange over
     `torch.distributed.all_gather_object` in `warmup_flashinfer_pcie_ipc_allreduce`
     with safe one-shot lazy init fallback).
   - Hooks `CudaCommunicator.all_reduce` (after `fi_pcie_ipc_ar_comm` for `M > 64`
     BF16 tensors) and `CudaCommunicator.all_gather` (2D contiguous `[M, 131072]`
     FP32/BF16/FP16 verify logits at `dim=-1`).

4. Rank 3 & 4 Wiring + Vision `_flan_ws_linear` VRAM Savings
   (`flan_ml5_1m.py`, `flashinfer.py`, `wide_residual.py`, `mtp.py`):
   - Wires `_flan_fitq2_ml5_v3_C` (`FLAN_ML5_FITQ2_V3` default "1",
     `FLAN_ML5_FITQ2_V3_MIN_M` default "8", `FLAN_ML5_FITQ2_V3_TC_MIN_M` default "8",
     `FLAN_ML5_FITQ2_V3_NO_ATOMIC_W2` default "0") into `FlanFitq2MoEMethod.apply`
     for `FLAN_ML5_FITQ2_V3_MIN_M <= M <= 128` (keeping `_flan_fitq2_ml5_C` v2 for
     `M < FLAN_ML5_FITQ2_V3_MIN_M` and as fallback).
   - Bumps `FLAN_ML5_FAST_MXFP8_MAX_M` default to "64" across `flan_ml5_1m.py`,
     `wide_residual.py`, and `mtp.py` so `mxfp8_w8a16_tc_sm120` covers c16 (`M=48..64`).
   - Skips allocating `layer._flan_ws_linear` for `vision_encoder.` layers in
     `FlashInferCutlassMxfp8LinearKernel.process_weights_after_loading`
     (`FLAN_ML5_SKIP_VISION_WS_LINEAR`, default "1"), saving ~50 MiB/GPU VRAM for free.

5. Zero-Copy GDP Decode/Verify (`gdp.py`, `gdp_decode_prep.py`):
   - `FLAN_ML5_GDP_ZERO_COPY` (default "1"):
     - Enables `verify_glue` by default (still overridable via explicit
       `VLLM_MISTRAL_GDN_VERIFY_GLUE`), eliminating 31/32 `_scatter_gather_elementwise`
       calls (`group_window_slots`) and all 3 pre-Cake BF16 copies (`k` grid=36,
       `v` grid=18, `beta` grid=1).
     - Eliminates redundant double `.transpose(1, 2)` on `kv_out` and uses zero-copy
       `.view()` / `.unflatten(0, (batch, width))` around `cake_gated_delta_product_mtp`.
     - Fuses the post-Cake `gate` copy (`grid=6` before `o_norm`) into `gdn_decode_prep`'s
       existing `_conv` blocks (using block 8's 768 idle lanes on 8448+768=9216 = 9*1024,
       ZERO extra CTAs and ZERO extra kernel launches!), gated by
       `FLAN_ML5_GDP_FUSE_GATE_COPY` (default "1").
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sysconfig


def apply_hunk(
    path: Path,
    old: str,
    new: str,
    *,
    marker: str,
    desc: str,
    alt_olds: tuple[str, ...] = (),
) -> bool:
    text = path.read_text()
    if marker in text:
        print(f"[SKIP] {desc} ({path.name})")
        return False
    matched_old: str | None = None
    for candidate in (old, *alt_olds):
        if candidate in text:
            assert text.count(candidate) == 1, (
                f"Multiple matches for {desc} in {path}"
            )
            matched_old = candidate
            break
    assert matched_old is not None, f"Target not found for {desc} in {path}"
    path.write_text(text.replace(matched_old, new, 1))
    print(f"[OK]   {desc} ({path.name})")
    return True


def patch_all(vllm_root: Path) -> None:
    ml5_dir = vllm_root / "models/mistral/mistral_large5/nvidia"

    # =========================================================================
    # Patch 1 (Rank 1): routed_moe_overlap.py — high-priority side stream,
    #   FLAN_ML5_MOE_OVERLAP_MAX_TOKENS default 64, SIDE_AR_MAX_TOKENS default 16
    # =========================================================================
    overlap_py = ml5_dir / "routed_moe_overlap.py"

    apply_hunk(
        overlap_py,
        old="""    if not path.is_file():
        if experts_cls in _FLAN_FITQ_EXPERTS:
            side_ar_max = int(
                os.getenv("FLAN_ML5_MOE_OVERLAP_SIDE_AR_MAX_TOKENS", "0")
            )
            return _OverlapPolicy(
                side_all_reduce_max_tokens=side_ar_max,
                green_min_tokens=10**9,
                clc_min_tokens=10**9,
                green_sm_count=None,
            )
        logger.warning_once(
            "Routed MoE side stream disabled: no overlap config %s.", path
        )
        return None
    return _OverlapPolicy(**json.loads(path.read_text()))""",
        new="""    if not path.is_file():
        if experts_cls in _FLAN_FITQ_EXPERTS:
            side_ar_max = int(
                os.getenv("FLAN_ML5_MOE_OVERLAP_SIDE_AR_MAX_TOKENS", "16")
            )
            return _OverlapPolicy(
                side_all_reduce_max_tokens=side_ar_max,
                green_min_tokens=10**9,
                clc_min_tokens=10**9,
                green_sm_count=None,
            )
        logger.warning_once(
            "Routed MoE side stream disabled: no overlap config %s.", path
        )
        return None
    policy = _OverlapPolicy(**json.loads(path.read_text()))
    side_ar_override = os.getenv("FLAN_ML5_MOE_OVERLAP_SIDE_AR_MAX_TOKENS")
    if side_ar_override is not None:
        policy = dataclasses.replace(
            policy, side_all_reduce_max_tokens=int(side_ar_override)
        )
    return policy""",
        marker='os.getenv("FLAN_ML5_MOE_OVERLAP_SIDE_AR_MAX_TOKENS", "16")',
        desc="routed_moe_overlap: default SIDE_AR_MAX_TOKENS=16 and allow env override on JSON policies",
    )

    apply_hunk(
        overlap_py,
        old="""    logger.info_once("Routed MoE side stream enabled.")
    # A dedicated stream: the global aux_stream() also carries FusedMoE's
    # shared-expert overlap, LoRA and the sparse indexer.
    return torch.cuda.Stream()""",
        new="""    logger.info_once("Routed MoE side stream enabled.")
    # A dedicated stream: the global aux_stream() also carries FusedMoE's
    # shared-expert overlap, LoRA and the sparse indexer.
    if os.getenv("FLAN_ML5_MOE_OVERLAP_HIGH_PRIO_SIDE", "1") == "1":
        # High-priority side stream prevents small communication / shared-branch
        # kernels from being starved behind multi-wave FITQ2 CTAs.
        return torch.cuda.Stream(priority=-1)
    return torch.cuda.Stream()""",
        marker="FLAN_ML5_MOE_OVERLAP_HIGH_PRIO_SIDE",
        desc="routed_moe_overlap: env-gated high-priority side stream (priority=-1)",
    )

    apply_hunk(
        overlap_py,
        old="""            max_overlap = int(os.getenv("FLAN_ML5_MOE_OVERLAP_MAX_TOKENS", "32"))""",
        new="""            max_overlap = int(os.getenv("FLAN_ML5_MOE_OVERLAP_MAX_TOKENS", "64"))""",
        marker='max_overlap = int(os.getenv("FLAN_ML5_MOE_OVERLAP_MAX_TOKENS", "64"))',
        desc="routed_moe_overlap: bump fork() FLAN_ML5_MOE_OVERLAP_MAX_TOKENS default to 64",
    )

    apply_hunk(
        overlap_py,
        old="""        _max_overlap = int(os.getenv("FLAN_ML5_MOE_OVERLAP_MAX_TOKENS", "32"))""",
        new="""        _max_overlap = int(os.getenv("FLAN_ML5_MOE_OVERLAP_MAX_TOKENS", "64"))""",
        marker='_max_overlap = int(os.getenv("FLAN_ML5_MOE_OVERLAP_MAX_TOKENS", "64"))',
        desc="routed_moe_overlap: bump _launch() FLAN_ML5_MOE_OVERLAP_MAX_TOKENS default to 64",
    )

    # =========================================================================
    # Patch 3 & 4 core (flan_ml5_1m.py):
    #   - _flan_fitq2_ml5_v3_C wiring for M <= 128
    #   - FLAN_ML5_FAST_MXFP8_MAX_M default "64"
    #   - Clean TP=2 Bulk PCIe IPC Adapter (_flan_pcie_tp2_bulk_C)
    # =========================================================================
    flan_py = ml5_dir / "flan_ml5_1m.py"

    apply_hunk(
        flan_py,
        old="""_FITQ_EXT = None
_FITQ2_EXT = None
_PREFILL_TC_EXT = None
_MXFP8_SMALLM_EXT = None""",
        new="""_FITQ_EXT = None
_FITQ2_EXT = None
_FITQ2_V3_EXT = None
_PREFILL_TC_EXT = None
_MXFP8_SMALLM_EXT = None""",
        marker="_FITQ2_V3_EXT = None",
        desc="flan_ml5_1m: declare _FITQ2_V3_EXT singleton",
    )

    apply_hunk(
        flan_py,
        old="""def _get_fitq2_ext():
    global _FITQ2_EXT
    if _FITQ2_EXT is None:
        from vllm.models.mistral.mistral_large5.nvidia import _flan_fitq2_ml5_C
        _FITQ2_EXT = _flan_fitq2_ml5_C
    return _FITQ2_EXT""",
        new="""def _get_fitq2_ext():
    global _FITQ2_EXT
    if _FITQ2_EXT is None:
        from vllm.models.mistral.mistral_large5.nvidia import _flan_fitq2_ml5_C
        _FITQ2_EXT = _flan_fitq2_ml5_C
    return _FITQ2_EXT


def _get_fitq2_v3_ext():
    global _FITQ2_V3_EXT
    if _FITQ2_V3_EXT is None:
        try:
            from vllm.models.mistral.mistral_large5.nvidia import (
                _flan_fitq2_ml5_v3_C,
            )
            _FITQ2_V3_EXT = _flan_fitq2_ml5_v3_C
        except ImportError:
            _FITQ2_V3_EXT = False
    return None if _FITQ2_V3_EXT is False else _FITQ2_V3_EXT""",
        marker="def _get_fitq2_v3_ext():",
        desc="flan_ml5_1m: add _get_fitq2_v3_ext() with graceful ImportError fallback",
    )

    apply_hunk(
        flan_py,
        old="""_FAST_MXFP8_MAX_M = int(os.environ.get("FLAN_ML5_FAST_MXFP8_MAX_M", "32"))""",
        new="""_FAST_MXFP8_MAX_M = int(os.environ.get("FLAN_ML5_FAST_MXFP8_MAX_M", "64"))
_FAST_MXFP8_LARGE_M_MAX_ELEMS = int(
    os.environ.get("FLAN_ML5_FAST_MXFP8_LARGE_M_MAX_ELEMS", "12582912")
)""",
        marker="_FAST_MXFP8_LARGE_M_MAX_ELEMS =",
        desc="flan_ml5_1m: bump default FLAN_ML5_FAST_MXFP8_MAX_M to 64 + shape-aware M>32 cutoff",
    )

    apply_hunk(
        flan_py,
        old="""    if _USE_FAST_MXFP8_GEMV and x.dtype == torch.bfloat16 and 0 < m <= _FAST_MXFP8_MAX_M and (k & 31) == 0:""",
        new="""    if (
        _USE_FAST_MXFP8_GEMV
        and x.dtype == torch.bfloat16
        and 0 < m <= _FAST_MXFP8_MAX_M
        and (m <= 32 or (padded_n * k) <= _FAST_MXFP8_LARGE_M_MAX_ELEMS)
        and (k & 31) == 0
    ):""",
        marker="(m <= 32 or (padded_n * k) <= _FAST_MXFP8_LARGE_M_MAX_ELEMS)",
        desc="flan_ml5_1m: shape-aware M>32 cutoff (<=12M elems -> w8a16_tc, >12M -> CUTLASS TMA)",
    )

    apply_hunk(
        flan_py,
        old="""        if m_total <= 128:
            ext.fitq2_ml5_moe_forward(
                x_c,
                ids_c,
                wts_c,
                layer._fitq2_w1_pool,
                layer._fitq2_w1_offsets,
                layer._fitq2_w1_codes,
                layer._fitq2_w1_srow_u,
                layer._fitq2_w1_suh,
                layer._fitq2_w1_svh,
                layer._fitq2_w2_pool,
                layer._fitq2_w2_offsets,
                layer._fitq2_w2_codes,
                layer._fitq2_w2_srow_u,
                layer._fitq2_w2_suh,
                layer._fitq2_w2_svh,
                self.clamp_scale,
                out,
                self.w2_k_splits_override,
            )
            return out""",
        new="""        if m_total <= 128:
            if (
                os.environ.get("FLAN_ML5_FITQ2_V3", "1") == "1"
                and m_total >= int(os.environ.get("FLAN_ML5_FITQ2_V3_MIN_M", "8"))
            ):
                v3_ext = _get_fitq2_v3_ext()
                if v3_ext is not None:
                    tc_min_m = int(
                        os.environ.get("FLAN_ML5_FITQ2_V3_TC_MIN_M", "8")
                    )
                    no_atomic_w2 = int(
                        os.environ.get("FLAN_ML5_FITQ2_V3_NO_ATOMIC_W2", "0")
                    )
                    v3_ext.fitq2_ml5_moe_forward(
                        x_c,
                        ids_c,
                        wts_c,
                        layer._fitq2_w1_pool,
                        layer._fitq2_w1_offsets,
                        layer._fitq2_w1_codes,
                        layer._fitq2_w1_srow_u,
                        layer._fitq2_w1_suh,
                        layer._fitq2_w1_svh,
                        layer._fitq2_w2_pool,
                        layer._fitq2_w2_offsets,
                        layer._fitq2_w2_codes,
                        layer._fitq2_w2_srow_u,
                        layer._fitq2_w2_suh,
                        layer._fitq2_w2_svh,
                        self.clamp_scale,
                        out,
                        self.w2_k_splits_override,
                        tc_min_m,
                        no_atomic_w2,
                    )
                    return out
            ext.fitq2_ml5_moe_forward(
                x_c,
                ids_c,
                wts_c,
                layer._fitq2_w1_pool,
                layer._fitq2_w1_offsets,
                layer._fitq2_w1_codes,
                layer._fitq2_w1_srow_u,
                layer._fitq2_w1_suh,
                layer._fitq2_w1_svh,
                layer._fitq2_w2_pool,
                layer._fitq2_w2_offsets,
                layer._fitq2_w2_codes,
                layer._fitq2_w2_srow_u,
                layer._fitq2_w2_suh,
                layer._fitq2_w2_svh,
                self.clamp_scale,
                out,
                self.w2_k_splits_override,
            )
            return out""",
        marker='os.environ.get("FLAN_ML5_FITQ2_V3", "1") == "1"',
        desc="flan_ml5_1m: wire _flan_fitq2_ml5_v3_C into FlanFitq2MoEMethod.apply (M <= 128)",
    )

    pcie_bulk_adapter = '''

# ---------------------------------------------------------------------------
# 6. TP=2 Bulk PCIe IPC AllReduce / AllGather / Pair-Exchange Adapter (Wave B4)
#
# Uses `_flan_pcie_tp2_bulk_C.PcieTp2Workspace` (raw `cudaMalloc`, 8.02 MiB/GPU
# with default `slot_bytes=4 MiB`, device-resident 64-bit monotonic epoch:
# 100% Level 2 sleep/wake safe and 100% CUDA-graph capture & replay safe):
#   - `ws = PcieTp2Workspace(rank, peer_device, slot_bytes=4*1024*1024)`
#   - `handle_bytes = ws.get_ipc_handle()`
#   - `ws.open_peer_handle(peer_handle_bytes)`
#   - `ws.close()`, `ws.is_connected`
#   - `ws.all_reduce_bf16(inp, out, blocks=0, threads=256, enable_pdl=False) -> out`
#   - `ws.all_gather(inp, out, dim=-1, blocks=0, threads=256, enable_pdl=False) -> out`
#   - `ws.argmax_reduce_f32_i64(local_vals, local_idxs, out_best_vals, out_best_idxs, enable_pdl=False)`
# ---------------------------------------------------------------------------
_PCIE_BULK_EXT = None
_PCIE_BULK_STATE: dict[str, object] = {
    "attempted": False,
    "ready": False,
    "ws": None,
    "rank": -1,
    "device_idx": -1,
    "slot_bytes": 0,
}


def _get_pcie_bulk_ext():
    global _PCIE_BULK_EXT
    if _PCIE_BULK_EXT is None:
        try:
            from vllm.models.mistral.mistral_large5.nvidia import (
                _flan_pcie_tp2_bulk_C,
            )
            _PCIE_BULK_EXT = _flan_pcie_tp2_bulk_C
        except ImportError:
            _PCIE_BULK_EXT = False
    return None if _PCIE_BULK_EXT is False else _PCIE_BULK_EXT


def _pcie_bulk_any_feature_enabled() -> bool:
    if os.environ.get("FLAN_ML5_PCIE_BULK_DISABLE", "0") == "1":
        return False
    return (
        os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") == "1"
        or os.environ.get("FLAN_ML5_PCIE_BULK_AG", "1") == "1"
        or os.environ.get("FLAN_ML5_TARGET_GREEDY_LOCAL_ARGMAX", "1") == "1"
        or os.environ.get("FLAN_ML5_MTP_LOCAL_ARGMAX", "1") == "1"
    )


def init_flan_pcie_tp2_bulk(
    cpu_group,
    device: torch.device | int | None = None,
    world_size: int = 2,
    rank: int | None = None,
) -> bool:
    """Initialize the raw-cudaMalloc TP=2 PCIe IPC bulk workspace (~8.02 MiB/GPU).

    Safe to call repeatedly (idempotent). Exchanges device indices and 64-byte
    CUDA IPC handles over `cpu_group` via `torch.distributed.all_gather_object`.
    """
    ws_existing = _PCIE_BULK_STATE["ws"]
    if _PCIE_BULK_STATE["ready"] and ws_existing is not None and ws_existing.is_connected:
        return True
    if _PCIE_BULK_STATE["attempted"]:
        return False
    if world_size != 2 or not _pcie_bulk_any_feature_enabled():
        return False
    if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        return False

    ext = _get_pcie_bulk_ext()
    if ext is None:
        _PCIE_BULK_STATE["attempted"] = True
        return False

    import torch.distributed as dist

    _PCIE_BULK_STATE["attempted"] = True
    ws = None
    try:
        if rank is None:
            rank = dist.get_rank(cpu_group)
        if device is None:
            dev_idx = torch.cuda.current_device()
        elif isinstance(device, int):
            dev_idx = device
        else:
            dev_idx = device.index if device.index is not None else torch.cuda.current_device()

        # Verify P2P across both ranks so neither rank can hang.
        try:
            from vllm.distributed.device_communicators.custom_all_reduce import (
                _all_ranks_true,
                _can_p2p,
            )

            p2p_ok = _all_ranks_true(cpu_group, _can_p2p(rank, 2))
        except Exception:
            peer_cand = 1 - dev_idx if torch.cuda.device_count() >= 2 else dev_idx
            can_local = bool(
                peer_cand != dev_idx and torch.cuda.can_device_access_peer(dev_idx, peer_cand)
            )
            flags = [None, None]
            dist.all_gather_object(flags, can_local, group=cpu_group)
            p2p_ok = all(bool(x) for x in flags)
        if not p2p_ok:
            return False

        dev_indices: list[object] = [None, None]
        dist.all_gather_object(dev_indices, int(dev_idx), group=cpu_group)
        peer_rank = 1 - int(rank)
        peer_dev_idx = int(dev_indices[peer_rank])  # type: ignore[arg-type]

        buf_mib = max(2, int(os.environ.get("FLAN_ML5_PCIE_BULK_BUF_MIB", "8")))
        slot_bytes = (buf_mib * 1024 * 1024) // 2
        ws = ext.PcieTp2Workspace(int(rank), peer_dev_idx, int(slot_bytes))
        handle_bytes = ws.get_ipc_handle()
        if not isinstance(handle_bytes, (bytes, bytearray)) or len(handle_bytes) != 64:
            raise ValueError(
                f"Expected 64-byte CUDA IPC handle, got {type(handle_bytes).__name__}"
            )

        handles: list[object] = [None, None]
        dist.all_gather_object(handles, bytes(handle_bytes), group=cpu_group)
        peer_handle_bytes = handles[peer_rank]
        ws.open_peer_handle(peer_handle_bytes)
        dist.barrier(group=cpu_group)
        if not ws.is_connected:
            ws.close()
            return False

        _PCIE_BULK_STATE["ws"] = ws
        _PCIE_BULK_STATE["ready"] = True
        _PCIE_BULK_STATE["rank"] = int(rank)
        _PCIE_BULK_STATE["device_idx"] = int(dev_idx)
        _PCIE_BULK_STATE["slot_bytes"] = int(slot_bytes)
        return True
    except Exception:
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        _PCIE_BULK_STATE["ws"] = None
        _PCIE_BULK_STATE["ready"] = False
        return False


def destroy_flan_pcie_tp2_bulk() -> None:
    ws = _PCIE_BULK_STATE["ws"]
    if ws is not None:
        try:
            ws.close()
        except Exception:
            pass
    _PCIE_BULK_STATE["ws"] = None
    _PCIE_BULK_STATE["ready"] = False
    _PCIE_BULK_STATE["attempted"] = False
    _PCIE_BULK_STATE["rank"] = -1
    _PCIE_BULK_STATE["device_idx"] = -1
    _PCIE_BULK_STATE["slot_bytes"] = 0


def flan_pcie_tp2_bulk_all_reduce_bf16(
    inp: torch.Tensor,
    *,
    cpu_group=None,
    rank: int | None = None,
) -> torch.Tensor | None:
    """TP=2 bulk PCIe IPC AllReduce for contiguous 16B-aligned BF16 CUDA tensors (M > 64)."""
    if os.environ.get("FLAN_ML5_PCIE_BULK_AR", "1") != "1":
        return None
    if not inp.is_cuda or inp.dtype != torch.bfloat16 or not inp.is_contiguous():
        return None
    if (inp.data_ptr() & 15) != 0:
        return None
    min_elems = max(
        65536, int(os.environ.get("FLAN_ML5_PCIE_BULK_AR_MIN_ELEMS", "131072"))
    )
    if inp.numel() < min_elems:
        return None
    if not _PCIE_BULK_STATE["ready"]:
        if cpu_group is None or _PCIE_BULK_STATE["attempted"]:
            return None
        if not init_flan_pcie_tp2_bulk(cpu_group, inp.device, world_size=2, rank=rank):
            return None
    ws = _PCIE_BULK_STATE["ws"]
    if ws is None or not ws.is_connected:
        return None
    if int(_PCIE_BULK_STATE["device_idx"]) >= 0 and inp.device.index != int(
        _PCIE_BULK_STATE["device_idx"]
    ):
        return None
    out = torch.empty_like(inp)
    if (out.data_ptr() & 15) != 0:
        return None
    return ws.all_reduce_bf16(inp, out)


def flan_pcie_tp2_bulk_all_gather(
    inp: torch.Tensor,
    *,
    cpu_group=None,
    rank: int | None = None,
) -> torch.Tensor | None:
    """Bit-exact TP=2 PCIe IPC last-dim AllGather for 2D `[M, 131072]` verify logits."""
    if os.environ.get("FLAN_ML5_PCIE_BULK_AG", "1") != "1":
        return None
    if (
        not inp.is_cuda
        or inp.dim() != 2
        or not inp.is_contiguous()
        or inp.shape[0] == 0
        or inp.shape[1] != 131072
        or inp.dtype not in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return None
    if not _PCIE_BULK_STATE["ready"]:
        if cpu_group is None or _PCIE_BULK_STATE["attempted"]:
            return None
        if not init_flan_pcie_tp2_bulk(cpu_group, inp.device, world_size=2, rank=rank):
            return None
    ws = _PCIE_BULK_STATE["ws"]
    if ws is None or not ws.is_connected:
        return None
    if int(_PCIE_BULK_STATE["device_idx"]) >= 0 and inp.device.index != int(
        _PCIE_BULK_STATE["device_idx"]
    ):
        return None
    out = torch.empty(
        (inp.shape[0], inp.shape[1] * 2), dtype=inp.dtype, device=inp.device
    )
    return ws.all_gather(inp, out, dim=-1)


def flan_tp2_reduce_local_argmax(
    local_max_vals: torch.Tensor,
    global_indices: torch.Tensor,
) -> torch.Tensor | None:
    """TP=2 1-CTA PCIe IPC global argmax reduce (exact smaller-index tie-break).

    Device-resident monotonic epoch makes this CUDA-graph capture & replay safe
    (used by both target verify `LogitsProcessor.get_top_tokens` and fused MTP
    graphs in `mtp.py`). Returns `[M]` int64 global argmax IDs, or None for NCCL fallback.
    """
    ws = _PCIE_BULK_STATE["ws"]
    if not _PCIE_BULK_STATE["ready"] or ws is None or not ws.is_connected:
        return None
    if not local_max_vals.is_cuda or local_max_vals.numel() == 0:
        return None
    if int(_PCIE_BULK_STATE["device_idx"]) >= 0 and local_max_vals.device.index != int(
        _PCIE_BULK_STATE["device_idx"]
    ):
        return None
    slot_bytes = int(_PCIE_BULK_STATE["slot_bytes"])
    if slot_bytes > 0 and local_max_vals.numel() * 16 > slot_bytes:
        return None
    vals_f32 = local_max_vals.reshape(-1).to(torch.float32).contiguous()
    ids_i64 = global_indices.reshape(-1).to(torch.int64).contiguous()
    out_best_vals = torch.empty_like(vals_f32)
    out_best_idxs = torch.empty_like(ids_i64)
    ws.argmax_reduce_f32_i64(vals_f32, ids_i64, out_best_vals, out_best_idxs)
    return out_best_idxs.view(local_max_vals.shape)
'''
    ftxt = flan_py.read_text()
    if "def init_flan_pcie_tp2_bulk(" not in ftxt:
        flan_py.write_text(ftxt + pcie_bulk_adapter)
        print(f"[OK]   flan_ml5_1m: add TP=2 bulk PCIe IPC adapter ({flan_py.name})")
    else:
        print(f"[SKIP] flan_ml5_1m: add TP=2 bulk PCIe IPC adapter ({flan_py.name})")

    # =========================================================================
    # Patch 3b: flashinfer_pcie_ipc_all_reduce.py — init TP=2 bulk IPC workspace
    # =========================================================================
    pcie_ar_py = (
        vllm_root / "distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py"
    )
    apply_hunk(
        pcie_ar_py,
        old="""    tp_group = get_tp_group()
    communicator = tp_group.device_communicator
    if not isinstance(communicator, CudaCommunicator):
        return
    pcie_comm = communicator.fi_pcie_ipc_ar_comm""",
        new="""    tp_group = get_tp_group()
    communicator = tp_group.device_communicator
    if not isinstance(communicator, CudaCommunicator):
        return
    if tp_group.world_size == 2:
        try:
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                init_flan_pcie_tp2_bulk,
            )

            init_flan_pcie_tp2_bulk(
                tp_group.cpu_group,
                communicator.device,
                world_size=tp_group.world_size,
                rank=tp_group.rank_in_group,
            )
        except ImportError:
            pass
    pcie_comm = communicator.fi_pcie_ipc_ar_comm""",
        marker="init_flan_pcie_tp2_bulk(",
        desc="flashinfer_pcie_ipc_all_reduce: initialize TP=2 bulk PCIe IPC workspace in warmup",
    )

    # =========================================================================
    # Patch 3c: cuda_communicator.py — hook bulk TP=2 AllReduce & AllGather
    # =========================================================================
    cuda_comm_py = vllm_root / "distributed/device_communicators/cuda_communicator.py"

    apply_hunk(
        cuda_comm_py,
        old="""        fi_pcie_ipc_ar_comm = self.fi_pcie_ipc_ar_comm
        if fi_pcie_ipc_ar_comm is not None and fi_pcie_ipc_ar_comm.should_use(input_):
            return fi_pcie_ipc_ar_comm.all_reduce(input_)""",
        new="""        fi_pcie_ipc_ar_comm = self.fi_pcie_ipc_ar_comm
        if fi_pcie_ipc_ar_comm is not None and fi_pcie_ipc_ar_comm.should_use(input_):
            return fi_pcie_ipc_ar_comm.all_reduce(input_)
        if (
            self.world_size == 2
            and self.unique_name.split(":")[0] == "tp"
            and input_.is_cuda
            and input_.dtype == torch.bfloat16
            and input_.is_contiguous()
            and not envs.VLLM_BATCH_INVARIANT
        ):
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                flan_pcie_tp2_bulk_all_reduce_bf16,
            )

            bulk_out = flan_pcie_tp2_bulk_all_reduce_bf16(
                input_, cpu_group=self.cpu_group, rank=self.rank_in_group
            )
            if bulk_out is not None:
                return bulk_out""",
        marker="flan_pcie_tp2_bulk_all_reduce_bf16(",
        desc="cuda_communicator: dispatch TP=2 M>64 BF16 all_reduce to bulk PCIe IPC",
    )

    apply_hunk(
        cuda_comm_py,
        old="""        if dim < 0:
            dim += input_.dim()
        if dim == 0 and should_nccl_symm_mem_ag_rs():
            return self._all_gather_symm_mem(input_.contiguous())

        pynccl_comm = self.pynccl_comm""",
        new="""        if dim < 0:
            dim += input_.dim()
        if dim == 0 and should_nccl_symm_mem_ag_rs():
            return self._all_gather_symm_mem(input_.contiguous())
        if (
            self.world_size == 2
            and self.unique_name.split(":")[0] == "tp"
            and input_.is_cuda
            and input_.dim() == 2
            and dim == 1
            and input_.is_contiguous()
            and input_.shape[1] == 131072
            and input_.dtype in (torch.float32, torch.bfloat16, torch.float16)
        ):
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                flan_pcie_tp2_bulk_all_gather,
            )

            bulk_out = flan_pcie_tp2_bulk_all_gather(
                input_, cpu_group=self.cpu_group, rank=self.rank_in_group
            )
            if bulk_out is not None:
                return bulk_out

        pynccl_comm = self.pynccl_comm""",
        marker="flan_pcie_tp2_bulk_all_gather(",
        desc="cuda_communicator: dispatch TP=2 [M, 131072] all_gather to bulk PCIe IPC",
    )

    apply_hunk(
        cuda_comm_py,
        old="""        if self.fi_pcie_ipc_ar_comm is not None:
            self.fi_pcie_ipc_ar_comm.destroy()
            self.fi_pcie_ipc_ar_comm = None""",
        new="""        if self.fi_pcie_ipc_ar_comm is not None:
            self.fi_pcie_ipc_ar_comm.destroy()
            self.fi_pcie_ipc_ar_comm = None
        if self.world_size == 2 and self.unique_name.split(":")[0] == "tp":
            try:
                from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                    destroy_flan_pcie_tp2_bulk,
                )

                destroy_flan_pcie_tp2_bulk()
            except ImportError:
                pass""",
        marker="destroy_flan_pcie_tp2_bulk()",
        desc="cuda_communicator: clean up TP=2 bulk PCIe IPC workspace in destroy()",
    )

    # =========================================================================
    # Patch 2 (Rank 5): Target-Verify Greedy Local-Argmax Fast-Path
    #   (logits_processor.py + model_runner.py + mtp.py)
    # =========================================================================
    lp_py = vllm_root / "model_executor/layers/logits_processor.py"

    apply_hunk(
        lp_py,
        old="""from collections.abc import Callable
from functools import cache""",
        new="""from collections.abc import Callable
from functools import cache
import os""",
        marker="from functools import cache\nimport os",
        desc="logits_processor: import os",
    )

    apply_hunk(
        lp_py,
        old="""        logits = self._apply_head(lm_head, hidden_states, embedding_bias)
        # In place, so that no second logits-sized tensor is live.
        if self.soft_cap is not None:
            logits.div_(self.soft_cap).tanh_().mul_(self.soft_cap)
        if self.scale != 1.0:
            logits *= self.scale

        self._mask_outside_vocab(logits, lm_head)

        local_max_vals, local_max_indices = logits.max(dim=-1)

        # Convert shard-local indices to global vocab indices.
        vocab_start = lm_head.shard_indices.org_vocab_start_index
        global_indices = local_max_indices + vocab_start

        if tp_size == 1:
            return global_indices

        # All-gather (value, index) pairs, then reduce to global argmax.
        # Use float32 to avoid bf16 precision loss on large vocab indices.
        local_pair = torch.stack(
            [local_max_vals.float(), global_indices.float()], dim=-1
        )""",
        new="""        logits = self._apply_head(lm_head, hidden_states, embedding_bias)
        # Positive scale and positive soft_cap (tanh) are strictly monotone;
        # skip the full-vocab elementwise pass for exact local argmax.
        skip_monotone = (
            os.environ.get("FLAN_ML5_TARGET_GREEDY_LOCAL_ARGMAX", "1") == "1"
            and self.scale > 0.0
            and (self.soft_cap is None or self.soft_cap > 0.0)
        )
        if not skip_monotone:
            # In place, so that no second logits-sized tensor is live.
            if self.soft_cap is not None:
                logits.div_(self.soft_cap).tanh_().mul_(self.soft_cap)
            if self.scale != 1.0:
                logits *= self.scale

        self._mask_outside_vocab(logits, lm_head)

        local_max_vals, local_max_indices = logits.max(dim=-1)

        # Convert shard-local indices to global vocab indices.
        vocab_start = lm_head.shard_indices.org_vocab_start_index
        global_indices = (local_max_indices + vocab_start).to(torch.int64)

        if tp_size == 1:
            return global_indices

        if tp_size == 2:
            try:
                from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                    flan_tp2_reduce_local_argmax,
                )

                fast_top = flan_tp2_reduce_local_argmax(
                    local_max_vals, global_indices
                )
                if fast_top is not None:
                    return fast_top
            except ImportError:
                pass

        # All-gather (value, index) pairs, then reduce to global argmax.
        # Use float32 to avoid bf16 precision loss on large vocab indices.
        local_pair = torch.stack(
            [local_max_vals.float(), global_indices.float()], dim=-1
        )""",
        marker="FLAN_ML5_TARGET_GREEDY_LOCAL_ARGMAX",
        desc="logits_processor: skip monotone soft_cap/scale and use TP=2 PCIe pair exchange in get_top_tokens",
    )

    runner_py = vllm_root / "v1/worker/gpu/model_runner.py"

    apply_hunk(
        runner_py,
        old="""import functools
import gc
import time""",
        new="""import dataclasses
import functools
import gc
import os
import time""",
        marker="import dataclasses\nimport functools\nimport gc\nimport os\nimport time",
        desc="model_runner: import dataclasses and os",
    )

    apply_hunk(
        runner_py,
        old="""logger = init_logger(__name__)


class GPUModelRunner(LoRAModelRunnerMixin):""",
        new="""logger = init_logger(__name__)


def _flan_is_sampling_params_greedy_eligible(
    sampling_params: SamplingParams | None,
) -> bool:
    \"\"\"Strictly fail-closed check for target greedy local-argmax eligibility.

    Returns True ONLY when the request is pure argmax with zero logit modifiers,
    penalties, logprobs, structured outputs, or custom processors.
    \"\"\"
    if sampling_params is None:
        return False
    try:
        if float(getattr(sampling_params, "temperature", 1.0)) != 0.0:
            return False
        if getattr(sampling_params, "logprobs", None) is not None:
            return False
        if getattr(sampling_params, "prompt_logprobs", None) is not None:
            return False
        if bool(getattr(sampling_params, "flat_logprobs", False)):
            return False
        if float(getattr(sampling_params, "presence_penalty", 0.0)) != 0.0:
            return False
        if float(getattr(sampling_params, "frequency_penalty", 0.0)) != 0.0:
            return False
        if float(getattr(sampling_params, "repetition_penalty", 1.0)) != 1.0:
            return False
        if getattr(sampling_params, "logit_bias", None):
            return False
        if getattr(sampling_params, "allowed_token_ids", None):
            return False
        if getattr(sampling_params, "bad_words_token_ids", None):
            return False
        if getattr(sampling_params, "bad_words", None):
            return False
        if int(getattr(sampling_params, "min_tokens", 0) or 0) > 0:
            return False
        if getattr(sampling_params, "logits_processors", None):
            return False
        if getattr(sampling_params, "structured_outputs", None) is not None:
            return False
        if getattr(sampling_params, "extra_args", None):
            return False
        if int(getattr(sampling_params, "n", 1) or 1) != 1:
            return False
    except Exception:
        return False
    return True


def _flan_resolve_target_lm_head_and_lp(model: nn.Module) -> tuple[Any, Any] | None:
    \"\"\"Locate `(lm_head, logits_processor)` on `model` or `model.language_model`.\"\"\"
    for candidate in (model, getattr(model, "language_model", None)):
        if candidate is None:
            continue
        lm_head = getattr(candidate, "lm_head", None)
        lp = getattr(candidate, "logits_processor", None)
        if lm_head is not None and lp is not None and hasattr(lp, "get_top_tokens"):
            return lm_head, lp
    return None


class GPUModelRunner(LoRAModelRunnerMixin):""",
        marker="def _flan_is_sampling_params_greedy_eligible(",
        desc="model_runner: add fail-closed greedy eligibility and lm_head resolution helpers",
    )

    apply_hunk(
        runner_py,
        old="""        # For transferring state from execute_model to subsequent sample_tokens call.
        self.execute_model_state: ExecuteModelState | None = None""",
        new="""        # For transferring state from execute_model to subsequent sample_tokens call.
        self.execute_model_state: ExecuteModelState | None = None

        # Wave B4 target greedy local-argmax fail-closed tracking state.
        self._flan_req_greedy_eligible = np.zeros(self.max_num_reqs, dtype=np.bool_)
        self._flan_sampler_out_spec: dict[str, Any] | None = None
        self._flan_has_custom_sampler: bool = False""",
        marker="self._flan_req_greedy_eligible = np.zeros(self.max_num_reqs, dtype=np.bool_)",
        desc="model_runner: initialize target greedy local-argmax tracking fields",
    )

    apply_hunk(
        runner_py,
        old="""            custom = self.model_state.custom_sampler(self.sampler)

            if custom:""",
        new="""            custom = self.model_state.custom_sampler(self.sampler)
            self._flan_has_custom_sampler = bool(custom)

            if custom:""",
        marker="self._flan_has_custom_sampler = bool(custom)",
        desc="model_runner: record custom_sampler flag for fail-closed guard",
    )

    apply_hunk(
        runner_py,
        old="""        # Default pass: compiles the kernels the first real step uses (logits in
        # the model dtype, no per-request processing).
        self.sampler(logits, dummy_input_batch)""",
        new="""        # Default pass: compiles the kernels the first real step uses (logits in
        # the model dtype, no per-request processing).
        dummy_out = self.sampler(logits, dummy_input_batch)
        self._flan_record_sampler_output_spec(dummy_out)""",
        marker="self._flan_record_sampler_output_spec(dummy_out)",
        desc="model_runner: inspect live SamplerOutput schema during _dummy_sampler_run",
    )

    apply_hunk(
        runner_py,
        old="""        req_idx = self.req_states.remove_request(req_id)
        if req_idx is None:
            return False""",
        new="""        req_idx = self.req_states.remove_request(req_id)
        if req_idx is None:
            return False
        self._flan_req_greedy_eligible[req_idx] = False""",
        marker="self._flan_req_greedy_eligible[req_idx] = False",
        desc="model_runner: clear greedy eligibility flag on request removal",
    )

    apply_hunk(
        runner_py,
        old="""            if self.is_last_pp_rank and new_req_data.sampling_params is not None:
                assert self.sampler is not None
                self.sampler.add_request(req_index, new_req_data.sampling_params)""",
        new="""            if self.is_last_pp_rank and new_req_data.sampling_params is not None:
                assert self.sampler is not None
                self.sampler.add_request(req_index, new_req_data.sampling_params)
                self._flan_req_greedy_eligible[req_index] = (
                    _flan_is_sampling_params_greedy_eligible(
                        new_req_data.sampling_params
                    )
                )""",
        marker="self._flan_req_greedy_eligible[req_index] = (",
        desc="model_runner: record per-request greedy eligibility in add_requests",
    )

    apply_hunk(
        runner_py,
        old="""    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        shard_metadata = None
        global_input_batch = input_batch""",
        new="""    def _flan_record_sampler_output_spec(self, sample_out: Any) -> None:
        \"\"\"Validate and cache the exact SamplerOutput dataclass schema at startup.

        Fails closed (`self._flan_sampler_out_spec = None`) if SamplerOutput has
        any unexpected non-None field on a plain greedy pass.
        \"\"\"
        if not dataclasses.is_dataclass(sample_out):
            self._flan_sampler_out_spec = None
            return
        fields = [f.name for f in dataclasses.fields(sample_out)]
        if "sampled_token_ids" not in fields:
            self._flan_sampler_out_spec = None
            return
        known = {"sampled_token_ids", "num_sampled", "num_rejected"}
        extra_none_fields: list[str] = []
        for fname in fields:
            if fname in known:
                continue
            if getattr(sample_out, fname) is not None:
                self._flan_sampler_out_spec = None
                return
            extra_none_fields.append(fname)
        sampled = sample_out.sampled_token_ids
        ns = getattr(sample_out, "num_sampled", None)
        nr = getattr(sample_out, "num_rejected", None)
        self._flan_sampler_out_spec = {
            "cls": type(sample_out),
            "sampled_dtype": sampled.dtype,
            "sampled_ndim": sampled.ndim,
            "has_num_sampled": "num_sampled" in fields,
            "has_num_rejected": "num_rejected" in fields,
            "num_sampled_dtype": ns.dtype if isinstance(ns, torch.Tensor) else None,
            "num_rejected_dtype": nr.dtype if isinstance(nr, torch.Tensor) else None,
            "extra_none_fields": tuple(extra_none_fields),
        }

    def _can_use_target_greedy_local_argmax(
        self,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> bool:
        if os.environ.get("FLAN_ML5_TARGET_GREEDY_LOCAL_ARGMAX", "1") != "1":
            return False
        if self._flan_sampler_out_spec is None:
            return False
        if input_batch.num_reqs <= 0:
            return False
        if getattr(input_batch, "has_prefill", False):
            return False
        is_pref_np = getattr(input_batch, "is_prefilling_np", None)
        if is_pref_np is not None and any(bool(x) for x in is_pref_np):
            return False
        if int(input_batch.logits_indices.shape[0]) != int(
            input_batch.num_reqs + input_batch.num_draft_tokens
        ):
            return False
        if grammar_output is not None or getattr(
            input_batch, "has_structured_output_reqs", False
        ):
            return False
        if (
            self.masked_token_ids is not None
            or self.batch_sharder is not None
            or self.is_encoder_decoder
            or self.is_pooling_model
            or self.lora_config is not None
            or self._flan_has_custom_sampler
            or self.vllm_config.watermark_config is not None
            or self.adaptive_verification is not None
            or getattr(input_batch, "num_admitted_draft_tokens", None) is not None
            or self.model_config.enable_trace_replay
            or self.model_config.return_sampling_mask
            or bool(self.model_config.logits_processors)
            or self.model_state.num_new_sampled_tokens_per_step != 1
        ):
            return False
        sampler = self.sampler
        if sampler is None:
            return False
        if (
            getattr(sampler, "compute_nans", False)
            or getattr(sampler, "enable_trace_replay", False)
            or getattr(sampler, "return_sampling_mask", False)
            or bool(getattr(sampler, "custom_logits_processors", None))
            or bool(getattr(getattr(sampler, "logitsprocs", None), "all", None))
        ):
            return False
        # Verify all active requests in this batch are pure-greedy eligible.
        idx_np = input_batch.idx_mapping_np
        if idx_np is None or len(idx_np) != input_batch.num_reqs:
            return False
        if not bool(self._flan_req_greedy_eligible[idx_np].all()):
            return False
        resolved = _flan_resolve_target_lm_head_and_lp(self.model)
        if resolved is None:
            return False
        lm_head, lp = resolved
        if (
            getattr(lm_head, "tp_size", 1) <= 1
            or getattr(lp, "logits_as_input", False)
            or float(getattr(lp, "scale", 0.0)) <= 0.0
            or (
                getattr(lp, "soft_cap", None) is not None
                and float(lp.soft_cap) <= 0.0
            )
        ):
            return False
        return True

    def _sample_target_greedy_local_argmax(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        spec = self._flan_sampler_out_spec
        assert spec is not None
        resolved = _flan_resolve_target_lm_head_and_lp(self.model)
        assert resolved is not None
        lm_head, lp = resolved

        sample_hidden_states = hidden_states[input_batch.logits_indices]
        top_tokens = lp.get_top_tokens(
            lm_head,
            sample_hidden_states,
            embedding_bias=getattr(lm_head, "bias", None),
        )
        device = top_tokens.device
        num_reqs = input_batch.num_reqs
        sampled_dtype = spec["sampled_dtype"]
        ns_dtype = spec["num_sampled_dtype"] or torch.int32
        nr_dtype = spec["num_rejected_dtype"] or torch.int32

        if input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
            from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
                get_num_sampled_and_rejected,
            )

            if spec["sampled_ndim"] == 2:
                sampled_token_ids = top_tokens.unsqueeze(1).to(sampled_dtype)
            else:
                sampled_token_ids = top_tokens.to(sampled_dtype)
            num_sampled, num_rejected = get_num_sampled_and_rejected(
                input_batch.seq_lens.new_empty(num_reqs),
                input_batch.seq_lens,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
                self.req_states.prefill_len.gpu,
                single_token=True,
            )
            num_sampled = num_sampled.to(ns_dtype)
            num_rejected = num_rejected.to(nr_dtype)
        else:
            from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
                gather_draft_sampled,
                get_num_sampled_and_rejected,
            )

            width = self.decode_query_len
            starts = input_batch.cu_num_logits[:-1].to(torch.int64)
            counts = (
                input_batch.cu_num_logits[1:] - input_batch.cu_num_logits[:-1]
            ).to(torch.int64)
            num_drafts = counts - 1
            col = torch.arange(width, device=device, dtype=torch.int64).unsqueeze(0)
            max_idx = max(int(top_tokens.shape[0]) - 1, 0)
            gather_idx = (starts.unsqueeze(1) + col).clamp(max=max_idx)
            target_2d = top_tokens[gather_idx]

            draft_sampled, _ = gather_draft_sampled(
                input_batch.input_ids,
                input_batch.positions,
                input_batch.logits_indices,
                input_batch.expanded_idx_mapping,
                input_batch.expanded_local_pos,
                self.req_states.prefill_len.gpu,
            )
            draft_pos = torch.arange(
                width - 1, device=device, dtype=torch.int64
            ).unsqueeze(0)
            draft_gather_idx = (starts.unsqueeze(1) + 1 + draft_pos).clamp(max=max_idx)
            draft_cols = draft_sampled[draft_gather_idx].to(torch.int64)
            matches = (draft_pos < num_drafts.unsqueeze(1)) & (
                draft_cols == target_2d[:, :-1]
            )
            prefix_ok = matches.to(torch.int32).cumprod(dim=1).bool()
            num_accepted = prefix_ok.sum(dim=1)
            num_sampled_i64 = num_accepted + 1
            keep_mask = col < num_sampled_i64.unsqueeze(1)
            sampled_token_ids = torch.where(
                keep_mask,
                target_2d,
                torch.full_like(target_2d, -1),
            ).to(sampled_dtype)
            num_sampled, num_rejected = get_num_sampled_and_rejected(
                num_sampled_i64.to(ns_dtype),
                input_batch.seq_lens,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
                self.req_states.prefill_len.gpu,
                single_token=False,
            )
            num_sampled = num_sampled.to(ns_dtype)
            num_rejected = num_rejected.to(nr_dtype)

        kwargs: dict[str, Any] = {"sampled_token_ids": sampled_token_ids}
        if spec["has_num_sampled"]:
            kwargs["num_sampled"] = num_sampled
        if spec["has_num_rejected"]:
            kwargs["num_rejected"] = num_rejected
        for fname in spec["extra_none_fields"]:
            kwargs[fname] = None
        sampler_output = spec["cls"](**kwargs)
        return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected

    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        if self._can_use_target_greedy_local_argmax(input_batch, grammar_output):
            return self._sample_target_greedy_local_argmax(hidden_states, input_batch)
        shard_metadata = None
        global_input_batch = input_batch""",
        marker="def _can_use_target_greedy_local_argmax(",
        desc="model_runner: add fail-closed target greedy local-argmax fast-path in sample()",
    )

    # =========================================================================
    # Patch 2b & 4b: mtp.py — TP=2 PCIe IPC pair exchange + MAX_M=64 shortlist
    # =========================================================================
    mtp_py = ml5_dir / "mtp.py"

    apply_hunk(
        mtp_py,
        old="""    def _reduce_local_argmax(
        self,
        local_max_vals: torch.Tensor,
        global_indices: torch.Tensor,
        tp_size: int,
    ) -> torch.Tensor:
        global_indices = global_indices.to(torch.int64)
        if tp_size == 1:
            return global_indices
        local_pair = torch.stack(""",
        new="""    def _reduce_local_argmax(
        self,
        local_max_vals: torch.Tensor,
        global_indices: torch.Tensor,
        tp_size: int,
    ) -> torch.Tensor:
        global_indices = global_indices.to(torch.int64)
        if tp_size == 1:
            return global_indices
        if tp_size == 2:
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                flan_tp2_reduce_local_argmax,
            )

            fast_top = flan_tp2_reduce_local_argmax(local_max_vals, global_indices)
            if fast_top is not None:
                return fast_top
        local_pair = torch.stack(""",
        marker="fast_top = flan_tp2_reduce_local_argmax(local_max_vals, global_indices)",
        desc="mtp: route TP=2 _reduce_local_argmax through PCIe IPC pair exchange when available",
    )

    # Note: keep MTP shortlist (32768x3072) at m <= 32 because CUTLASS TMA beats w8a16 at M=48..64
    # for large N=32768 (>12.5M weight elems). Draft steps run at M=num_reqs <= 16 anyway.

    # =========================================================================
    # Patch 4c: flashinfer.py — skip _flan_ws_linear for vision_encoder layers
    #   (+50 MiB/GPU VRAM saved for free; Pixtral vision runs at M >= 576)
    # =========================================================================
    fi_mxfp8_py = vllm_root / "model_executor/kernels/linear/mxfp8/flashinfer.py"
    apply_hunk(
        fi_mxfp8_py,
        old="""        _ws_linear = weight_scale_2d.view(torch.uint8).contiguous()
        _existing_ws = getattr(layer, "_flan_ws_linear", None)
        if (
            isinstance(_existing_ws, torch.Tensor)
            and _existing_ws.device == _ws_linear.device
            and _existing_ws.shape == _ws_linear.shape
            and _existing_ws.dtype == _ws_linear.dtype
            and _existing_ws.is_contiguous()
        ):
            _existing_ws.copy_(_ws_linear)
        else:
            layer._flan_ws_linear = _ws_linear.clone()
        import vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m  # noqa: F401
        replace_parameter(layer, "weight", weight.contiguous())
        replace_parameter(layer, "weight_scale", weight_scale_swizzled.contiguous())""",
        new="""        import os as _os

        _layer_prefix = getattr(layer, "prefix", "")
        _skip_flan_ws_linear = (
            _os.environ.get("FLAN_ML5_SKIP_VISION_WS_LINEAR", "1") == "1"
            and isinstance(_layer_prefix, str)
            and "vision_encoder." in _layer_prefix
        )
        if not _skip_flan_ws_linear:
            _ws_linear = weight_scale_2d.view(torch.uint8).contiguous()
            _existing_ws = getattr(layer, "_flan_ws_linear", None)
            if (
                isinstance(_existing_ws, torch.Tensor)
                and _existing_ws.device == _ws_linear.device
                and _existing_ws.shape == _ws_linear.shape
                and _existing_ws.dtype == _ws_linear.dtype
                and _existing_ws.is_contiguous()
            ):
                _existing_ws.copy_(_ws_linear)
            else:
                layer._flan_ws_linear = _ws_linear.clone()
            import vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m  # noqa: F401
        replace_parameter(layer, "weight", weight.contiguous())
        replace_parameter(layer, "weight_scale", weight_scale_swizzled.contiguous())""",
        marker="FLAN_ML5_SKIP_VISION_WS_LINEAR",
        desc="flashinfer: skip _flan_ws_linear allocation for vision_encoder layers (+50 MiB/GPU)",
    )

    # =========================================================================
    # Patch 4d: wide_residual.py — bump default FLAN_ML5_FAST_MXFP8_MAX_M to 64
    # =========================================================================
    wr_py = ml5_dir / "wide_residual.py"
    apply_hunk(
        wr_py,
        old='int(_os.environ.get("FLAN_ML5_FAST_MXFP8_MAX_M", "32"))',
        alt_olds=('int(_os.environ.get("FLAN_ML5_FAST_MXFP8_MAX_M", "8"))',),
        new='int(_os.environ.get("FLAN_ML5_FAST_MXFP8_MAX_M", "64"))',
        marker='int(_os.environ.get("FLAN_ML5_FAST_MXFP8_MAX_M", "64"))',
        desc="wide_residual: bump default FLAN_ML5_FAST_MXFP8_MAX_M to 64",
    )

    # =========================================================================
    # Patch 5: gdp_decode_prep.py + gdp.py — Eliminate all 4 BF16 copies/layer
    #   (k grid=36, v grid=18, beta grid=1, gate grid=6) + 31/32 scatter_gathers
    # =========================================================================
    gdp_prep_py = ml5_dir / "gdp_decode_prep.py"

    apply_hunk(
        gdp_prep_py,
        old="""    k_out_ptr: tl.tensor,
    v_out_ptr: tl.tensor,
    num_seqs: tl.tensor,
    num_tokens: tl.tensor,
    DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    IS_SPEC: tl.constexpr,
    LAUNCH_PDL: tl.constexpr,
    CAST_W_BEFORE_WAIT: tl.constexpr,
    SPLIT_KV: tl.constexpr,
    K_HEADS: tl.constexpr,
    K_HEAD_DIM: tl.constexpr,
    V_HEADS: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    UPDATES: tl.constexpr,
) -> None:
    c = block * BLOCK_C + tl.arange(0, BLOCK_C)
    m = c < DIM""",
        new="""    k_out_ptr: tl.tensor,
    v_out_ptr: tl.tensor,
    gate_in_ptr: tl.tensor,
    stride_gate_in_tok: tl.tensor,
    gate_out_ptr: tl.tensor,
    num_seqs: tl.tensor,
    num_tokens: tl.tensor,
    DIM: tl.constexpr,
    GATE_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    IS_SPEC: tl.constexpr,
    LAUNCH_PDL: tl.constexpr,
    CAST_W_BEFORE_WAIT: tl.constexpr,
    SPLIT_KV: tl.constexpr,
    COPY_GATE: tl.constexpr,
    K_HEADS: tl.constexpr,
    K_HEAD_DIM: tl.constexpr,
    V_HEADS: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    UPDATES: tl.constexpr,
) -> None:
    c = block * BLOCK_C + tl.arange(0, BLOCK_C)
    m = c < DIM
    if COPY_GATE:
        gm = (c >= DIM) & (c < DIM + GATE_DIM)
        gc = tl.where(gm, c - DIM, 0)""",
        marker="COPY_GATE: tl.constexpr,",
        desc="gdp_decode_prep: add fused gate-copy parameters to _conv",
    )

    apply_hunk(
        gdp_prep_py,
        old="""            if SPLIT_KV:
                _store_split_qkv(
                    x_ptr, stride_x_tok, k_out_ptr, v_out_ptr, q_start + t, c, m,
                    acc, K_HEADS, K_HEAD_DIM, V_HEADS, V_HEAD_DIM, UPDATES,
                )  # fmt: skip
            else:
                tl.store(xp, acc, m)
            s0, s1, s2 = s1, s2, xv.to(s0.dtype)
    elif SPLIT_KV:
        # The tokens of windows without state keep their raw k and v, as in place.
        _copy_split_kv(
            x_ptr, stride_x_tok, k_out_ptr, v_out_ptr, q_start, q_start + seqlen, c,
            m, K_HEADS, K_HEAD_DIM, V_HEADS, V_HEAD_DIM, UPDATES,
        )  # fmt: skip
    # Nested: a constexpr gate around a runtime test.
    if SPLIT_KV:  # noqa: SIM102
        # So do the CUDA-graph padding tokens after the last window's.
        if seq == num_seqs - 1:
            _copy_split_kv(
                x_ptr, stride_x_tok, k_out_ptr, v_out_ptr, q_start + seqlen,
                num_tokens, c, m, K_HEADS, K_HEAD_DIM, V_HEADS, V_HEAD_DIM, UPDATES,
            )  # fmt: skip""",
        new="""            if SPLIT_KV:
                _store_split_qkv(
                    x_ptr, stride_x_tok, k_out_ptr, v_out_ptr, q_start + t, c, m,
                    acc, K_HEADS, K_HEAD_DIM, V_HEADS, V_HEAD_DIM, UPDATES,
                )  # fmt: skip
            else:
                tl.store(xp, acc, m)
            if COPY_GATE:
                tok_i64 = (q_start + t).to(tl.int64)
                gv = tl.load(
                    gate_in_ptr + tok_i64 * stride_gate_in_tok + gc, gm, 0.0
                )
                tl.store(gate_out_ptr + tok_i64 * GATE_DIM + gc, gv, gm)
            s0, s1, s2 = s1, s2, xv.to(s0.dtype)
    elif SPLIT_KV or COPY_GATE:
        # The tokens of windows without state keep their raw k and v, as in place.
        _copy_split_kv(
            x_ptr, stride_x_tok, k_out_ptr, v_out_ptr,
            gate_in_ptr, stride_gate_in_tok, gate_out_ptr,
            q_start, q_start + seqlen, c, m,
            K_HEADS, K_HEAD_DIM, V_HEADS, V_HEAD_DIM, UPDATES,
            DIM, GATE_DIM, SPLIT_KV, COPY_GATE,
        )  # fmt: skip
    # Nested: a constexpr gate around a runtime test.
    if SPLIT_KV or COPY_GATE:  # noqa: SIM102
        # So do the CUDA-graph padding tokens after the last window's.
        if seq == num_seqs - 1:
            _copy_split_kv(
                x_ptr, stride_x_tok, k_out_ptr, v_out_ptr,
                gate_in_ptr, stride_gate_in_tok, gate_out_ptr,
                q_start + seqlen, num_tokens, c, m,
                K_HEADS, K_HEAD_DIM, V_HEADS, V_HEAD_DIM, UPDATES,
                DIM, GATE_DIM, SPLIT_KV, COPY_GATE,
            )  # fmt: skip""",
        marker="elif SPLIT_KV or COPY_GATE:",
        desc="gdp_decode_prep: fuse gate copy into _conv (reuses idle lanes on last conv block)",
    )

    apply_hunk(
        gdp_prep_py,
        old="""@triton.jit
def _copy_split_kv(
    x_ptr: tl.tensor,
    stride_x_tok: tl.tensor,
    k_out_ptr: tl.tensor,
    v_out_ptr: tl.tensor,
    start: tl.tensor,
    end: tl.tensor,
    c: tl.tensor,
    m: tl.tensor,
    K_HEADS: tl.constexpr,
    K_HEAD_DIM: tl.constexpr,
    V_HEADS: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    UPDATES: tl.constexpr,
) -> None:
    \"\"\"`_store_split_qkv` of tokens [start, end) unconvolved.\"\"\"
    for tok in tl.range(start, end):
        xv = tl.load(x_ptr + tok * stride_x_tok + c, m, 0.0)
        _store_split_qkv(
            x_ptr, stride_x_tok, k_out_ptr, v_out_ptr, tok, c, m, xv, K_HEADS,
            K_HEAD_DIM, V_HEADS, V_HEAD_DIM, UPDATES,
        )  # fmt: skip""",
        new="""@triton.jit
def _copy_split_kv(
    x_ptr: tl.tensor,
    stride_x_tok: tl.tensor,
    k_out_ptr: tl.tensor,
    v_out_ptr: tl.tensor,
    gate_in_ptr: tl.tensor,
    stride_gate_in_tok: tl.tensor,
    gate_out_ptr: tl.tensor,
    start: tl.tensor,
    end: tl.tensor,
    c: tl.tensor,
    m: tl.tensor,
    K_HEADS: tl.constexpr,
    K_HEAD_DIM: tl.constexpr,
    V_HEADS: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    UPDATES: tl.constexpr,
    DIM: tl.constexpr,
    GATE_DIM: tl.constexpr,
    SPLIT_KV: tl.constexpr,
    COPY_GATE: tl.constexpr,
) -> None:
    \"\"\"`_store_split_qkv` (and optional contiguous gate copy) of tokens [start, end).\"\"\"
    if COPY_GATE:
        gm = (c >= DIM) & (c < DIM + GATE_DIM)
        gc = tl.where(gm, c - DIM, 0)
    for tok in tl.range(start, end):
        if SPLIT_KV:
            xv = tl.load(x_ptr + tok * stride_x_tok + c, m, 0.0)
            _store_split_qkv(
                x_ptr, stride_x_tok, k_out_ptr, v_out_ptr, tok, c, m, xv, K_HEADS,
                K_HEAD_DIM, V_HEADS, V_HEAD_DIM, UPDATES,
            )  # fmt: skip
        if COPY_GATE:
            tok_i64 = tok.to(tl.int64)
            gv = tl.load(gate_in_ptr + tok_i64 * stride_gate_in_tok + gc, gm, 0.0)
            tl.store(gate_out_ptr + tok_i64 * GATE_DIM + gc, gv, gm)""",
        marker="if COPY_GATE:\n            tok_i64 = tok.to(tl.int64)",
        desc="gdp_decode_prep: extend _copy_split_kv with optional contiguous gate copy",
    )

    apply_hunk(
        gdp_prep_py,
        old="""    k_out_ptr: tl.tensor,
    v_out_ptr: tl.tensor,
    num_seqs: tl.tensor,
    num_tokens: tl.tensor,
    null_block_id: tl.tensor,
    num_proj_programs: tl.tensor,
    DIM: tl.constexpr,
    K: tl.constexpr,
    HEADS: tl.constexpr,
    UPDATES: tl.constexpr,
    IS_SPEC: tl.constexpr,
    LAUNCH_PDL: tl.constexpr,
    SPLIT_KV: tl.constexpr,
    K_HEADS: tl.constexpr,
    K_HEAD_DIM: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr = _GEMV_BLOCK_C,
    BLOCK_K: tl.constexpr = _GEMV_BLOCK_K,
) -> None:
    pid = tl.program_id(0)
    if pid >= num_proj_programs:
        num_conv_blocks: tl.constexpr = tl.cdiv(DIM, BLOCK_C)
        conv_pid = pid - num_proj_programs
        _conv(
            x_ptr,
            stride_x_tok,
            conv_state_ptr,
            stride_cs_seq,
            stride_cs_dim,
            stride_cs_tok,
            conv_weight_ptr,
            state_indices_ptr,
            stride_si,
            query_start_loc_ptr,
            num_accepted_tokens_ptr,
            null_block_id,
            (conv_pid // num_conv_blocks).to(tl.int64),
            conv_pid % num_conv_blocks,
            k_out_ptr,
            v_out_ptr,
            num_seqs,
            num_tokens,
            DIM,
            BLOCK_C,
            IS_SPEC,
            LAUNCH_PDL,
            CAST_W_BEFORE_WAIT=True,
            SPLIT_KV=SPLIT_KV,
            K_HEADS=K_HEADS,
            K_HEAD_DIM=K_HEAD_DIM,
            V_HEADS=HEADS,
            V_HEAD_DIM=V_HEAD_DIM,
            UPDATES=UPDATES,
        )""",
        new="""    k_out_ptr: tl.tensor,
    v_out_ptr: tl.tensor,
    gate_in_ptr: tl.tensor,
    stride_gate_in_tok: tl.tensor,
    gate_out_ptr: tl.tensor,
    num_seqs: tl.tensor,
    num_tokens: tl.tensor,
    null_block_id: tl.tensor,
    num_proj_programs: tl.tensor,
    DIM: tl.constexpr,
    GATE_DIM: tl.constexpr,
    K: tl.constexpr,
    HEADS: tl.constexpr,
    UPDATES: tl.constexpr,
    IS_SPEC: tl.constexpr,
    LAUNCH_PDL: tl.constexpr,
    SPLIT_KV: tl.constexpr,
    COPY_GATE: tl.constexpr,
    K_HEADS: tl.constexpr,
    K_HEAD_DIM: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr = _GEMV_BLOCK_C,
    BLOCK_K: tl.constexpr = _GEMV_BLOCK_K,
) -> None:
    pid = tl.program_id(0)
    if pid >= num_proj_programs:
        conv_dim: tl.constexpr = DIM + GATE_DIM if COPY_GATE else DIM
        num_conv_blocks: tl.constexpr = tl.cdiv(conv_dim, BLOCK_C)
        conv_pid = pid - num_proj_programs
        _conv(
            x_ptr,
            stride_x_tok,
            conv_state_ptr,
            stride_cs_seq,
            stride_cs_dim,
            stride_cs_tok,
            conv_weight_ptr,
            state_indices_ptr,
            stride_si,
            query_start_loc_ptr,
            num_accepted_tokens_ptr,
            null_block_id,
            (conv_pid // num_conv_blocks).to(tl.int64),
            conv_pid % num_conv_blocks,
            k_out_ptr,
            v_out_ptr,
            gate_in_ptr,
            stride_gate_in_tok,
            gate_out_ptr,
            num_seqs,
            num_tokens,
            DIM,
            GATE_DIM,
            BLOCK_C,
            IS_SPEC,
            LAUNCH_PDL,
            CAST_W_BEFORE_WAIT=True,
            SPLIT_KV=SPLIT_KV,
            COPY_GATE=COPY_GATE,
            K_HEADS=K_HEADS,
            K_HEAD_DIM=K_HEAD_DIM,
            V_HEADS=HEADS,
            V_HEAD_DIM=V_HEAD_DIM,
            UPDATES=UPDATES,
        )""",
        marker="conv_dim: tl.constexpr = DIM + GATE_DIM if COPY_GATE else DIM\n        num_conv_blocks: tl.constexpr = tl.cdiv(conv_dim, BLOCK_C)\n        conv_pid = pid - num_proj_programs",
        desc="gdp_decode_prep: wire gate copy args into _gdn_decode_prep_gemv_kernel",
    )

    apply_hunk(
        gdp_prep_py,
        old="""    k_out_ptr: tl.tensor,
    v_out_ptr: tl.tensor,
    num_seqs: tl.tensor,
    partials_ptr: tl.tensor,
    semaphores_ptr: tl.tensor,
    batch: tl.tensor,
    null_block_id: tl.tensor,
    num_gemm_programs: tl.tensor,
    DIM: tl.constexpr,
    K: tl.constexpr,
    HEADS: tl.constexpr,
    UPDATES: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_K_BLOCKS: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    IS_SPEC: tl.constexpr,
    LAUNCH_PDL: tl.constexpr,
    SPLIT_KV: tl.constexpr,
    K_HEADS: tl.constexpr,
    K_HEAD_DIM: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    BLOCK_K: tl.constexpr = _GEMM_BLOCK_K,
    NUM_STAGES: tl.constexpr = _GEMM_NUM_STAGES,
) -> None:
    pid = tl.program_id(0)
    if pid >= num_gemm_programs:
        num_conv_blocks: tl.constexpr = tl.cdiv(DIM, BLOCK_C)
        conv_pid = pid - num_gemm_programs
        _conv(
            x_ptr,
            stride_x_tok,
            conv_state_ptr,
            stride_cs_seq,
            stride_cs_dim,
            stride_cs_tok,
            conv_weight_ptr,
            state_indices_ptr,
            stride_si,
            query_start_loc_ptr,
            num_accepted_tokens_ptr,
            null_block_id,
            (conv_pid // num_conv_blocks).to(tl.int64),
            conv_pid % num_conv_blocks,
            k_out_ptr,
            v_out_ptr,
            num_seqs,
            batch,
            DIM,
            BLOCK_C,
            IS_SPEC,
            LAUNCH_PDL,
            CAST_W_BEFORE_WAIT=False,
            SPLIT_KV=SPLIT_KV,
            K_HEADS=K_HEADS,
            K_HEAD_DIM=K_HEAD_DIM,
            V_HEADS=HEADS,
            V_HEAD_DIM=V_HEAD_DIM,
            UPDATES=UPDATES,
        )""",
        new="""    k_out_ptr: tl.tensor,
    v_out_ptr: tl.tensor,
    gate_in_ptr: tl.tensor,
    stride_gate_in_tok: tl.tensor,
    gate_out_ptr: tl.tensor,
    num_seqs: tl.tensor,
    partials_ptr: tl.tensor,
    semaphores_ptr: tl.tensor,
    batch: tl.tensor,
    null_block_id: tl.tensor,
    num_gemm_programs: tl.tensor,
    DIM: tl.constexpr,
    GATE_DIM: tl.constexpr,
    K: tl.constexpr,
    HEADS: tl.constexpr,
    UPDATES: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_K_BLOCKS: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    IS_SPEC: tl.constexpr,
    LAUNCH_PDL: tl.constexpr,
    SPLIT_KV: tl.constexpr,
    COPY_GATE: tl.constexpr,
    K_HEADS: tl.constexpr,
    K_HEAD_DIM: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    BLOCK_K: tl.constexpr = _GEMM_BLOCK_K,
    NUM_STAGES: tl.constexpr = _GEMM_NUM_STAGES,
) -> None:
    pid = tl.program_id(0)
    if pid >= num_gemm_programs:
        conv_dim: tl.constexpr = DIM + GATE_DIM if COPY_GATE else DIM
        num_conv_blocks: tl.constexpr = tl.cdiv(conv_dim, BLOCK_C)
        conv_pid = pid - num_gemm_programs
        _conv(
            x_ptr,
            stride_x_tok,
            conv_state_ptr,
            stride_cs_seq,
            stride_cs_dim,
            stride_cs_tok,
            conv_weight_ptr,
            state_indices_ptr,
            stride_si,
            query_start_loc_ptr,
            num_accepted_tokens_ptr,
            null_block_id,
            (conv_pid // num_conv_blocks).to(tl.int64),
            conv_pid % num_conv_blocks,
            k_out_ptr,
            v_out_ptr,
            gate_in_ptr,
            stride_gate_in_tok,
            gate_out_ptr,
            num_seqs,
            batch,
            DIM,
            GATE_DIM,
            BLOCK_C,
            IS_SPEC,
            LAUNCH_PDL,
            CAST_W_BEFORE_WAIT=False,
            SPLIT_KV=SPLIT_KV,
            COPY_GATE=COPY_GATE,
            K_HEADS=K_HEADS,
            K_HEAD_DIM=K_HEAD_DIM,
            V_HEADS=HEADS,
            V_HEAD_DIM=V_HEAD_DIM,
            UPDATES=UPDATES,
        )""",
        marker="conv_dim: tl.constexpr = DIM + GATE_DIM if COPY_GATE else DIM\n        num_conv_blocks: tl.constexpr = tl.cdiv(conv_dim, BLOCK_C)\n        conv_pid = pid - num_gemm_programs",
        desc="gdp_decode_prep: wire gate copy args into _gdn_decode_prep_gemm_kernel",
    )

    apply_hunk(
        gdp_prep_py,
        old="""    query_start_loc: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    kv_out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:""",
        new="""    query_start_loc: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    kv_out: tuple[torch.Tensor, torch.Tensor] | None = None,
    gate_copy: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:""",
        marker="gate_copy: tuple[torch.Tensor, torch.Tensor] | None = None,",
        desc="gdp_decode_prep: accept optional gate_copy=(gate_in, gate_out) in gdn_decode_prep",
    )

    apply_hunk(
        gdp_prep_py,
        old="""    out = hidden_states.new_empty(num_tokens, num_rows)
    if not num_tokens:
        return _split_decay_beta(out, num_heads, num_householder, split_kv)
    qsl = state_indices if query_start_loc is None else query_start_loc
    accepted = state_indices if num_accepted_tokens is None else num_accepted_tokens
    launch_pdl = current_platform.is_arch_support_pdl()
    common_args = (
        mixed_qkv,
        mixed_qkv.stride(0),
        conv_state,
        *conv_state.stride(),
        conv_weight,
        state_indices,
        state_indices.stride(0),
        qsl,
        accepted,
        hidden_states,
        hidden_states.stride(0),
        decay_beta_weight,
        decay_beta_weight.stride(0),
        out,
        k_out,
        v_out,
        num_seqs,
    )
    common_kw = {
        "DIM": dim,
        "K": hidden,
        "HEADS": num_heads,
        "UPDATES": num_householder,
        "IS_SPEC": is_spec,
        "LAUNCH_PDL": launch_pdl,
        "SPLIT_KV": split_kv,
        "K_HEADS": k_heads,
        "K_HEAD_DIM": k_head_dim,
        "V_HEAD_DIM": v_head_dim,
        "launch_pdl": launch_pdl,
    }
    if num_tokens <= _MAX_GEMV_BATCH:
        num_conv_blocks = triton.cdiv(dim, _GEMV_BLOCK_C)
        num_proj_programs = num_tokens * num_rows
        _gdn_decode_prep_gemv_kernel[(num_proj_programs + num_seqs * num_conv_blocks,)](
            *common_args,
            num_tokens,
            null_block_id,
            num_proj_programs,
            num_warps=8,
            num_stages=2,
            **common_kw,
        )
        return _split_decay_beta(out, num_heads, num_householder, split_kv)

    block_m, split_k, block_c = (16, 16, 1024) if num_tokens <= 512 else (32, 5, 2048)
    num_conv_blocks = triton.cdiv(dim, block_c)""",
        new="""    copy_gate = gate_copy is not None
    gate_dim = 0
    gate_in = gate_out = mixed_qkv
    stride_gate_in_tok = mixed_qkv.stride(0)
    if gate_copy is not None:
        gate_in, gate_out = gate_copy
        gate_dim = gate_out.shape[1]
        stride_gate_in_tok = gate_in.stride(0)
        assert (
            gate_in.shape == (num_tokens, gate_dim)
            and gate_out.shape == (num_tokens, gate_dim)
            and gate_in.stride(1) == 1
            and gate_out.is_contiguous()
            and gate_in.dtype == gate_out.dtype
        ), f"Expected matching [tokens, gate_dim] contiguous gate_out, got {gate_in.shape=} {gate_out.shape=}"
    out = hidden_states.new_empty(num_tokens, num_rows)
    if not num_tokens:
        return _split_decay_beta(out, num_heads, num_householder, split_kv)
    qsl = state_indices if query_start_loc is None else query_start_loc
    accepted = state_indices if num_accepted_tokens is None else num_accepted_tokens
    launch_pdl = current_platform.is_arch_support_pdl()
    conv_total_dim = dim + gate_dim if copy_gate else dim
    common_args = (
        mixed_qkv,
        mixed_qkv.stride(0),
        conv_state,
        *conv_state.stride(),
        conv_weight,
        state_indices,
        state_indices.stride(0),
        qsl,
        accepted,
        hidden_states,
        hidden_states.stride(0),
        decay_beta_weight,
        decay_beta_weight.stride(0),
        out,
        k_out,
        v_out,
        gate_in,
        stride_gate_in_tok,
        gate_out,
        num_seqs,
    )
    common_kw = {
        "DIM": dim,
        "GATE_DIM": gate_dim,
        "K": hidden,
        "HEADS": num_heads,
        "UPDATES": num_householder,
        "IS_SPEC": is_spec,
        "LAUNCH_PDL": launch_pdl,
        "SPLIT_KV": split_kv,
        "COPY_GATE": copy_gate,
        "K_HEADS": k_heads,
        "K_HEAD_DIM": k_head_dim,
        "V_HEAD_DIM": v_head_dim,
        "launch_pdl": launch_pdl,
    }
    if num_tokens <= _MAX_GEMV_BATCH:
        num_conv_blocks = triton.cdiv(conv_total_dim, _GEMV_BLOCK_C)
        num_proj_programs = num_tokens * num_rows
        _gdn_decode_prep_gemv_kernel[(num_proj_programs + num_seqs * num_conv_blocks,)](
            *common_args,
            num_tokens,
            null_block_id,
            num_proj_programs,
            num_warps=8,
            num_stages=2,
            **common_kw,
        )
        return _split_decay_beta(out, num_heads, num_householder, split_kv)

    block_m, split_k, block_c = (16, 16, 1024) if num_tokens <= 512 else (32, 5, 2048)
    num_conv_blocks = triton.cdiv(conv_total_dim, block_c)""",
        marker="conv_total_dim = dim + gate_dim if copy_gate else dim",
        desc="gdp_decode_prep: launch fused gate copy in gdn_decode_prep",
    )

    gdp_py = ml5_dir / "gdp.py"

    apply_hunk(
        gdp_py,
        old="""    output: torch.Tensor,
    window_slots: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:""",
        new="""    output: torch.Tensor,
    window_slots: tuple[torch.Tensor, torch.Tensor] | None = None,
    kv_update_major: bool = False,
) -> None:""",
        marker="kv_update_major: bool = False,",
        desc="gdp: accept kv_update_major in gated_delta_net_decode_fp32_state",
    )

    apply_hunk(
        gdp_py,
        old="""    num_tokens, num_heads, key_dim = q.shape
    num_householder, value_dim = v.shape[2], v.shape[3]""",
        new="""    num_tokens, num_heads, key_dim = q.shape
    num_householder = v.shape[1] if kv_update_major else v.shape[2]
    value_dim = v.shape[3]""",
        marker="num_householder = v.shape[1] if kv_update_major else v.shape[2]",
        desc="gdp: read update-major v.shape when kv_update_major=True",
    )

    apply_hunk(
        gdp_py,
        old="""    # Cake needs a stride-1 head dim: `gdn_decode_prep`'s update-major betas have
    # one, the projection's head-major ones need a copy.
    beta_updates = beta_logits.transpose(1, 2)
    if beta_updates.stride(-1) != 1:
        beta_updates = beta_updates.contiguous()
    cake_gated_delta_product_mtp(
        # The kernel takes [windows, tokens, (updates,) heads, dim] views.
        q.reshape(batch, width, num_heads, key_dim),
        k.transpose(1, 2).reshape(batch, width, num_householder, num_heads, key_dim),
        v.transpose(1, 2).reshape(batch, width, num_householder, num_heads, value_dim),
        ssm_state,
        read_slots,
        a_log,
        decay.reshape(batch, width, num_heads),
        dt_bias,
        beta_updates.reshape(batch, width, num_householder, num_heads),""",
        new="""    # Cake needs a stride-1 head dim: `gdn_decode_prep`'s update-major betas have
    # one, the projection's head-major ones need a copy.
    beta_updates = beta_logits.transpose(1, 2)
    if beta_updates.stride(-1) != 1:
        beta_updates = beta_updates.contiguous()
    q_view = q.unflatten(0, (batch, width))
    if kv_update_major:
        k_view = k.view(batch, width, num_householder, num_heads, key_dim)
        v_view = v.view(batch, width, num_householder, num_heads, value_dim)
    else:
        k_view = k.transpose(1, 2).reshape(
            batch, width, num_householder, num_heads, key_dim
        )
        v_view = v.transpose(1, 2).reshape(
            batch, width, num_householder, num_heads, value_dim
        )
    decay_view = decay.unflatten(0, (batch, width))
    beta_view = (
        beta_updates.view(batch, width, num_householder, num_heads)
        if beta_updates.is_contiguous()
        else beta_updates.reshape(batch, width, num_householder, num_heads)
    )
    cake_gated_delta_product_mtp(
        # The kernel takes [windows, tokens, (updates,) heads, dim] views.
        q_view,
        k_view,
        v_view,
        ssm_state,
        read_slots,
        a_log,
        decay_view,
        dt_bias,
        beta_view,""",
        marker="q_view = q.unflatten(0, (batch, width))",
        desc="gdp: zero-copy view/unflatten into cake_gated_delta_product_mtp",
    )

    apply_hunk(
        gdp_py,
        old="""        # Fused MTP verify glue: off by default.
        self.verify_glue = os.environ.get(
            "VLLM_MISTRAL_GDN_VERIFY_GLUE", "0"
        ).lower() in ("1", "true")""",
        new="""        # Wave B4 zero-copy GDP decode/verify (FLAN_ML5_GDP_ZERO_COPY=1):
        # enables verify_glue (eliminates 31/32 scatter_gathers + k/v/beta copies)
        # and fuses gate copy into gdn_decode_prep (eliminates post-Cake gate copy).
        self.gdp_zero_copy = os.environ.get("FLAN_ML5_GDP_ZERO_COPY", "1") == "1"
        _verify_glue_env = os.environ.get("VLLM_MISTRAL_GDN_VERIFY_GLUE")
        if _verify_glue_env is not None:
            self.verify_glue = _verify_glue_env.lower() in ("1", "true")
        else:
            self.verify_glue = self.gdp_zero_copy
        self.fuse_gate_copy = (
            self.gdp_zero_copy
            and os.environ.get("FLAN_ML5_GDP_FUSE_GATE_COPY", "1") == "1"
        )""",
        marker="FLAN_ML5_GDP_ZERO_COPY",
        desc="gdp: enable verify_glue and fused gate copy under FLAN_ML5_GDP_ZERO_COPY",
    )

    apply_hunk(
        gdp_py,
        old="""    def _forward_fused_decodes(
        self,
        metadata: GDNAttentionMetadata,
        mixed_qkv: torch.Tensor,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
    ) -> None:""",
        new="""    def _forward_fused_decodes(
        self,
        metadata: GDNAttentionMetadata,
        mixed_qkv: torch.Tensor,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
        gate: torch.Tensor | None = None,
        gate_out: torch.Tensor | None = None,
    ) -> None:""",
        marker="def _forward_fused_decodes(\n        self,\n        metadata: GDNAttentionMetadata,\n        mixed_qkv: torch.Tensor,\n        hidden_states: torch.Tensor,\n        output: torch.Tensor,\n        gate: torch.Tensor | None = None,",
        desc="gdp: pass optional gate/gate_out into _forward_fused_decodes",
    )

    apply_hunk(
        gdp_py,
        old="""        decay, beta_logits = gdn_decode_prep(
            mixed_qkv,
            conv_state,
            conv_weight,
            conv_slots,
            hidden_states,
            weight,
            self.local_v_heads,
            self.num_householder,
            NULL_BLOCK_ID,
            query_start_loc=conv_qsl,
            num_accepted_tokens=num_accepted,
            kv_out=kv_out,
        )""",
        new="""        gate_copy = None
        if gate is not None and gate_out is not None and gate_out.numel() > 0:
            gate_copy = (gate[:num_tokens], gate_out[:num_tokens])
        decay, beta_logits = gdn_decode_prep(
            mixed_qkv,
            conv_state,
            conv_weight,
            conv_slots,
            hidden_states,
            weight,
            self.local_v_heads,
            self.num_householder,
            NULL_BLOCK_ID,
            query_start_loc=conv_qsl,
            num_accepted_tokens=num_accepted,
            kv_out=kv_out,
            gate_copy=gate_copy,
        )""",
        marker="gate_copy = (gate[:num_tokens], gate_out[:num_tokens])",
        desc="gdp: fuse contiguous gate copy into gdn_decode_prep in _forward_fused_decodes",
    )

    apply_hunk(
        gdp_py,
        old="""    def _forward_core(
        self,
        mixed_qkv: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        \"\"\"Write the delta-rule output of the batch's tokens to `output` and
        zero any unwritten CUDA-graph padding rows.\"\"\"
        if get_forward_context().attn_metadata is None:
            self._warm_up_ll_bf16_decay_beta()
            self._warm_up_prefill(mixed_qkv, decay, beta)
            output.zero_()
            return
        metadata = self._metadata()
        if metadata is None:
            output.zero_()
            return

        num_tokens = metadata.num_actual_tokens
        mixed_qkv = mixed_qkv[:num_tokens]
        core_output = output[:num_tokens].unflatten(
            -1, (self.local_v_heads, self.head_v_dim)
        )
        num_written = (
            metadata.num_prefill_tokens
            + metadata.num_decode_tokens
            + metadata.num_spec_decode_tokens
        )
        if self._use_fused_decode_prep(metadata):
            self._forward_fused_decodes(metadata, mixed_qkv, hidden_states, core_output)
        else:
            decay, beta = decay[:num_tokens], beta[:num_tokens]""",
        new="""    def _forward_core(
        self,
        mixed_qkv: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
        gate: torch.Tensor | None = None,
        gate_out: torch.Tensor | None = None,
    ) -> None:
        \"\"\"Write the delta-rule output of the batch's tokens to `output` and
        zero any unwritten CUDA-graph padding rows.\"\"\"
        has_gate_out = (
            gate is not None and gate_out is not None and gate_out.numel() > 0
        )
        if get_forward_context().attn_metadata is None:
            self._warm_up_ll_bf16_decay_beta()
            self._warm_up_prefill(mixed_qkv, decay, beta)
            output.zero_()
            if has_gate_out:
                assert gate_out is not None and gate is not None
                gate_out.copy_(gate)
            return
        metadata = self._metadata()
        if metadata is None:
            output.zero_()
            if has_gate_out:
                assert gate_out is not None and gate is not None
                gate_out.copy_(gate)
            return

        num_tokens = metadata.num_actual_tokens
        mixed_qkv = mixed_qkv[:num_tokens]
        core_output = output[:num_tokens].unflatten(
            -1, (self.local_v_heads, self.head_v_dim)
        )
        num_written = (
            metadata.num_prefill_tokens
            + metadata.num_decode_tokens
            + metadata.num_spec_decode_tokens
        )
        if self._use_fused_decode_prep(metadata):
            self._forward_fused_decodes(
                metadata,
                mixed_qkv,
                hidden_states,
                core_output,
                gate=gate if has_gate_out else None,
                gate_out=gate_out if has_gate_out else None,
            )
            if has_gate_out and num_written < output.shape[0]:
                assert gate_out is not None
                gate_out[num_written:].zero_()
        else:
            if has_gate_out:
                assert gate_out is not None and gate is not None
                gate_out.copy_(gate)
            decay, beta = decay[:num_tokens], beta[:num_tokens]""",
        marker="has_gate_out = (",
        desc="gdp: propagate gate/gate_out through _forward_core with safe fallback",
    )

    apply_hunk(
        gdp_py,
        old="""        q, k, v = self._split_qkv(mixed_qkv)
        if kv_out is not None:
            k, v = kv_out[0].transpose(1, 2), kv_out[1].transpose(1, 2)
        ssm_state = self.kv_cache[1]
        if (
            state_indices.shape[1] in self.cake_windows
            and mixed_qkv.shape[0] == state_indices.numel()
        ):
            gated_delta_net_decode_fp32_state(
                q,
                k,
                v,
                decay,
                beta_logits,
                self.A_log,
                self.dt_bias,
                self.decay_lower_bound,
                ssm_state,
                state_indices,
                num_accepted_tokens,
                output,
                window_slots,
            )
            return""",
        new="""        q, k, v = self._split_qkv(mixed_qkv)
        ssm_state = self.kv_cache[1]
        if (
            state_indices.shape[1] in self.cake_windows
            and mixed_qkv.shape[0] == state_indices.numel()
        ):
            k_in = kv_out[0] if kv_out is not None else k
            v_in = kv_out[1] if kv_out is not None else v
            gated_delta_net_decode_fp32_state(
                q,
                k_in,
                v_in,
                decay,
                beta_logits,
                self.A_log,
                self.dt_bias,
                self.decay_lower_bound,
                ssm_state,
                state_indices,
                num_accepted_tokens,
                output,
                window_slots,
                kv_update_major=kv_out is not None,
            )
            return
        if kv_out is not None:
            k, v = kv_out[0].transpose(1, 2), kv_out[1].transpose(1, 2)""",
        marker="kv_update_major=kv_out is not None,",
        desc="gdp: avoid double transpose on kv_out before cake_gated_delta_product_mtp",
    )

    apply_hunk(
        gdp_py,
        old="""        output = hidden_states.new_empty(
            hidden_states.shape[0], self.output_dim // self.tp_size
        )
        torch.ops.vllm.mistral_large5_gdp_attention(
            mixed_qkv,
            decay,
            beta,
            hidden_states,
            output,
            layer_name=layer_name,
        )
        # In the compiled graph: the norm's custom op still picks its launch
        # configuration from the batch size at run time.
        output, _ = call_row_parallel(self.o_proj, self.o_norm(output, gate))
        return output""",
        new="""        output = hidden_states.new_empty(
            hidden_states.shape[0], self.output_dim // self.tp_size
        )
        if self.fuse_gate_copy:
            gate_out = hidden_states.new_empty(
                hidden_states.shape[0], self.output_dim // self.tp_size
            )
        else:
            gate_out = hidden_states.new_empty(0)
        torch.ops.vllm.mistral_large5_gdp_attention(
            mixed_qkv,
            decay,
            beta,
            hidden_states,
            gate,
            output,
            gate_out,
            layer_name=layer_name,
        )
        # In the compiled graph: the norm's custom op still picks its launch
        # configuration from the batch size at run time.
        norm_gate = gate_out if self.fuse_gate_copy else gate
        output, _ = call_row_parallel(self.o_proj, self.o_norm(output, norm_gate))
        return output""",
        marker="norm_gate = gate_out if self.fuse_gate_copy else gate",
        desc="gdp: wire contiguous gate_out from mistral_large5_gdp_attention into o_norm",
    )

    apply_hunk(
        gdp_py,
        old="""@eager_break_during_capture
def mistral_large5_gdp_attention(
    mixed_qkv: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    \"\"\"Run a Gated DeltaNet layer's convolution and delta rule outside the
    compiled graph: they read the batch's attention metadata.\"\"\"
    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    layer._forward_core(mixed_qkv, decay, beta, hidden_states, output)


direct_register_custom_op(
    op_name="mistral_large5_gdp_attention",
    op_func=mistral_large5_gdp_attention,
    mutates_args=["output"],
)""",
        new="""@eager_break_during_capture
def mistral_large5_gdp_attention(
    mixed_qkv: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    output: torch.Tensor,
    gate_out: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    \"\"\"Run a Gated DeltaNet layer's convolution and delta rule outside the
    compiled graph: they read the batch's attention metadata.\"\"\"
    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    layer._forward_core(
        mixed_qkv, decay, beta, hidden_states, output, gate=gate, gate_out=gate_out
    )


direct_register_custom_op(
    op_name="mistral_large5_gdp_attention",
    op_func=mistral_large5_gdp_attention,
    mutates_args=["output", "gate_out"],
)""",
        marker='mutates_args=["output", "gate_out"],',
        desc="gdp: extend mistral_large5_gdp_attention custom op with gate and mutated gate_out",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vllm-root",
        type=Path,
        default=Path(sysconfig.get_paths()["purelib"]) / "vllm",
        help="Path to installed vllm package root",
    )
    args = parser.parse_args()
    patch_all(args.vllm_root)


if __name__ == "__main__":
    main()
