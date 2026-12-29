#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Wave B14 Track 4B (`r20-waveb14`): 100% (72/72) Fused MXFP8 Epilogue Peer-Store Coverage
on top of nemochonk-vllm:r19-waveb13.

Idempotent, Level-2 sleep/wake safe, CUDA-graph safe, Dynamo (`@support_torch_compile`)
safe, strict fail-closed, env-gated patch script for Mistral 5 NemoChonk-Nano-95B-A7B
on flan (2x RTX 5090, SM120, TP=2):

1. Target 1 — `models/mistral/mistral_large5/nvidia/flan_ml5_1m.py` (4 hunks):
   - Add `use_mxfp8_shared_w2_peer_store()` (`FLAN_ML5_MXFP8_SHARED_W2_PEER_STORE=1`),
     `mxfp8_shared_w2_peer_store_min_m()` (`FLAN_ML5_MXFP8_SHARED_W2_PEER_MIN_M`,
     default `"24"`, falling back to `mxfp8_epilogue_peer_store_min_m()`), and
     `use_mxfp8_attn_only_peer_store()` (`FLAN_ML5_MXFP8_ATTN_ONLY_PEER_STORE=1`).
   - Extend `flan_pcie_tp2_get_epilogue_peer_store_handles(..., slot: int = 0)` with
     independent Aux Slot 1 (`+slot_bytes/2`, requires `slot_bytes >= 2 MiB`,
     `need_packs <= aux_cap_packs`, fail-closed `None` on legacy binary).
   - Extend `flan_pcie_tp2_all_reduce_wide_write_read_rms_norm(..., pre_staged_slot: int = 0)`
     to validate and forward `pre_staged_slot` when `pre_staged_peer=True` with strict
     fail-closed `RuntimeError`.

2. Target 2 — `models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py` (9 hunks):
   - Import `use_mxfp8_attn_only_peer_store`.
   - Extend `_fused_allreduce_wide_write_read_rms_norm` and `_can_arm_wide_peer_store`
     with `pre_staged_slot: int = 0` / `slot: int = 0`.
   - Extract `_run_fused_allreduce_wide_moe_overlap(..., pre_staged_peer=False, pre_staged_slot=0)`
     so `torch.ops.vllm.mistral_large5_fused_ar_wide_moe_overlap` keeps its exact
     existing schema while `_mistral_large5_block_tail_pp` Case B stages all 28 MoE
     `shared_experts.w2 -> wide_norm` calls onto Aux Slot 1 (overlapped behind
     Slot 0 `ar_f32_to_bf16_rmsnorm` + `routed_expert_up_proj`).
   - Register Dynamo-safe `torch.ops.vllm.mistral_large5_attn_only_tail` (with
     exact `_fake` impl) covering all 8 attention-only (`self.mlp is None`) GDN
     `o_proj -> wide_norm` calls on Slot 0.

3. Target 3 — `models/mistral/mistral_large5/nvidia/model.py` (2 hunks):
   - Register `f"{prefix}.attn_only_tail"` in `compilation_config.static_forward_context`
     for attention-only layers (`self.fuse_wide_ar and self.mlp is None`).
   - Dispatch attention-only layers through `torch.ops.vllm.mistral_large5_attn_only_tail`
     using `forward_pre_oproj` (mirroring `_pp_layer_name`, 100% Dynamo-safe).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import py_compile
import sysconfig

EXPECTED_TARGET_COUNT = 3
EXPECTED_HUNK_COUNT = 15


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
            cnt = text.count(candidate)
            if cnt != 1:
                raise RuntimeError(
                    f"Multiple matches ({cnt}) for {desc} in {path}"
                )
            matched_old = candidate
            break
    if matched_old is None:
        raise RuntimeError(f"Target not found for {desc} in {path}")
    path.write_text(text.replace(matched_old, new, 1))
    print(f"[OK]   {desc} ({path.name})")
    return True


def _resolve_vllm_file(vllm_root: Path, *candidates: str) -> Path:
    for rel in candidates:
        p = vllm_root / rel
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"None of {candidates} found under {vllm_root}"
    )


def patch_all(vllm_root: Path) -> list[Path]:
    touched: list[Path] = []

    # =========================================================================
    # Target 1: models/mistral/mistral_large5/nvidia/flan_ml5_1m.py (4 hunks)
    # =========================================================================
    flan_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/flan_ml5_1m.py"
    )
    touched.append(flan_py)

    # H1: Wave B14 Track 4B env gates for shared_experts.w2 (Slot 1) and attn-only (Slot 0)
    apply_hunk(
        flan_py,
        old="""def mxfp8_epilogue_peer_store_min_m() -> int:
    return max(
        1,
        int(os.environ.get("FLAN_ML5_MXFP8_EPILOGUE_PEER_MIN_M", "24") or "24"),
    )""",
        new="""def mxfp8_epilogue_peer_store_min_m() -> int:
    return max(
        1,
        int(os.environ.get("FLAN_ML5_MXFP8_EPILOGUE_PEER_MIN_M", "24") or "24"),
    )


def use_mxfp8_shared_w2_peer_store() -> bool:
    \"\"\"Return True when Wave B14 Track 4B MoE shared_experts.w2 Aux Slot 1
    epilogue peer store is enabled.\"\"\"
    if not use_mxfp8_epilogue_peer_store():
        return False
    return os.environ.get("FLAN_ML5_MXFP8_SHARED_W2_PEER_STORE", "1") == "1"


def mxfp8_shared_w2_peer_store_min_m() -> int:
    raw = os.environ.get("FLAN_ML5_MXFP8_SHARED_W2_PEER_MIN_M")
    if raw is not None and raw.strip():
        return max(1, int(raw))
    return mxfp8_epilogue_peer_store_min_m()


def use_mxfp8_attn_only_peer_store() -> bool:
    \"\"\"Return True when Wave B14 Track 4B attention-only layer o_proj
    epilogue peer store is enabled.\"\"\"
    if not use_mxfp8_epilogue_peer_store():
        return False
    return os.environ.get("FLAN_ML5_MXFP8_ATTN_ONLY_PEER_STORE", "1") == "1\"""",
        marker="def use_mxfp8_shared_w2_peer_store() -> bool:",
        desc="flan_ml5_1m: add Wave B14 Track 4B shared_w2 and attn_only peer-store env gates",
    )

    # H2: Extend flan_pcie_tp2_get_epilogue_peer_store_handles with slot: int = 0
    apply_hunk(
        flan_py,
        old="""def flan_pcie_tp2_get_epilogue_peer_store_handles(
    device: torch.device,
    num_tokens: int,
    hidden_size: int,
) -> tuple[int, int, int, int, int, int] | None:
    \"\"\"Return immutable 6-tuple of raw device pointers for Wave B13 Track 4
    fused MXFP8 epilogue direct peer store, or `None` if ineligible.\"\"\"
    if not use_mxfp8_epilogue_peer_store():
        return None
    m_i, h_i = int(num_tokens), int(hidden_size)
    if m_i < mxfp8_epilogue_peer_store_min_m() or m_i > 64:
        return None
    if (h_i % 256) != 0 or not (256 <= h_i <= 4096):
        return None
    if _pcie_is_batch_invariant():
        return None
    if not _pcie_check_tp2_dcp1_if_initialized():
        return None
    if _PENDING_SMQA_AG:
        return None
    if not _PCIE_BULK_STATE["ready"] and not _pcie_try_lazy_init_workspace():
        return None
    ws = _PCIE_BULK_STATE["ws"]
    if (
        not _PCIE_BULK_STATE["ready"]
        or ws is None
        or not ws.is_connected
        or getattr(ws, "is_poisoned", False)
        or (hasattr(ws, "has_pending_async") and ws.has_pending_async())
        or not hasattr(ws, "get_epilogue_peer_store_handles")
        or not hasattr(ws, "all_reduce_wide_write_read_rms_norm")
    ):
        return None
    if int(_PCIE_BULK_STATE["device_idx"]) >= 0:
        dev_idx = (
            int(device.index)
            if device.index is not None
            else int(torch.cuda.current_device())
        )
        if dev_idx != int(_PCIE_BULK_STATE["device_idx"]):
            return None
    slot_bytes = int(
        getattr(ws, "slot_bytes", _PCIE_BULK_STATE.get("slot_bytes", 0)) or 0
    )
    if slot_bytes <= 0 or slot_bytes < m_i * h_i * 2:
        return None
    try:
        tc_ext = _get_mxfp8_smallm_ext()
    except Exception:
        return None
    if tc_ext is None or not hasattr(tc_ext, "mxfp8_w8a16_tc_peer_store_sm120"):
        return None
    handles = ws.get_epilogue_peer_store_handles()
    if not isinstance(handles, tuple) or len(handles) != 6:
        return None
    need_packs = m_i * (h_i // 8)
    if int(handles[1]) < need_packs:
        return None
    return handles""",
        new="""def flan_pcie_tp2_get_epilogue_peer_store_handles(
    device: torch.device,
    num_tokens: int,
    hidden_size: int,
    slot: int = 0,
) -> tuple[int, int, int, int, int, int] | None:
    \"\"\"Return immutable 6-tuple of raw device pointers for Wave B13/B14 Track 4
    fused MXFP8 epilogue direct peer store, or `None` if ineligible.\"\"\"
    slot_i = int(slot)
    if slot_i not in (0, 1):
        return None
    if slot_i == 1:
        if not use_mxfp8_shared_w2_peer_store():
            return None
        min_m = mxfp8_shared_w2_peer_store_min_m()
    else:
        if not use_mxfp8_epilogue_peer_store():
            return None
        min_m = mxfp8_epilogue_peer_store_min_m()
    m_i, h_i = int(num_tokens), int(hidden_size)
    if m_i < min_m or m_i > 64:
        return None
    if (h_i % 256) != 0 or not (256 <= h_i <= 4096):
        return None
    if _pcie_is_batch_invariant():
        return None
    if not _pcie_check_tp2_dcp1_if_initialized():
        return None
    if _PENDING_SMQA_AG:
        return None
    if not _PCIE_BULK_STATE["ready"] and not _pcie_try_lazy_init_workspace():
        return None
    ws = _PCIE_BULK_STATE["ws"]
    if (
        not _PCIE_BULK_STATE["ready"]
        or ws is None
        or not ws.is_connected
        or getattr(ws, "is_poisoned", False)
        or (hasattr(ws, "has_pending_async") and ws.has_pending_async())
        or not hasattr(ws, "get_epilogue_peer_store_handles")
        or not hasattr(ws, "all_reduce_wide_write_read_rms_norm")
    ):
        return None
    if int(_PCIE_BULK_STATE["device_idx"]) >= 0:
        dev_idx = (
            int(device.index)
            if device.index is not None
            else int(torch.cuda.current_device())
        )
        if dev_idx != int(_PCIE_BULK_STATE["device_idx"]):
            return None
    slot_bytes = int(
        getattr(ws, "slot_bytes", _PCIE_BULK_STATE.get("slot_bytes", 0)) or 0
    )
    if slot_i == 1:
        if slot_bytes < 2 * 1024 * 1024 or (slot_bytes // 2) < m_i * h_i * 2:
            return None
    else:
        if slot_bytes <= 0 or slot_bytes < m_i * h_i * 2:
            return None
    try:
        tc_ext = _get_mxfp8_smallm_ext()
    except Exception:
        return None
    if tc_ext is None or not hasattr(tc_ext, "mxfp8_w8a16_tc_peer_store_sm120"):
        return None
    if slot_i == 1:
        try:
            handles = ws.get_epilogue_peer_store_handles(1)
        except TypeError:
            return None
    else:
        handles = ws.get_epilogue_peer_store_handles()
    if not isinstance(handles, tuple) or len(handles) != 6:
        return None
    need_packs = m_i * (h_i // 8)
    if slot_i == 1:
        aux_cap_packs = int(handles[1]) - (int(handles[1]) // 2)
        if aux_cap_packs < need_packs:
            return None
    else:
        if int(handles[1]) < need_packs:
            return None
    return handles""",
        marker="    slot: int = 0,\n) -> tuple[int, int, int, int, int, int] | None:",
        desc="flan_ml5_1m: add Aux Slot 1 support to flan_pcie_tp2_get_epilogue_peer_store_handles",
    )

    # H3: Forward pre_staged_slot in flan_pcie_tp2_all_reduce_wide_write_read_rms_norm
    apply_hunk(
        flan_py,
        old="""    out2: torch.Tensor | None,
    q2: torch.Tensor | None,
    scales2: torch.Tensor | None,
    pre_staged_peer: bool = False,
) -> bool:
    \"\"\"Invoke SM120 TP=2 PCIe-IPC `ws.all_reduce_wide_write_read_rms_norm(...)`.

    Handles both `M <= 64` (1-shot CUDA-graphed IPC, optionally with Wave B13
    Track 4 `pre_staged_peer=True`) and `M > 64` (CE-DMA BF12 fused
    unpack+wide_norm prefill) with rank-invariant alignment normalization.
    Fail-closed invariant: if `pre_staged_peer=True` and ANY guard fails before
    calling `ws.all_reduce_wide_write_read_rms_norm`, raises `RuntimeError`
    rather than leaving an unconsumed bumped peer epoch.
    \"\"\"
    def _fail() -> bool:
        if pre_staged_peer:
            raise RuntimeError(
                "pre_staged_peer=True could not be consumed by PcieTp2Workspace"
            )
        return False""",
        new="""    out2: torch.Tensor | None,
    q2: torch.Tensor | None,
    scales2: torch.Tensor | None,
    pre_staged_peer: bool = False,
    pre_staged_slot: int = 0,
) -> bool:
    \"\"\"Invoke SM120 TP=2 PCIe-IPC `ws.all_reduce_wide_write_read_rms_norm(...)`.

    Handles both `M <= 64` (1-shot CUDA-graphed IPC, optionally with Wave B13/B14
    Track 4 `pre_staged_peer=True` on Slot 0 or Aux Slot 1) and `M > 64`
    (CE-DMA BF12 fused unpack+wide_norm prefill) with rank-invariant alignment
    normalization. Fail-closed invariant: if `pre_staged_peer=True` and ANY guard
    fails before calling `ws.all_reduce_wide_write_read_rms_norm`, raises
    `RuntimeError` rather than leaving an unconsumed bumped peer epoch.
    \"\"\"
    slot_i = int(pre_staged_slot)

    def _fail() -> bool:
        if pre_staged_peer:
            raise RuntimeError(
                f"pre_staged_peer=True (slot={slot_i}) could not be consumed by PcieTp2Workspace"
            )
        return False

    if slot_i not in (0, 1):
        return _fail()""",
        marker="    pre_staged_peer: bool = False,\n    pre_staged_slot: int = 0,\n) -> bool:",
        desc="flan_ml5_1m: add pre_staged_slot parameter to flan_pcie_tp2_all_reduce_wide_write_read_rms_norm",
    )

    # H4: Forward pre_staged_slot into ws.all_reduce_wide_write_read_rms_norm
    apply_hunk(
        flan_py,
        old="""    enable_pdl = os.environ.get("FLAN_ML5_PCIE_BULK_PDL", "1") == "1"
    ws.all_reduce_wide_write_read_rms_norm(
        _align16_in(streams),
        _align16_in(update),
        _align16_in(extra_update) if extra_update is not None else None,
        write_logit if write_logit.is_contiguous() else write_logit.contiguous(),
        retention_logit if retention_logit.is_contiguous() else retention_logit.contiguous(),
        float(max_forget),
        read_logit1 if read_logit1.is_contiguous() else read_logit1.contiguous(),
        _align16_in(weight1),
        float(eps1),
        bool(store_normed1),
        bool(quantize1),
        (read_logit2 if read_logit2.is_contiguous() else read_logit2.contiguous())
        if read2
        else None,
        _align16_in(weight2) if read2 else None,
        float(eps2),
        eff_store2,
        eff_quant2,
        ns_buf,
        out1_buf,
        q1_buf,
        sc1_buf,
        out2_buf,
        q2_buf,
        sc2_buf,
        enable_pdl=enable_pdl,
        pre_staged_peer=bool(pre_staged_peer),
    )""",
        new="""    enable_pdl = os.environ.get("FLAN_ML5_PCIE_BULK_PDL", "1") == "1"
    call_args = (
        _align16_in(streams),
        _align16_in(update),
        _align16_in(extra_update) if extra_update is not None else None,
        write_logit if write_logit.is_contiguous() else write_logit.contiguous(),
        retention_logit if retention_logit.is_contiguous() else retention_logit.contiguous(),
        float(max_forget),
        read_logit1 if read_logit1.is_contiguous() else read_logit1.contiguous(),
        _align16_in(weight1),
        float(eps1),
        bool(store_normed1),
        bool(quantize1),
        (read_logit2 if read_logit2.is_contiguous() else read_logit2.contiguous())
        if read2
        else None,
        _align16_in(weight2) if read2 else None,
        float(eps2),
        eff_store2,
        eff_quant2,
        ns_buf,
        out1_buf,
        q1_buf,
        sc1_buf,
        out2_buf,
        q2_buf,
        sc2_buf,
    )
    if pre_staged_peer:
        try:
            ws.all_reduce_wide_write_read_rms_norm(
                *call_args,
                enable_pdl=enable_pdl,
                pre_staged_peer=True,
                pre_staged_slot=slot_i,
            )
        except TypeError as exc:
            if slot_i != 0:
                raise RuntimeError(
                    "pre_staged_peer=True (slot=1) requires PcieTp2Workspace "
                    "with pre_staged_slot support"
                ) from exc
            ws.all_reduce_wide_write_read_rms_norm(
                *call_args,
                enable_pdl=enable_pdl,
                pre_staged_peer=True,
            )
    else:
        ws.all_reduce_wide_write_read_rms_norm(
            *call_args,
            enable_pdl=enable_pdl,
            pre_staged_peer=False,
        )""",
        marker="pre_staged_slot=slot_i,",
        desc="flan_ml5_1m: forward pre_staged_slot to ws.all_reduce_wide_write_read_rms_norm",
    )

    # =========================================================================
    # Target 2: models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py (9 hunks)
    # =========================================================================
    ar_wide_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py"
    )
    touched.append(ar_wide_py)

    # H5: Import use_mxfp8_attn_only_peer_store from flan_ml5_1m
    apply_hunk(
        ar_wide_py,
        old="""from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
    _PCIE_BULK_STATE,
    flan_mxfp8_epilogue_peer_store_scope,
    flan_pcie_tp2_all_reduce_wide_dma_finish,
    flan_pcie_tp2_all_reduce_wide_dma_submit,
    flan_pcie_tp2_all_reduce_wide_write_read_rms_norm,
    flan_pcie_tp2_can_pingpong_split,
    flan_pcie_tp2_get_epilogue_peer_store_handles,
    use_pcie_async_prefill_dma,
    use_pcie_fused_ar_wide_residual,
    use_pcie_prefill_pingpong,
    warmup_pcie_fused_ar_wide_residual,
)""",
        new="""from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
    _PCIE_BULK_STATE,
    flan_mxfp8_epilogue_peer_store_scope,
    flan_pcie_tp2_all_reduce_wide_dma_finish,
    flan_pcie_tp2_all_reduce_wide_dma_submit,
    flan_pcie_tp2_all_reduce_wide_write_read_rms_norm,
    flan_pcie_tp2_can_pingpong_split,
    flan_pcie_tp2_get_epilogue_peer_store_handles,
    use_mxfp8_attn_only_peer_store,
    use_pcie_async_prefill_dma,
    use_pcie_fused_ar_wide_residual,
    use_pcie_prefill_pingpong,
    warmup_pcie_fused_ar_wide_residual,
)""",
        marker="use_mxfp8_attn_only_peer_store,",
        desc="all_reduce_wide_residual: import use_mxfp8_attn_only_peer_store",
    )

    # H6: Add pre_staged_slot: int = 0 to _fused_allreduce_wide_write_read_rms_norm
    apply_hunk(
        ar_wide_py,
        old="""    store_normed2: bool,
    quantize2: bool,
    pre_staged_peer: bool = False,
) -> _Outputs:""",
        new="""    store_normed2: bool,
    quantize2: bool,
    pre_staged_peer: bool = False,
    pre_staged_slot: int = 0,
) -> _Outputs:""",
        marker="    pre_staged_peer: bool = False,\n    pre_staged_slot: int = 0,\n) -> _Outputs:",
        desc="all_reduce_wide_residual: add pre_staged_slot to _fused_allreduce_wide_write_read_rms_norm",
    )

    # H7: Forward pre_staged_slot in _fused_allreduce_wide_write_read_rms_norm
    apply_hunk(
        ar_wide_py,
        old="""            q2=q2 if (read2 and quantize2) else None,
            scales2=scales2 if (read2 and quantize2) else None,
            pre_staged_peer=pre_staged_peer,
        ):
            return outputs

    if pre_staged_peer:
        raise RuntimeError(
            "pre_staged_peer=True could not be consumed by PcieTp2Workspace"
        )""",
        new="""            q2=q2 if (read2 and quantize2) else None,
            scales2=scales2 if (read2 and quantize2) else None,
            pre_staged_peer=pre_staged_peer,
            pre_staged_slot=pre_staged_slot,
        ):
            return outputs

    if pre_staged_peer:
        raise RuntimeError(
            f"pre_staged_peer=True (slot={pre_staged_slot}) could not be consumed "
            "by PcieTp2Workspace"
        )""",
        marker="pre_staged_slot=pre_staged_slot,\n        ):\n            return outputs",
        desc="all_reduce_wide_residual: forward pre_staged_slot to flan_pcie_tp2_all_reduce_wide_write_read_rms_norm",
    )

    # H8: Extract _run_fused_allreduce_wide_moe_overlap keeping custom-op schema untouched
    apply_hunk(
        ar_wide_py,
        old="""def _fused_allreduce_wide_moe_overlap(
    streams: torch.Tensor,
    shared_output: torch.Tensor,
    token: torch.Tensor,
    overlap_shortcut: torch.Tensor,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    layer_name: LayerNameType,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    store_normed: bool,
    quantize: bool,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
    store_normed2: bool,
    quantize2: bool,
) -> _Outputs:
    \"\"\"Dynamo-safe Wave B11 Pair A finish + Pair B overlapped wide-residual op.

    During eager prefill (`M > 64`) when Pair A was submitted before
    `shared_experts`:
      1. Finishes Pair A (`all_reduce_bf16_dma_finish`) -> `routed_reduced`.
      2. Validates ALL Pair B preconditions via `_can_use_pcie_async_wide_dma`.
      3. Submits Pair B (`all_reduce_wide_dma_submit(shared_output)`).
      4. Runs `overlap.epilogue(routed_reduced, True)` (zero collectives!)
         concurrently while `shared_output` flies over PCIe CE-DMA.
      5. Finishes Pair B (`all_reduce_wide_dma_finish`) fusing `routed_output`
         as `extra_update` into wide-residual write + read + RMSNorm (+ MXFP8).

    During decode CUDA-graph capture/replay (`M <= 64`) or when Pair A was not
    submitted, runs the exact synchronous join + epilogue + fused AR+wide path.
    \"\"\"
    del token, overlap_shortcut, quant_data, quant_scale
    from vllm.models.mistral.mistral_large5.nvidia.routed_moe_overlap import (
        _get_overlap,
    )

    overlap = _get_overlap(layer_name)
    async_routed = overlap.take_async_routed_ar()
    if async_routed is not None:
        handle_a, raw_pending = async_routed""",
        new="""def _run_fused_allreduce_wide_moe_overlap(
    streams: torch.Tensor,
    shared_output: torch.Tensor,
    token: torch.Tensor,
    overlap_shortcut: torch.Tensor,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    layer_name: LayerNameType,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    store_normed: bool,
    quantize: bool,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
    store_normed2: bool,
    quantize2: bool,
    *,
    pre_staged_peer: bool = False,
    pre_staged_slot: int = 0,
) -> _Outputs:
    \"\"\"Internal implementation for MoE overlap join + epilogue + fused AR+wide.

    When `pre_staged_peer=True` (`pre_staged_slot=1`), `shared_output` was
    already pushed directly to peer Aux Slot 1 by `shared_experts.w2`'s MXFP8
    epilogue, while `overlap.epilogue(...)` runs `ws.ar_f32_to_bf16_rmsnorm`
    strictly on Slot 0 + `routed_expert_up_proj`, hiding 100% of PCIe wire
    latency before consuming Aux Slot 1 in `wide_norm`.
    \"\"\"
    del token, overlap_shortcut, quant_data, quant_scale
    from vllm.models.mistral.mistral_large5.nvidia.routed_moe_overlap import (
        _get_overlap,
    )

    overlap = _get_overlap(layer_name)
    async_routed = overlap.take_async_routed_ar()
    if async_routed is not None:
        if pre_staged_peer:
            raise RuntimeError(
                "pre_staged_peer=True cannot be combined with Pair A async_routed AR"
            )
        handle_a, raw_pending = async_routed""",
        marker="def _run_fused_allreduce_wide_moe_overlap(",
        desc="all_reduce_wide_residual: introduce _run_fused_allreduce_wide_moe_overlap with Aux Slot 1 fail-closed guard",
    )

    # H9: Forward pre_staged_peer/pre_staged_slot at end of _run_fused_allreduce_wide_moe_overlap
    #     and keep _fused_allreduce_wide_moe_overlap custom-op wrapper schema unchanged
    apply_hunk(
        ar_wide_py,
        old="""    if overlap.pending_final:
        routed_output = overlap.join()
    else:
        routed_raw = overlap.join()
        routed_output = overlap.epilogue(routed_raw, False)
    return _fused_allreduce_wide_write_read_rms_norm(
        streams,
        shared_output,
        routed_output,
        write_logit,
        retention_logit,
        max_forget,
        read_logit,
        weight,
        eps,
        store_normed,
        quantize,
        read_logit2,
        weight2,
        eps2,
        store_normed2,
        quantize2,
    )""",
        new="""    if overlap.pending_final:
        routed_output = overlap.join()
    else:
        routed_raw = overlap.join()
        routed_output = overlap.epilogue(routed_raw, False)
    if pre_staged_peer:
        if routed_output.dtype != torch.bfloat16:
            routed_output = routed_output.to(torch.bfloat16)
        if not routed_output.is_contiguous():
            routed_output = routed_output.contiguous()
    return _fused_allreduce_wide_write_read_rms_norm(
        streams,
        shared_output,
        routed_output,
        write_logit,
        retention_logit,
        max_forget,
        read_logit,
        weight,
        eps,
        store_normed,
        quantize,
        read_logit2,
        weight2,
        eps2,
        store_normed2,
        quantize2,
        pre_staged_peer=pre_staged_peer,
        pre_staged_slot=pre_staged_slot,
    )


def _fused_allreduce_wide_moe_overlap(
    streams: torch.Tensor,
    shared_output: torch.Tensor,
    token: torch.Tensor,
    overlap_shortcut: torch.Tensor,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    layer_name: LayerNameType,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    store_normed: bool,
    quantize: bool,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
    store_normed2: bool,
    quantize2: bool,
) -> _Outputs:
    \"\"\"Dynamo-safe Wave B11 Pair A finish + Pair B overlapped wide-residual op.\"\"\"
    return _run_fused_allreduce_wide_moe_overlap(
        streams,
        shared_output,
        token,
        overlap_shortcut,
        quant_data,
        quant_scale,
        layer_name,
        write_logit,
        retention_logit,
        max_forget,
        read_logit,
        weight,
        eps,
        store_normed,
        quantize,
        read_logit2,
        weight2,
        eps2,
        store_normed2,
        quantize2,
        pre_staged_peer=False,
        pre_staged_slot=0,
    )""",
        marker="        pre_staged_peer=pre_staged_peer,\n        pre_staged_slot=pre_staged_slot,\n    )\n\n\ndef _fused_allreduce_wide_moe_overlap(",
        desc="all_reduce_wide_residual: forward pre_staged_slot from _run_fused_allreduce_wide_moe_overlap and preserve custom-op wrapper",
    )

    # H10: Add slot: int = 0 to _can_arm_wide_peer_store
    apply_hunk(
        ar_wide_py,
        old="""def _can_arm_wide_peer_store(
    *,
    streams: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    read_logit1: torch.Tensor,
    weight1: torch.Tensor,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    quantize1: bool,
    quantize2: bool,
) -> tuple[int, int, int, int, int, int] | None:""",
        new="""def _can_arm_wide_peer_store(
    *,
    streams: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    read_logit1: torch.Tensor,
    weight1: torch.Tensor,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    quantize1: bool,
    quantize2: bool,
    slot: int = 0,
) -> tuple[int, int, int, int, int, int] | None:""",
        marker="    quantize2: bool,\n    slot: int = 0,\n) -> tuple[int, int, int, int, int, int] | None:",
        desc="all_reduce_wide_residual: add slot parameter to _can_arm_wide_peer_store",
    )

    # H11: Forward slot=slot inside _can_arm_wide_peer_store
    apply_hunk(
        ar_wide_py,
        old="""    return flan_pcie_tp2_get_epilogue_peer_store_handles(
        dev, num_tokens, hidden_size
    )""",
        new="""    return flan_pcie_tp2_get_epilogue_peer_store_handles(
        dev, num_tokens, hidden_size, slot=slot
    )""",
        marker="flan_pcie_tp2_get_epilogue_peer_store_handles(\n        dev, num_tokens, hidden_size, slot=slot\n    )",
        desc="all_reduce_wide_residual: forward slot to flan_pcie_tp2_get_epilogue_peer_store_handles",
    )

    # H12: Group B (28 MoE shared_experts.w2 -> Aux Slot 1) in _mistral_large5_block_tail_pp Case B
    apply_hunk(
        ar_wide_py,
        old="""    if isinstance(mlp, MistralLatentMoE):
        if overlap is not None:
            overlap.maybe_submit_async_routed_ar()
            shared_output = mlp.shared_experts(ffn_input)
            assert token is not None and overlap_shortcut is not None
            return _fused_allreduce_wide_moe_overlap(
                mid_streams,
                shared_output,
                token,
                overlap_shortcut,
                quant_data,
                quant_scale,
                _encode_layer_name(overlap.name),
                w_ffn_write,
                w_ffn_ret,
                max_forget,
                next_read_logit1,
                next_w1,
                next_eps1,
                next_store1,
                next_quant1,
                next_read_logit2,
                next_w2,
                next_eps2,
                next_store2,
                next_quant2,
            )""",
        new="""    if isinstance(mlp, MistralLatentMoE):
        if overlap is not None:
            overlap.maybe_submit_async_routed_ar()
            shared_pre_staged = False
            shared_handles = (
                _can_arm_wide_peer_store(
                    streams=mid_streams,
                    write_logit=w_ffn_write,
                    retention_logit=w_ffn_ret,
                    read_logit1=next_read_logit1,
                    weight1=next_w1,
                    read_logit2=next_read_logit2,
                    weight2=next_w2,
                    quantize1=next_quant1,
                    quantize2=next_quant2,
                    slot=1,
                )
                if (
                    getattr(overlap, "_async_routed_ar", None) is None
                    and hasattr(mlp.shared_experts, "w1")
                    and hasattr(mlp.shared_experts, "w2")
                    and hasattr(mlp.shared_experts, "clamp_scale")
                    and not getattr(mlp.shared_experts.w2, "reduce_results", True)
                    and hasattr(torch.ops.vllm, "mistral_large5_clamped_relu2")
                )
                else None
            )
            if shared_handles is not None:
                from vllm.models.mistral.mistral_large5.nvidia.sp_residual import (
                    call_row_parallel,
                )

                x_sh, _ = mlp.shared_experts.w1(ffn_input)
                x_sh = torch.ops.vllm.mistral_large5_clamped_relu2(
                    x_sh, mlp.shared_experts.clamp_scale
                )
                with flan_mxfp8_epilogue_peer_store_scope(
                    shared_handles,
                    int(mid_streams.shape[0]),
                    int(next_w1.shape[0]),
                ) as _sh_written:
                    shared_output, _ = call_row_parallel(
                        mlp.shared_experts.w2, x_sh
                    )
                shared_pre_staged = bool(_sh_written[0])
            else:
                shared_output = mlp.shared_experts(ffn_input)
            assert token is not None and overlap_shortcut is not None
            return _run_fused_allreduce_wide_moe_overlap(
                mid_streams,
                shared_output,
                token,
                overlap_shortcut,
                quant_data,
                quant_scale,
                _encode_layer_name(overlap.name),
                w_ffn_write,
                w_ffn_ret,
                max_forget,
                next_read_logit1,
                next_w1,
                next_eps1,
                next_store1,
                next_quant1,
                next_read_logit2,
                next_w2,
                next_eps2,
                next_store2,
                next_quant2,
                pre_staged_peer=shared_pre_staged,
                pre_staged_slot=1 if shared_pre_staged else 0,
            )""",
        marker="shared_handles = (",
        desc="all_reduce_wide_residual: arm Aux Slot 1 peer store on MoE shared_experts.w2 (Group B)",
    )

    # H13: Group A (8 attention-only layers -> Slot 0) custom op mistral_large5_attn_only_tail
    apply_hunk(
        ar_wide_py,
        old="""direct_register_custom_op(
    op_name="mistral_large5_block_tail_pp",
    op_func=_mistral_large5_block_tail_pp,
    fake_impl=_mistral_large5_block_tail_pp_fake,
)""",
        new="""def _mistral_large5_attn_only_tail_fake(
    attn_out: torch.Tensor,
    norm_gate: torch.Tensor | None,
    streams: torch.Tensor,
    layer_name: LayerNameType,
    w_attn_write: torch.Tensor,
    w_attn_ret: torch.Tensor,
    max_forget: float,
    next_read_logit1: torch.Tensor,
    next_w1: torch.Tensor,
    next_eps1: float,
    next_store1: bool,
    next_quant1: bool,
    next_read_logit2: torch.Tensor | None,
    next_w2: torch.Tensor | None,
    next_eps2: float,
    next_store2: bool,
    next_quant2: bool,
) -> _Outputs:
    del attn_out, norm_gate, layer_name
    hidden_size = next_w1.shape[0]
    return _fused_wide_write_read_rms_norm_fake(
        streams,
        streams[:, :hidden_size],
        None,
        w_attn_write,
        w_attn_ret,
        max_forget,
        next_read_logit1,
        next_w1,
        next_eps1,
        next_store1,
        next_quant1,
        next_read_logit2,
        next_w2,
        next_eps2,
        next_store2,
        next_quant2,
    )


def _mistral_large5_attn_only_tail(
    attn_out: torch.Tensor,
    norm_gate: torch.Tensor | None,
    streams: torch.Tensor,
    layer_name: LayerNameType,
    w_attn_write: torch.Tensor,
    w_attn_ret: torch.Tensor,
    max_forget: float,
    next_read_logit1: torch.Tensor,
    next_w1: torch.Tensor,
    next_eps1: float,
    next_store1: bool,
    next_quant1: bool,
    next_read_logit2: torch.Tensor | None,
    next_w2: torch.Tensor | None,
    next_eps2: float,
    next_store2: bool,
    next_quant2: bool,
) -> _Outputs:
    \"\"\"Dynamo-safe Wave B14 Track 4B attention-only layer tail (`self.mlp is None`).

    Arms single-shot MXFP8 epilogue direct peer store on Slot 0 for
    `self_attn.o_proj` when eligible, then consumes it in
    `_fused_allreduce_wide_write_read_rms_norm`.
    \"\"\"
    layer = get_forward_context().no_compile_layers[
        _resolve_layer_name(layer_name)
    ]
    num_tokens = int(streams.shape[0])
    hidden_size = int(next_w1.shape[0])
    oproj_pre_staged = False
    oproj_handles = (
        _can_arm_wide_peer_store(
            streams=streams,
            write_logit=w_attn_write,
            retention_logit=w_attn_ret,
            read_logit1=next_read_logit1,
            weight1=next_w1,
            read_logit2=next_read_logit2,
            weight2=next_w2,
            quantize1=next_quant1,
            quantize2=next_quant2,
            slot=0,
        )
        if (
            use_mxfp8_attn_only_peer_store()
            and not getattr(
                getattr(getattr(layer, "self_attn", None), "o_proj", None),
                "reduce_results",
                True,
            )
        )
        else None
    )
    if oproj_handles is not None:
        with flan_mxfp8_epilogue_peer_store_scope(
            oproj_handles, num_tokens, hidden_size
        ) as _oproj_peer_written:
            mixer_out = _run_mixer_oproj(layer, attn_out, norm_gate)
        oproj_pre_staged = bool(_oproj_peer_written[0])
    else:
        mixer_out = _run_mixer_oproj(layer, attn_out, norm_gate)
    return _fused_allreduce_wide_write_read_rms_norm(
        streams,
        mixer_out,
        None,
        w_attn_write,
        w_attn_ret,
        max_forget,
        next_read_logit1,
        next_w1,
        next_eps1,
        next_store1,
        next_quant1,
        next_read_logit2,
        next_w2,
        next_eps2,
        next_store2,
        next_quant2,
        pre_staged_peer=oproj_pre_staged,
        pre_staged_slot=0,
    )


direct_register_custom_op(
    op_name="mistral_large5_block_tail_pp",
    op_func=_mistral_large5_block_tail_pp,
    fake_impl=_mistral_large5_block_tail_pp_fake,
)
direct_register_custom_op(
    op_name="mistral_large5_attn_only_tail",
    op_func=_mistral_large5_attn_only_tail,
    fake_impl=_mistral_large5_attn_only_tail_fake,
)""",
        marker='op_name="mistral_large5_attn_only_tail",',
        desc="all_reduce_wide_residual: register mistral_large5_attn_only_tail custom op (Group A)",
    )

    # =========================================================================
    # Target 3: models/mistral/mistral_large5/nvidia/model.py (2 hunks)
    # =========================================================================
    model_py = _resolve_vllm_file(
        vllm_root, "models/mistral/mistral_large5/nvidia/model.py"
    )
    touched.append(model_py)

    # H14: Register attn_only_tail in MistralLarge5DecoderLayer.__init__
    apply_hunk(
        model_py,
        old="""        if (
            self.fuse_wide_ar
            and self.mlp is not None
            and compilation_config is not None
        ):
            pp_name = f"{prefix}.block_tail_pp"
            if pp_name in compilation_config.static_forward_context:
                raise ValueError(f"Duplicate layer name: {pp_name}")
            compilation_config.static_forward_context[pp_name] = self
            self._pp_layer_name = _encode_layer_name(pp_name)""",
        new="""        if (
            self.fuse_wide_ar
            and self.mlp is not None
            and compilation_config is not None
        ):
            pp_name = f"{prefix}.block_tail_pp"
            if pp_name in compilation_config.static_forward_context:
                raise ValueError(f"Duplicate layer name: {pp_name}")
            compilation_config.static_forward_context[pp_name] = self
            self._pp_layer_name = _encode_layer_name(pp_name)

        self._attn_only_tail_name: LayerNameType | None = None
        if (
            self.fuse_wide_ar
            and self.mlp is None
            and compilation_config is not None
        ):
            attn_tail_name = f"{prefix}.attn_only_tail"
            if attn_tail_name in compilation_config.static_forward_context:
                raise ValueError(f"Duplicate layer name: {attn_tail_name}")
            compilation_config.static_forward_context[attn_tail_name] = self
            self._attn_only_tail_name = _encode_layer_name(attn_tail_name)""",
        marker="self._attn_only_tail_name: LayerNameType | None = None",
        desc="model: register attn_only_tail static_forward_context entry for self.mlp is None layers",
    )

    # H15: Dispatch attention-only layers via torch.ops.vllm.mistral_large5_attn_only_tail
    apply_hunk(
        model_py,
        old="""                return new_streams, _unpack_wide_read_outputs(
                    tuple(pp_outputs),
                    next_store_normed,
                    next_quantize,
                    _pp_weight.dtype,
                )

        if isinstance(self.self_attn, MistralGDPAttention):""",
        new="""                return new_streams, _unpack_wide_read_outputs(
                    tuple(pp_outputs),
                    next_store_normed,
                    next_quantize,
                    _pp_weight.dtype,
                )

        if (
            self._attn_only_tail_name is not None
            and scatter is None
            and reduce_update
            and self.mlp is None
            and overlap is None
            and self.next_wide_reads is not None
        ):
            next_reads = self.next_wide_reads()
            _at_weight = next_reads[0].norm.weight
            if 1 <= len(next_reads) <= 2 and _can_use_fused_wide_reads(
                residual_streams, _at_weight
            ):
                if isinstance(self.self_attn, MistralGDPAttention):
                    assert normed is not None
                    attn_out, norm_gate = self.self_attn.forward_pre_oproj(
                        positions, normed, qkv_gate_input=linear_input
                    )
                else:
                    attn_out = self.self_attn.forward_pre_oproj(
                        linear_input, normed_hidden_states=normed
                    )
                    norm_gate = None

                next_store_normed, next_quantize, next_args = _prepare_wide_read_args(
                    residual_streams, next_reads
                )
                new_streams, *at_outputs = (
                    torch.ops.vllm.mistral_large5_attn_only_tail(
                        attn_out,
                        norm_gate,
                        residual_streams,
                        self._attn_only_tail_name,
                        self.attention_wide_residual.write_logit,
                        self.attention_wide_residual.retention_logit,
                        self.attention_wide_residual.max_forget,
                        *next_args[0],
                        *(
                            next_args[1]
                            if len(next_args) == 2
                            else (None, None, 0.0, False, False)
                        ),
                    )
                )
                return new_streams, _unpack_wide_read_outputs(
                    tuple(at_outputs),
                    next_store_normed,
                    next_quantize,
                    _at_weight.dtype,
                )

        if isinstance(self.self_attn, MistralGDPAttention):""",
        marker="torch.ops.vllm.mistral_large5_attn_only_tail(",
        desc="model: dispatch attention-only layers through mistral_large5_attn_only_tail",
    )

    return touched


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vllm-root",
        type=Path,
        default=Path(sysconfig.get_paths()["purelib"]) / "vllm",
        help="Path to the vllm package directory to patch.",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Skip py_compile validation after patching.",
    )
    args = parser.parse_args()
    touched = patch_all(args.vllm_root)
    if len(touched) != EXPECTED_TARGET_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_TARGET_COUNT} target files, got {len(touched)}"
        )
    if not args.no_compile:
        for p in touched:
            py_compile.compile(str(p), doraise=True)
    print(f"Patched & verified {len(touched)} files under {args.vllm_root}")


if __name__ == "__main__":
    main()
