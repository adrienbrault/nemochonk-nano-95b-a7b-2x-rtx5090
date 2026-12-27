#!/usr/bin/env python3
"""Opt-in online MXFP8 target lm_head (`FLAN_ML5_ONLINE_MXFP8_LM_HEAD=1`, default "0").

Idempotent patch on top of `nemochonk-vllm:r6-waveb3`:
1. `flan_ml5_1m.py`: adds `use_online_mxfp8_lm_head()` helper (default OFF).
2. `mxfp4_routed_experts.py`: dispatches `ParallelLMHead` to `FlanOnlineMxfp8LinearMethod`
   when `FLAN_ML5_ONLINE_MXFP8_LM_HEAD=1`.
3. `model_loader/reload/direct.py`: adds `FLAN_ML5_ONLINE_MXFP8_LM_HEAD` to the
   layerwise-reload guard.
4. `mtp.py`: handles shared MXFP8 `lm_head` (`weight.dtype == torch.float8_e4m3fn` +
   `_flan_ws_linear`) cleanly in both `post_share_weights()` and Level 2 sleep/wake
   `refresh_derived_weights()` without double-quantizing (direct uint8+scale gather
   + `swizzle_mxfp8_scale`).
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
) -> bool:
    text = path.read_text()
    if marker in text:
        print(f"[SKIP] {desc} ({path.name})")
        return False
    assert old in text, f"Target not found for {desc} in {path}"
    assert text.count(old) == 1, f"Multiple matches for {desc} in {path}"
    path.write_text(text.replace(old, new, 1))
    print(f"[OK]   {desc} ({path.name})")
    return True


def patch_all(vllm_root: Path) -> None:
    ml5_dir = vllm_root / "models/mistral/mistral_large5/nvidia"

    # 1. flan_ml5_1m.py: use_online_mxfp8_lm_head()
    flan_py = ml5_dir / "flan_ml5_1m.py"
    apply_hunk(
        flan_py,
        old="""def use_online_mxfp8_vision() -> bool:
    return os.environ.get("FLAN_ML5_ONLINE_MXFP8_VISION", "0") == "1" """,
        new="""def use_online_mxfp8_vision() -> bool:
    return os.environ.get("FLAN_ML5_ONLINE_MXFP8_VISION", "0") == "1"


def use_online_mxfp8_lm_head() -> bool:
    return os.environ.get("FLAN_ML5_ONLINE_MXFP8_LM_HEAD", "0") == "1" """,
        marker="def use_online_mxfp8_lm_head() -> bool:",
        desc="flan_ml5_1m: add use_online_mxfp8_lm_head (trailing-space fallback)",
    ) if 'return os.environ.get("FLAN_ML5_ONLINE_MXFP8_VISION", "0") == "1" ' in flan_py.read_text() else apply_hunk(
        flan_py,
        old="""def use_online_mxfp8_vision() -> bool:
    return os.environ.get("FLAN_ML5_ONLINE_MXFP8_VISION", "0") == "1" """,
        new="",
        marker="___never___",
        desc="noop",
    ) if False else apply_hunk(
        flan_py,
        old='def use_online_mxfp8_vision() -> bool:\n    return os.environ.get("FLAN_ML5_ONLINE_MXFP8_VISION", "0") == "1"',
        new='def use_online_mxfp8_vision() -> bool:\n    return os.environ.get("FLAN_ML5_ONLINE_MXFP8_VISION", "0") == "1"\n\n\ndef use_online_mxfp8_lm_head() -> bool:\n    return os.environ.get("FLAN_ML5_ONLINE_MXFP8_LM_HEAD", "0") == "1"',
        marker="def use_online_mxfp8_lm_head() -> bool:",
        desc="flan_ml5_1m: add use_online_mxfp8_lm_head()",
    )

    # 2. mxfp4_routed_experts.py: opt-in ParallelLMHead -> FlanOnlineMxfp8LinearMethod
    mre_py = ml5_dir / "mxfp4_routed_experts.py"
    apply_hunk(
        mre_py,
        old="""        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            FlanOnlineMxfp8LinearMethod,
            use_online_mxfp8_gdp,
            use_online_mxfp8_trunk,
            use_online_mxfp8_vision,
        )""",
        new="""        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            FlanOnlineMxfp8LinearMethod,
            use_online_mxfp8_gdp,
            use_online_mxfp8_lm_head,
            use_online_mxfp8_trunk,
            use_online_mxfp8_vision,
        )""",
        marker="use_online_mxfp8_lm_head,",
        desc="mxfp4_routed_experts: import use_online_mxfp8_lm_head",
    )

    apply_hunk(
        mre_py,
        old="""        if isinstance(layer, ParallelLMHead):
            return UnquantizedLinearMethod()""",
        new="""        if isinstance(layer, ParallelLMHead):
            if use_online_mxfp8_lm_head():
                return FlanOnlineMxfp8LinearMethod()
            return UnquantizedLinearMethod()""",
        marker="if use_online_mxfp8_lm_head():",
        desc="mxfp4_routed_experts: route ParallelLMHead to FlanOnlineMxfp8LinearMethod when enabled",
    )

    # 3. model_loader/reload/direct.py: include FLAN_ML5_ONLINE_MXFP8_LM_HEAD
    direct_py = vllm_root / "model_executor/model_loader/reload/direct.py"
    apply_hunk(
        direct_py,
        old="""        or _os.environ.get("FLAN_ML5_ONLINE_MXFP8_VISION", "0") == "1"
    ):""",
        new="""        or _os.environ.get("FLAN_ML5_ONLINE_MXFP8_VISION", "0") == "1"
        or _os.environ.get("FLAN_ML5_ONLINE_MXFP8_LM_HEAD", "0") == "1"
    ):""",
        marker='FLAN_ML5_ONLINE_MXFP8_LM_HEAD',
        desc="direct: include FLAN_ML5_ONLINE_MXFP8_LM_HEAD in layerwise guard",
    )

    # 3b. logits_processor.py: route FlanOnlineMxfp8LinearMethod through quant_method.apply()
    #     even when head_dtype == torch.float32 (FlanOnlineMxfp8LinearMethod inherits from
    #     UnquantizedLinearMethod, so isinstance() would otherwise hit raw torch.mm on FP8 weight).
    lp_py = vllm_root / "model_executor/layers/logits_processor.py"
    apply_hunk(
        lp_py,
        old="""        if self.head_dtype is None or self.head_dtype == hidden_states.dtype:
            return lm_head.quant_method.apply(
                lm_head, hidden_states, bias=embedding_bias
            )""",
        new="""        if (
            self.head_dtype is None
            or self.head_dtype == hidden_states.dtype
            or type(lm_head.quant_method).__name__ == "FlanOnlineMxfp8LinearMethod"
        ):
            logits = lm_head.quant_method.apply(
                lm_head, hidden_states, bias=embedding_bias
            )
            if self.head_dtype is not None and logits.dtype != self.head_dtype:
                logits = logits.to(self.head_dtype)
            return logits""",
        marker='type(lm_head.quant_method).__name__ == "FlanOnlineMxfp8LinearMethod"',
        desc="logits_processor: dispatch FlanOnlineMxfp8LinearMethod through quant_method.apply + cast to head_dtype",
    )

    # 4. mtp.py: support shared MXFP8 lm_head in post_share_weights & refresh_derived_weights
    mtp_py = ml5_dir / "mtp.py"

    apply_hunk(
        mtp_py,
        old="""        ids_all = torch.tensor(ids_list, dtype=torch.int64, device=device)
        self._flan_shortlist_ids_all_cpu = ids_all.cpu()
        self._flan_shortlist_v_valid = v_local
        self._flan_shortlist_tp_size = tp_size
        local_weight = self._gather_shortlist_local_weight(ids_all)

        self._flan_shortlist_ids = ids_all[
            tp_rank * v_local : (tp_rank + 1) * v_local
        ].contiguous()

        use_mxfp8 = os.getenv("FLAN_ML5_MTP_DRAFT_SHORTLIST_MXFP8", "0") == "1"
        if use_mxfp8 and dtype == torch.bfloat16 and (hidden_size % 32 == 0):
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                mxfp8_e4m3_quantize,
            )

            padded_v = ((v_local + 127) // 128) * 128
            if padded_v != v_local:
                w_pad = torch.zeros(
                    (padded_v, hidden_size), dtype=dtype, device=device
                )
                w_pad[:v_local].copy_(local_weight)
                del local_weight
            else:
                w_pad = local_weight.contiguous()
            w_q, s_linear = mxfp8_e4m3_quantize(w_pad, is_sf_swizzled_layout=False)
            _, s_swizzled = mxfp8_e4m3_quantize(w_pad, is_sf_swizzled_layout=True)
            del w_pad
            self._flan_shortlist_w_mxfp8 = w_q.contiguous()
            self._flan_shortlist_w_mxfp8_u8 = self._flan_shortlist_w_mxfp8.view(
                torch.uint8
            )
            self._flan_shortlist_s_linear = s_linear.view(torch.uint8).contiguous()
            self._flan_shortlist_s_swizzled = s_swizzled.contiguous()
            self._flan_shortlist_weight = None
            torch.cuda.empty_cache()
            vram_mib = (
                self._flan_shortlist_w_mxfp8.numel()
                + self._flan_shortlist_s_linear.numel()
                + self._flan_shortlist_s_swizzled.numel()
                + self._flan_shortlist_ids.numel() * 8
            ) / (1024 * 1024)
            logger.info(
                "FLAN MTP draft shortlist enabled: mode=%s V=%d (v_local=%d, MXFP8, %.1f MiB/rank).",
                "file" if shortlist_file else mode,
                usable,
                v_local,
                vram_mib,
            )""",
        new="""        ids_all = torch.tensor(ids_list, dtype=torch.int64, device=device)
        self._flan_shortlist_ids_all_cpu = ids_all.cpu()
        self._flan_shortlist_v_valid = v_local
        self._flan_shortlist_tp_size = tp_size
        self._flan_shortlist_ids = ids_all[
            tp_rank * v_local : (tp_rank + 1) * v_local
        ].contiguous()

        use_mxfp8 = os.getenv("FLAN_ML5_MTP_DRAFT_SHORTLIST_MXFP8", "0") == "1"
        if dtype == torch.float8_e4m3fn and hasattr(lm_head, "_flan_ws_linear"):
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                swizzle_mxfp8_scale,
            )

            local_w_u8, local_s_u8 = self._gather_shortlist_local_mxfp8(ids_all)
            padded_v = ((v_local + 127) // 128) * 128
            scale_k = hidden_size // 32
            if padded_v != v_local:
                w_pad_u8 = torch.zeros(
                    (padded_v, hidden_size), dtype=torch.uint8, device=device
                )
                w_pad_u8[:v_local].copy_(local_w_u8)
                s_pad_u8 = torch.full(
                    (padded_v, scale_k), 127, dtype=torch.uint8, device=device
                )
                s_pad_u8[:v_local].copy_(local_s_u8)
                del local_w_u8, local_s_u8
            else:
                w_pad_u8 = local_w_u8.contiguous()
                s_pad_u8 = local_s_u8.contiguous()
            s_swizzled = swizzle_mxfp8_scale(
                s_pad_u8.view(torch.float8_e8m0fnu), M=padded_v, K=hidden_size
            )
            self._flan_shortlist_w_mxfp8 = w_pad_u8.view(torch.float8_e4m3fn).contiguous()
            self._flan_shortlist_w_mxfp8_u8 = self._flan_shortlist_w_mxfp8.view(
                torch.uint8
            )
            self._flan_shortlist_s_linear = s_pad_u8.contiguous()
            self._flan_shortlist_s_swizzled = s_swizzled.contiguous()
            self._flan_shortlist_weight = None
            torch.cuda.empty_cache()
            vram_mib = (
                self._flan_shortlist_w_mxfp8.numel()
                + self._flan_shortlist_s_linear.numel()
                + self._flan_shortlist_s_swizzled.numel()
                + self._flan_shortlist_ids.numel() * 8
            ) / (1024 * 1024)
            logger.info(
                "FLAN MTP draft shortlist enabled: mode=%s V=%d (v_local=%d, MXFP8-direct, %.1f MiB/rank).",
                "file" if shortlist_file else mode,
                usable,
                v_local,
                vram_mib,
            )
        elif use_mxfp8 and dtype == torch.bfloat16 and (hidden_size % 32 == 0):
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                mxfp8_e4m3_quantize,
            )

            local_weight = self._gather_shortlist_local_weight(ids_all)
            padded_v = ((v_local + 127) // 128) * 128
            if padded_v != v_local:
                w_pad = torch.zeros(
                    (padded_v, hidden_size), dtype=dtype, device=device
                )
                w_pad[:v_local].copy_(local_weight)
                del local_weight
            else:
                w_pad = local_weight.contiguous()
            w_q, s_linear = mxfp8_e4m3_quantize(w_pad, is_sf_swizzled_layout=False)
            _, s_swizzled = mxfp8_e4m3_quantize(w_pad, is_sf_swizzled_layout=True)
            del w_pad
            self._flan_shortlist_w_mxfp8 = w_q.contiguous()
            self._flan_shortlist_w_mxfp8_u8 = self._flan_shortlist_w_mxfp8.view(
                torch.uint8
            )
            self._flan_shortlist_s_linear = s_linear.view(torch.uint8).contiguous()
            self._flan_shortlist_s_swizzled = s_swizzled.contiguous()
            self._flan_shortlist_weight = None
            torch.cuda.empty_cache()
            vram_mib = (
                self._flan_shortlist_w_mxfp8.numel()
                + self._flan_shortlist_s_linear.numel()
                + self._flan_shortlist_s_swizzled.numel()
                + self._flan_shortlist_ids.numel() * 8
            ) / (1024 * 1024)
            logger.info(
                "FLAN MTP draft shortlist enabled: mode=%s V=%d (v_local=%d, MXFP8, %.1f MiB/rank).",
                "file" if shortlist_file else mode,
                usable,
                v_local,
                vram_mib,
            )""",
        marker="MXFP8-direct",
        desc="mtp: direct MXFP8 shortlist gather when lm_head is already MXFP8",
    )

    apply_hunk(
        mtp_py,
        old="""        else:
            self._flan_shortlist_weight = local_weight.contiguous()""",
        new="""        else:
            local_weight = self._gather_shortlist_local_weight(ids_all)
            self._flan_shortlist_weight = local_weight.contiguous()""",
        marker="else:\n            local_weight = self._gather_shortlist_local_weight(ids_all)",
        desc="mtp: move BF16 shortlist gather into else branch",
    )

    apply_hunk(
        mtp_py,
        old="""    @torch.no_grad()
    def refresh_derived_weights(self) -> None:
        \"\"\"Refresh TP-sharded MTP draft shortlist weights/IDs IN-PLACE after
        Level 2 sleep/wake or weight reload so captured CUDA graph pointers stay valid.\"\"\"
        self._flan_shortlist_refreshed = True
        if self._flan_shortlist_ids is None:
            return
        ids_all_cpu = getattr(self, "_flan_shortlist_ids_all_cpu", None)
        if ids_all_cpu is None:
            return
        lm_head = self.lm_head
        weight = getattr(lm_head, "weight", None)
        if weight is None:
            return
        device = weight.device
        tp_rank = lm_head.tp_rank
        v_local = self._flan_shortlist_v_valid
        ids_all = ids_all_cpu.to(device=device, non_blocking=True)
        self._flan_shortlist_ids.copy_(
            ids_all[tp_rank * v_local : (tp_rank + 1) * v_local]
        )
        local_weight = self._gather_shortlist_local_weight(ids_all)
        del ids_all

        if self._flan_shortlist_w_mxfp8 is not None:""",
        new="""    def _gather_shortlist_local_mxfp8(
        self, ids_all: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lm_head = self.lm_head
        w_u8 = lm_head.weight.view(torch.uint8)
        ws_u8 = lm_head._flan_ws_linear
        tp_size = lm_head.tp_size
        tp_rank = lm_head.tp_rank
        v_local = self._flan_shortlist_v_valid
        hidden_size = w_u8.shape[1]
        scale_k = ws_u8.shape[1]
        device = w_u8.device
        vocab_start = lm_head.shard_indices.org_vocab_start_index
        vocab_end = lm_head.shard_indices.org_vocab_end_index

        local_w = torch.empty((v_local, hidden_size), dtype=torch.uint8, device=device)
        local_s = torch.empty((v_local, scale_k), dtype=torch.uint8, device=device)
        chunk_rows = 2048
        for dst_r in range(tp_size):
            dst_ids = ids_all[dst_r * v_local : (dst_r + 1) * v_local]
            for c0 in range(0, v_local, chunk_rows):
                c1 = min(c0 + chunk_rows, v_local)
                sub_ids = dst_ids[c0:c1]
                # Use int32 all_reduce (each row owned by <=1 rank, so sum is exact).
                w_buf = torch.zeros((c1 - c0, hidden_size), dtype=torch.int32, device=device)
                s_buf = torch.zeros((c1 - c0, scale_k), dtype=torch.int32, device=device)
                owned = (sub_ids >= vocab_start) & (sub_ids < vocab_end)
                if owned.any():
                    src_idx = sub_ids[owned] - vocab_start
                    w_buf[owned] = w_u8[src_idx].to(torch.int32)
                    s_buf[owned] = ws_u8[src_idx].to(torch.int32)
                if tp_size > 1:
                    w_buf = tensor_model_parallel_all_reduce(w_buf)
                    s_buf = tensor_model_parallel_all_reduce(s_buf)
                if tp_rank == dst_r:
                    local_w[c0:c1].copy_(w_buf.to(torch.uint8))
                    local_s[c0:c1].copy_(s_buf.to(torch.uint8))
        return local_w, local_s

    @torch.no_grad()
    def refresh_derived_weights(self) -> None:
        \"\"\"Refresh TP-sharded MTP draft shortlist weights/IDs IN-PLACE after
        Level 2 sleep/wake or weight reload so captured CUDA graph pointers stay valid.\"\"\"
        self._flan_shortlist_refreshed = True
        if self._flan_shortlist_ids is None:
            return
        ids_all_cpu = getattr(self, "_flan_shortlist_ids_all_cpu", None)
        if ids_all_cpu is None:
            return
        lm_head = self.lm_head
        weight = getattr(lm_head, "weight", None)
        if weight is None:
            return
        device = weight.device
        tp_rank = lm_head.tp_rank
        v_local = self._flan_shortlist_v_valid
        ids_all = ids_all_cpu.to(device=device, non_blocking=True)
        self._flan_shortlist_ids.copy_(
            ids_all[tp_rank * v_local : (tp_rank + 1) * v_local]
        )

        if weight.dtype == torch.float8_e4m3fn and hasattr(lm_head, "_flan_ws_linear"):
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                swizzle_mxfp8_scale,
            )

            assert self._flan_shortlist_w_mxfp8 is not None
            assert self._flan_shortlist_s_linear is not None
            assert self._flan_shortlist_s_swizzled is not None
            local_w_u8, local_s_u8 = self._gather_shortlist_local_mxfp8(ids_all)
            del ids_all
            hidden_size = local_w_u8.shape[1]
            scale_k = local_s_u8.shape[1]
            padded_v = self._flan_shortlist_w_mxfp8.shape[0]
            if padded_v != v_local:
                w_pad_u8 = torch.zeros(
                    (padded_v, hidden_size), dtype=torch.uint8, device=device
                )
                w_pad_u8[:v_local].copy_(local_w_u8)
                s_pad_u8 = torch.full(
                    (padded_v, scale_k), 127, dtype=torch.uint8, device=device
                )
                s_pad_u8[:v_local].copy_(local_s_u8)
                del local_w_u8, local_s_u8
            else:
                w_pad_u8 = local_w_u8.contiguous()
                s_pad_u8 = local_s_u8.contiguous()
            s_swizzled = swizzle_mxfp8_scale(
                s_pad_u8.view(torch.float8_e8m0fnu), M=padded_v, K=hidden_size
            )
            self._flan_shortlist_w_mxfp8.view(torch.uint8).copy_(w_pad_u8)
            self._flan_shortlist_s_linear.copy_(s_pad_u8)
            self._flan_shortlist_s_swizzled.copy_(s_swizzled)
            return

        local_weight = self._gather_shortlist_local_weight(ids_all)
        del ids_all

        if self._flan_shortlist_w_mxfp8 is not None:""",
        marker="def _gather_shortlist_local_mxfp8(",
        desc="mtp: add _gather_shortlist_local_mxfp8 and MXFP8 refresh_derived_weights path",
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
