#!/usr/bin/env python3
"""Wave B2 lossless runtime optimizations on top of nemochonk-vllm:r4-waveb1.

Idempotent, env-gated patch script implementing four 100%-lossless optimizations
for Mistral 5 NemoChonk-Nano-95B-A7B on flan (2x RTX 5090, TP=2, MTP=3,
NVFP4 288B KV, 1M ctx):

1. Fused MTP=3 Decode CUDA Graph (`FLAN_ML5_FUSED_MTP_GRAPH`, default "1"):
   - Enables `supports_draft_decode_metadata_update` + `update_draft_decode_metadata`
     on `SparseMQAMetadataBuilder` (preserving `query_start_loc` on `SparseMQAMetadata`).
   - Overrides `KimiK3IndexerMetadataBuilder.update_draft_decode_metadata` to recompute
     `metadata.slot_mapping` via capture-safe `get_compressed_slot_mapping(..., compress_ratio=1)`
     for draft steps 1..N while protecting CUDA-graph-padded rows (query_len == 0 / PAD).

2. 100%-Lossless MTP-Only Draft Local-Argmax + Optional Draft Vocab Shortlist:
   - `FLAN_ML5_MTP_LOCAL_ARGMAX` (default "1"): enables `use_local_argmax_reduction`
     for greedy `MistralLarge5MTP` drafts and implements `MistralLarge5MTP.get_top_tokens()`
     (skipping monotone `soft_cap` / positive `scale` over the full 131K shard).
   - `FLAN_ML5_MTP_DRAFT_SHORTLIST_V` (default "0", e.g. 32768 / 65536),
     `FLAN_ML5_MTP_DRAFT_SHORTLIST_MODE` (default "latin", fallback "prefix"),
     `FLAN_ML5_MTP_DRAFT_SHORTLIST_FILE` (optional explicit token-ID file),
     `FLAN_ML5_MTP_DRAFT_SHORTLIST_MXFP8` (default "0"): builds a TP-sharded draft-only
     shortlist head (BF16 or online MXFP8 via `mxfp8_gemv_sm120` / `mm_mxfp8`) inside
     `post_share_weights` after `load_eagle_model`. Target verify always uses full 262K BF16.

3. Capped BF16 SparseMQA Prefill Workspace + Zero-SFU NVFP4->BF16 Gather:
   - `FLAN_ML5_NVFP4_PREFILL_WS_ROWS` (default "32768", 32 MiB shared workspace):
     routes prefill requests with `seq_len <= workspace_rows` to the BF16 workspace via
     `num_fp8_prefills`, and safely forces any request with `seq_len > workspace_rows`
     (e.g. 64K..1M prompts) onto the direct NVFP4 kernel so `split_prefill_chunks` never overflows.
   - Fixes `_e2m1_dequant` in `flan_ml5_1m.py` to the zero-SFU bit-exact integer formula
     (speeding up both `_gather_mqa_nvfp4_rows_kernel` and `_compute_nvfp4_tile`).

4. `RoutedMoEOverlap` Max-Tokens Gate (`FLAN_ML5_MOE_OVERLAP_MAX_TOKENS`, default "32"):
   - Runs FITQ2 routed experts single-stream on the main stream in FULL graphs when
     `num_tokens > FLAN_ML5_MOE_OVERLAP_MAX_TOKENS`, preserving `late_fork` and
     `join_ordered` invariants cleanly.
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
    # 1. flan_ml5_1m.py: zero-SFU bit-exact _e2m1_dequant + shortlist helper
    # =========================================================================
    flan_py = ml5_dir / "flan_ml5_1m.py"

    apply_hunk(
        flan_py,
        old="""@triton.jit
def _e2m1_dequant(nibble: tl.tensor) -> tl.tensor:
    m = nibble & 7
    exp = m >> 1
    mant = (m & 1).to(tl.float32)
    val = tl.where(
        exp == 0,
        mant * 0.5,
        (1.0 + mant * 0.5) * tl.exp2((exp - 1).to(tl.float32)),
    )
    return tl.where((nibble & 8) != 0, -val, val)""",
        new="""@triton.jit
def _e2m1_dequant(nibble: tl.tensor) -> tl.tensor:
    n = nibble.to(tl.int32)
    m = n & 7
    mag = tl.where(m <= 1, m * 0x3F000000, (m + 252) << 22)
    bits = mag | ((n & 8) << 28)
    return bits.to(tl.float32, bitcast=True)""",
        marker="mag = tl.where(m <= 1, m * 0x3F000000, (m + 252) << 22)",
        desc="flan_ml5_1m: zero-SFU bit-exact _e2m1_dequant",
    )

    shortlist_helper = '''

# ---------------------------------------------------------------------------
# 4. Deterministic Tekken / prefix / file draft vocab shortlist builder (Wave B2)
# ---------------------------------------------------------------------------
def _is_latin_ascii_math(token_str: str) -> bool:
    if not token_str:
        return False
    for ch in token_str:
        o = ord(ch)
        if not (o < 0x0250 or 0x2000 <= o <= 0x27FF):
            return False
    return True


def build_draft_shortlist_ids(
    vocab_size: int,
    shortlist_v: int,
    *,
    model_path: str | None = None,
    mode: str = "latin",
    shortlist_file: str | None = None,
) -> list[int]:
    """Return a deterministic list of unique global token IDs in [0, vocab_size).

    Precedence:
    1. Explicit `shortlist_file` (JSON int list or whitespace-separated ints).
    2. `mode == "latin"` with `tekken.json` in `model_path`:
       special (0..num_special-1) + single bytes + top global BPE merges up to 4096
       + Latin/ASCII/Math UTF-8 BPE tokens in rank order up to `shortlist_v`.
    3. Fallback `"prefix"`: `[0 .. min(shortlist_v, vocab_size) - 1]`.
    """
    import base64
    import json

    if shortlist_file:
        raw = open(shortlist_file, "r", encoding="utf-8").read().strip()
        if raw.startswith("["):
            parsed = [int(x) for x in json.loads(raw)]
        else:
            parsed = [int(tok) for tok in raw.split() if tok.strip()]
        seen: set[int] = set()
        out: list[int] = []
        for tid in parsed:
            if 0 <= tid < vocab_size and tid not in seen:
                seen.add(tid)
                out.append(tid)
                if shortlist_v > 0 and len(out) >= shortlist_v:
                    break
        return out

    target_v = min(max(int(shortlist_v), 0), vocab_size)
    if target_v == 0:
        return []

    tekken_path: str | None = None
    if mode == "latin" and model_path:
        cand = os.path.join(model_path, "tekken.json")
        if os.path.isfile(cand):
            tekken_path = cand

    if tekken_path is not None:
        with open(tekken_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        cfg = data.get("config") or {}
        num_special = int(cfg.get("default_num_special_tokens", 1000))
        prefix_end = min(max(num_special + 256, 4096), target_v, vocab_size)
        selected: list[int] = list(range(prefix_end))
        seen = set(selected)
        vocab_entries = data.get("vocab") or []
        vocab_entries = sorted(vocab_entries, key=lambda e: int(e.get("rank", 0)))
        for entry in vocab_entries:
            if len(selected) >= target_v:
                break
            tid = num_special + int(entry["rank"])
            if tid < 0 or tid >= vocab_size or tid in seen:
                continue
            tok_str = entry.get("token_str")
            if tok_str is None:
                tb = entry.get("token_bytes")
                if not tb:
                    continue
                try:
                    tok_str = base64.b64decode(tb).decode("utf-8")
                except Exception:
                    continue
            if _is_latin_ascii_math(tok_str):
                seen.add(tid)
                selected.append(tid)
        if len(selected) < target_v:
            for tid in range(vocab_size):
                if tid not in seen:
                    seen.add(tid)
                    selected.append(tid)
                    if len(selected) >= target_v:
                        break
        return selected[:target_v]

    return list(range(target_v))
'''
    ftxt = flan_py.read_text()
    if "def build_draft_shortlist_ids(" not in ftxt:
        flan_py.write_text(ftxt + shortlist_helper)
        print(f"[OK]   flan_ml5_1m: add build_draft_shortlist_ids ({flan_py.name})")
    else:
        print(f"[SKIP] flan_ml5_1m: add build_draft_shortlist_ids ({flan_py.name})")

    # =========================================================================
    # 2. sparse_mqa.py: fused MTP decode metadata update + capped BF16 workspace
    # =========================================================================
    sparse_mqa_py = ml5_dir / "sparse_mqa.py"

    apply_hunk(
        sparse_mqa_py,
        old="""import functools
from dataclasses import dataclass, field, replace""",
        new="""import functools
import os
from dataclasses import dataclass, field, replace""",
        marker="\nimport os\nfrom dataclasses import dataclass, field, replace",
        desc="sparse_mqa: import os",
    )

    apply_hunk(
        sparse_mqa_py,
        old="""def _prefill_workspace_rows(vllm_config: VllmConfig) -> int:
    \"\"\"Rows of the bf16 prefill workspace, sized as sparse MLA's.\"\"\"
    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import use_nvfp4_kv
    if use_nvfp4_kv():
        return 1
    factor = vllm_config.attention_config.sparse_mla_prefill_workspace_factor
    assert factor is not None
    return vllm_config.model_config.max_model_len * factor""",
        new="""def _prefill_workspace_rows(vllm_config: VllmConfig) -> int:
    \"\"\"Rows of the bf16 prefill workspace, sized as sparse MLA's.\"\"\"
    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import use_nvfp4_kv
    if use_nvfp4_kv():
        ws_rows = int(os.getenv("FLAN_ML5_NVFP4_PREFILL_WS_ROWS", "32768"))
        return max(1, min(ws_rows, vllm_config.model_config.max_model_len))
    factor = vllm_config.attention_config.sparse_mla_prefill_workspace_factor
    assert factor is not None
    return vllm_config.model_config.max_model_len * factor""",
        marker="FLAN_ML5_NVFP4_PREFILL_WS_ROWS",
        desc="sparse_mqa: capped BF16 prefill workspace rows for NVFP4 KV",
    )

    apply_hunk(
        sparse_mqa_py,
        old="""@dataclass
class SparseMQAMetadata(AttentionMetadata):
    num_actual_tokens: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    token_to_req: torch.Tensor
    # FP8 cache only: tokens on the FP8 kernel come first (decodes and short
    # prefills of long contexts), then those on the workspace.
    num_fp8_tokens: int = 0
    prefill: SparseMQAPrefill | None = None""",
        new="""@dataclass
class SparseMQAMetadata(AttentionMetadata):
    num_actual_tokens: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    token_to_req: torch.Tensor
    # FP8 cache only: tokens on the FP8 kernel come first (decodes and short
    # prefills of long contexts), then those on the workspace.
    num_fp8_tokens: int = 0
    prefill: SparseMQAPrefill | None = None
    query_start_loc: torch.Tensor | None = None""",
        marker="query_start_loc: torch.Tensor | None = None",
        desc="sparse_mqa: add query_start_loc to SparseMQAMetadata",
    )

    apply_hunk(
        sparse_mqa_py,
        old="""        if self.is_fp8:
            self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
            self.workspace_rows = _prefill_workspace_rows(vllm_config)
            local_heads = vllm_config.model_config.get_num_attention_heads(
                vllm_config.parallel_config
            )
            self.rows_per_prefill_query = _rows_per_prefill_query(local_heads)""",
        new="""        if self.is_fp8:
            self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
            self.workspace_rows = _prefill_workspace_rows(vllm_config)
            local_heads = vllm_config.model_config.get_num_attention_heads(
                vllm_config.parallel_config
            )
            self.rows_per_prefill_query = _rows_per_prefill_query(local_heads)
        self.supports_draft_decode_metadata_update = (
            os.getenv("FLAN_ML5_FUSED_MTP_GRAPH", "1") == "1"
            and self.dcp_size == 1
        )""",
        marker="FLAN_ML5_FUSED_MTP_GRAPH",
        desc="sparse_mqa: enable env-gated supports_draft_decode_metadata_update",
    )

    apply_hunk(
        sparse_mqa_py,
        old="""        metadata = SparseMQAMetadata(
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping,
            token_to_req=common_attn_metadata.token_to_req_indices(
                self.token_to_req_buffer
            ),
        )""",
        new="""        metadata = SparseMQAMetadata(
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping,
            token_to_req=common_attn_metadata.token_to_req_indices(
                self.token_to_req_buffer
            ),
            query_start_loc=common_attn_metadata.query_start_loc,
        )""",
        marker="query_start_loc=common_attn_metadata.query_start_loc,",
        desc="sparse_mqa: store query_start_loc in SparseMQAMetadataBuilder.build",
    )

    apply_hunk(
        sparse_mqa_py,
        old="""            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import use_nvfp4_kv
            num_short = (
                num_prefills
                if use_nvfp4_kv()
                else num_fp8_prefills(
                    np.diff(query_start_loc[num_decodes : prefills.stop + 1]),
                    seq_lens_cpu[prefills].numpy(),
                    self.rows_per_prefill_query,
                )
            )""",
        new="""            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import use_nvfp4_kv
            prefill_query_lens = np.diff(
                query_start_loc[num_decodes : prefills.stop + 1]
            )
            prefill_seq_lens_np = seq_lens_cpu[prefills].numpy()
            if use_nvfp4_kv() and self.workspace_rows <= 1:
                num_short = num_prefills
            else:
                over = np.flatnonzero(prefill_seq_lens_np > self.workspace_rows)
                min_short = int(over[-1]) + 1 if over.size > 0 else 0
                if min_short >= num_prefills:
                    num_short = num_prefills
                else:
                    num_short = min_short + num_fp8_prefills(
                        prefill_query_lens[min_short:],
                        prefill_seq_lens_np[min_short:],
                        self.rows_per_prefill_query,
                    )""",
        marker="over = np.flatnonzero(prefill_seq_lens_np > self.workspace_rows)",
        desc="sparse_mqa: safe >workspace_rows fallback in build()",
    )

    apply_hunk(
        sparse_mqa_py,
        old="""        return replace(
            metadata, block_table=blk_table, slot_mapping=slot_mapping, prefill=prefill
        )


class SparseMQAImpl""",
        new="""        return replace(
            metadata, block_table=blk_table, slot_mapping=slot_mapping, prefill=prefill
        )

    def update_draft_decode_metadata(
        self,
        metadata: SparseMQAMetadata,
    ) -> None:
        num_tokens = metadata.num_actual_tokens
        if num_tokens == 0:
            return
        assert metadata.prefill is None
        assert metadata.query_start_loc is not None
        from vllm.v1.attention.ops.metadata import compute_token_to_req_indices

        compute_token_to_req_indices(
            metadata.query_start_loc,
            metadata.token_to_req,
            num_tokens,
            num_tokens,
        )


class SparseMQAImpl""",
        marker="def update_draft_decode_metadata(\n        self,\n        metadata: SparseMQAMetadata,",
        desc="sparse_mqa: add SparseMQAMetadataBuilder.update_draft_decode_metadata",
    )

    # =========================================================================
    # 3. dsa_cache.py: KimiK3IndexerMetadataBuilder.update_draft_decode_metadata
    # =========================================================================
    dsa_cache_py = vllm_root / "models/kimi_k3/common/dsa_cache.py"

    apply_hunk(
        dsa_cache_py,
        old="""        metadata = super().build(
            common_prefix_len,
            replace(common_attn_metadata, slot_mapping=slot_mapping),
            fast_build,
        )
        if self.indexer_uses_fp4 and current_platform.is_rocm() and metadata.prefill:
            from vllm.models.kimi_k3.amd.ops.fp4_indexer_prefill import (
                prepare_prefill_metadata,
            )

            metadata.prefill = prepare_prefill_metadata(
                metadata.prefill,
                self.dcp_world_size,
                self.dcp_rank,
                self.cp_kv_cache_interleave_size,
            )
        return metadata""",
        new="""        metadata = super().build(
            common_prefix_len,
            replace(common_attn_metadata, slot_mapping=slot_mapping),
            fast_build,
        )
        metadata._raw_slot_mapping = common_attn_metadata.slot_mapping
        if self.indexer_uses_fp4 and current_platform.is_rocm() and metadata.prefill:
            from vllm.models.kimi_k3.amd.ops.fp4_indexer_prefill import (
                prepare_prefill_metadata,
            )

            metadata.prefill = prepare_prefill_metadata(
                metadata.prefill,
                self.dcp_world_size,
                self.dcp_rank,
                self.cp_kv_cache_interleave_size,
            )
        return metadata

    def update_draft_decode_metadata(
        self,
        metadata: DeepseekV32IndexerMetadata,
    ) -> None:
        super().update_draft_decode_metadata(metadata)
        decode = metadata.decode
        if decode is None or metadata.num_decode_tokens == 0:
            return
        if self.compress_ratio == 1:
            num_tokens = metadata.num_decode_tokens
            raw_slot_mapping = getattr(metadata, "_raw_slot_mapping", None)
            if raw_slot_mapping is None:
                raw_slot_mapping = self.arange_buffer[:num_tokens].to(torch.int64)
            else:
                raw_slot_mapping = raw_slot_mapping[:num_tokens]
            query_start_loc = (
                decode.query_start_loc
                if decode.query_start_loc is not None
                else self.arange_buffer[: num_tokens + 1]
            )
            get_compressed_slot_mapping(
                num_tokens,
                raw_slot_mapping,
                query_start_loc,
                metadata.seq_lens[:num_tokens],
                decode.block_table,
                self.kv_cache_spec.block_size,
                compress_ratio=1,
                out=metadata.slot_mapping,
                dcp_world_size=self.dcp_world_size,
                cp_interleave=self.cp_kv_cache_interleave_size,
            )""",
        marker="metadata._raw_slot_mapping = common_attn_metadata.slot_mapping",
        desc="dsa_cache: override KimiK3IndexerMetadataBuilder.update_draft_decode_metadata",
    )

    # =========================================================================
    # 4. speculative.py + eagle/utils.py + mtp.py: Local Argmax + Draft Shortlist
    # =========================================================================
    spec_py = vllm_root / "config/speculative.py"

    apply_hunk(
        spec_py,
        old="""        if (
            config_cls.adaptive_verification_uses_draft_logits
            and self.enable_adaptive_verification
            and self.use_local_argmax_reduction
        ):""",
        new="""        draft_cfg = getattr(self, "draft_model_config", None)
        draft_hf = getattr(draft_cfg, "hf_config", None)
        draft_mt = getattr(draft_hf, "model_type", None)
        draft_arches = set(getattr(draft_cfg, "architectures", ()) or ())
        if (
            (draft_mt == "mistral_large5_mtp" or "MistralLarge5MTP" in draft_arches)
            and self.draft_sample_method == "greedy"
            and not self.enable_adaptive_verification
            and (
                os.getenv("FLAN_ML5_MTP_LOCAL_ARGMAX", "1") == "1"
                or int(os.getenv("FLAN_ML5_MTP_DRAFT_SHORTLIST_V", "0")) > 0
                or bool(os.getenv("FLAN_ML5_MTP_DRAFT_SHORTLIST_FILE", "").strip())
            )
        ):
            self.use_local_argmax_reduction = True

        if (
            config_cls.adaptive_verification_uses_draft_logits
            and self.enable_adaptive_verification
            and self.use_local_argmax_reduction
        ):""",
        marker="FLAN_ML5_MTP_LOCAL_ARGMAX",
        desc="speculative: auto-enable use_local_argmax_reduction for MistralLarge5MTP",
    )

    eagle_utils_py = vllm_root / "v1/worker/gpu/spec_decode/eagle/utils.py"

    apply_hunk(
        eagle_utils_py,
        old="""    if hasattr(target_inner, "topk_indices_buffer"):
        target_buffer = target_inner.topk_indices_buffer
        if target_buffer is not None:
            for _, module in draft_inner.named_modules():
                if hasattr(module, "topk_indices_buffer"):
                    module.topk_indices_buffer = target_buffer

    return eagle_model""",
        new="""    if hasattr(target_inner, "topk_indices_buffer"):
        target_buffer = target_inner.topk_indices_buffer
        if target_buffer is not None:
            for _, module in draft_inner.named_modules():
                if hasattr(module, "topk_indices_buffer"):
                    module.topk_indices_buffer = target_buffer

    if hasattr(eagle_model, "post_share_weights"):
        eagle_model.post_share_weights(vllm_config)

    return eagle_model""",
        marker='if hasattr(eagle_model, "post_share_weights"):',
        desc="eagle/utils: invoke post_share_weights after sharing target lm_head",
    )

    mtp_py = ml5_dir / "mtp.py"

    apply_hunk(
        mtp_py,
        old="""import copy
from collections.abc import Iterable
from typing import ClassVar

import regex as re
import torch
from torch import nn""",
        new="""import copy
import os
from collections.abc import Iterable
from typing import ClassVar

import regex as re
import torch
import torch.nn.functional as F
from torch import nn

from vllm.distributed import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger""",
        marker="tensor_model_parallel_all_gather,",
        desc="mtp: add distributed/F/os imports",
    )

    apply_hunk(
        mtp_py,
        old="""_MTP_LAYER_WEIGHT = re.compile(r"^mtp_layers\\.(\\d+)\\.(.+)$")""",
        new="""logger = init_logger(__name__)
_MTP_LAYER_WEIGHT = re.compile(r"^mtp_layers\\.(\\d+)\\.(.+)$")""",
        marker="logger = init_logger(__name__)\n_MTP_LAYER_WEIGHT",
        desc="mtp: init logger",
    )

    apply_hunk(
        mtp_py,
        old="""        self.logits_processor = LogitsProcessor(
            draft_hf_config.vocab_size,
            soft_cap=getattr(draft_hf_config, "softmax_tanh_gating", None),
        )""",
        new="""        self.logits_processor = LogitsProcessor(
            draft_hf_config.vocab_size,
            soft_cap=getattr(draft_hf_config, "softmax_tanh_gating", None),
        )
        self._flan_shortlist_ids: torch.Tensor | None = None
        self._flan_shortlist_weight: torch.Tensor | None = None
        self._flan_shortlist_w_mxfp8: torch.Tensor | None = None
        self._flan_shortlist_w_mxfp8_u8: torch.Tensor | None = None
        self._flan_shortlist_s_linear: torch.Tensor | None = None
        self._flan_shortlist_s_swizzled: torch.Tensor | None = None
        self._flan_shortlist_v_valid: int = 0
        self._flan_shortlist_tp_size: int = 1""",
        marker="self._flan_shortlist_ids: torch.Tensor | None = None",
        desc="mtp: initialize draft shortlist fields",
    )

    apply_hunk(
        mtp_py,
        old="""    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)""",
        new="""    def post_share_weights(self, vllm_config: VllmConfig) -> None:
        \"\"\"Build optional TP-sharded MTP-only draft shortlist head after target
        lm_head is shared. Target verification always keeps the full 262K head.\"\"\"
        spec_cfg = vllm_config.speculative_config
        if spec_cfg is None or not spec_cfg.use_local_argmax_reduction:
            return
        shortlist_v = int(os.getenv("FLAN_ML5_MTP_DRAFT_SHORTLIST_V", "0"))
        shortlist_file = os.getenv("FLAN_ML5_MTP_DRAFT_SHORTLIST_FILE", "").strip()
        if shortlist_v <= 0 and not shortlist_file:
            return
        lm_head = self.lm_head
        weight = getattr(lm_head, "weight", None)
        if weight is None or getattr(lm_head, "bias", None) is not None:
            logger.warning_once(
                "FLAN MTP draft shortlist skipped: lm_head lacks plain weight or has bias."
            )
            return

        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            build_draft_shortlist_ids,
        )

        vocab_size = self.logits_processor.org_vocab_size
        mode = os.getenv("FLAN_ML5_MTP_DRAFT_SHORTLIST_MODE", "latin").strip().lower()
        model_path: str | None = None
        for attr in ("tokenizer", "model"):
            cand = getattr(vllm_config.model_config, attr, None)
            if isinstance(cand, str) and os.path.isfile(os.path.join(cand, "tekken.json")):
                model_path = cand
                break
        if mode == "latin" and model_path is None and not shortlist_file:
            logger.info_once(
                "FLAN MTP draft shortlist: tekken.json not found; falling back to prefix mode."
            )
            mode = "prefix"

        ids_list = build_draft_shortlist_ids(
            vocab_size=vocab_size,
            shortlist_v=shortlist_v,
            model_path=model_path,
            mode=mode,
            shortlist_file=shortlist_file or None,
        )
        tp_size = lm_head.tp_size
        tp_rank = lm_head.tp_rank
        usable = (len(ids_list) // tp_size) * tp_size
        if usable <= 0:
            return
        ids_list = ids_list[:usable]
        v_local = usable // tp_size
        hidden_size = weight.shape[1]
        device = weight.device
        dtype = weight.dtype
        vocab_start = lm_head.shard_indices.org_vocab_start_index
        vocab_end = lm_head.shard_indices.org_vocab_end_index

        ids_all = torch.tensor(ids_list, dtype=torch.int64, device=device)
        local_weight = torch.empty((v_local, hidden_size), dtype=dtype, device=device)
        chunk_rows = 4096
        for dst_r in range(tp_size):
            dst_ids = ids_all[dst_r * v_local : (dst_r + 1) * v_local]
            for c0 in range(0, v_local, chunk_rows):
                c1 = min(c0 + chunk_rows, v_local)
                sub_ids = dst_ids[c0:c1]
                buf = torch.zeros(
                    (c1 - c0, hidden_size), dtype=dtype, device=device
                )
                owned = (sub_ids >= vocab_start) & (sub_ids < vocab_end)
                if owned.any():
                    buf[owned] = weight[sub_ids[owned] - vocab_start]
                if tp_size > 1:
                    buf = tensor_model_parallel_all_reduce(buf)
                if tp_rank == dst_r:
                    local_weight[c0:c1].copy_(buf)

        self._flan_shortlist_ids = ids_all[
            tp_rank * v_local : (tp_rank + 1) * v_local
        ].contiguous()
        self._flan_shortlist_v_valid = v_local
        self._flan_shortlist_tp_size = tp_size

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
            )
        else:
            self._flan_shortlist_weight = local_weight.contiguous()
            self._flan_shortlist_w_mxfp8 = None
            vram_mib = (
                self._flan_shortlist_weight.numel() * self._flan_shortlist_weight.element_size()
                + self._flan_shortlist_ids.numel() * 8
            ) / (1024 * 1024)
            logger.info(
                "FLAN MTP draft shortlist enabled: mode=%s V=%d (v_local=%d, %s, %.1f MiB/rank).",
                "file" if shortlist_file else mode,
                usable,
                v_local,
                str(dtype),
                vram_mib,
            )

    def _reduce_local_argmax(
        self,
        local_max_vals: torch.Tensor,
        global_indices: torch.Tensor,
        tp_size: int,
    ) -> torch.Tensor:
        global_indices = global_indices.to(torch.int64)
        if tp_size == 1:
            return global_indices
        local_pair = torch.stack(
            [local_max_vals.float(), global_indices.float()], dim=-1
        )
        gathered = tensor_model_parallel_all_gather(local_pair, dim=-1)
        gathered = gathered.view(local_max_vals.shape[0], tp_size, 2)
        max_rank_idx = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
        return (
            gathered[:, :, 1]
            .gather(dim=-1, index=max_rank_idx)
            .squeeze(-1)
            .to(torch.int64)
        )

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        lp = self.logits_processor
        if lp.scale <= 0.0 or (lp.soft_cap is not None and lp.soft_cap <= 0.0):
            return lp.get_top_tokens(self.lm_head, hidden_states)

        if self._flan_shortlist_ids is not None:
            if self._flan_shortlist_w_mxfp8 is not None:
                x_2d = hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous()
                m = x_2d.shape[0]
                if m == 0:
                    return torch.empty(0, dtype=torch.int64, device=hidden_states.device)
                if m == 1 and x_2d.dtype == torch.bfloat16:
                    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                        _get_fitq_ext,
                    )

                    logits = _get_fitq_ext().mxfp8_gemv_sm120(
                        x_2d,
                        self._flan_shortlist_w_mxfp8_u8,
                        self._flan_shortlist_s_linear,
                        None,
                    )
                elif m <= 32 and x_2d.dtype == torch.bfloat16 and (self._flan_shortlist_w_mxfp8_u8.shape[0] & 15) == 0:
                    from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                        _get_mxfp8_smallm_ext,
                    )

                    logits = torch.empty(
                        (m, self._flan_shortlist_w_mxfp8_u8.shape[0]),
                        dtype=torch.bfloat16,
                        device=x_2d.device,
                    )
                    _get_mxfp8_smallm_ext().mxfp8_w8a16_tc_sm120(
                        x_2d,
                        self._flan_shortlist_w_mxfp8_u8,
                        self._flan_shortlist_s_linear,
                        logits,
                        None,
                    )
                else:
                    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                        mxfp8_e4m3_quantize,
                    )
                    from vllm.utils import flashinfer as vllm_flashinfer

                    x_q, x_s = mxfp8_e4m3_quantize(x_2d, is_sf_swizzled_layout=True)
                    logits = vllm_flashinfer.mm_mxfp8(
                        x_q,
                        self._flan_shortlist_w_mxfp8.t(),
                        x_s,
                        self._flan_shortlist_s_swizzled,
                        out_dtype=x_2d.dtype,
                        backend="cutlass",
                    )
                if logits.shape[-1] != self._flan_shortlist_v_valid:
                    logits = logits[:, : self._flan_shortlist_v_valid]
            else:
                assert self._flan_shortlist_weight is not None
                logits = F.linear(hidden_states, self._flan_shortlist_weight)

            local_max_vals, local_max_pos = logits.max(dim=-1)
            global_indices = self._flan_shortlist_ids[local_max_pos]
            return self._reduce_local_argmax(
                local_max_vals, global_indices, self._flan_shortlist_tp_size
            )

        # Mode A: full 262K vocab local argmax (zero extra VRAM, skips monotone soft_cap/scale)
        bias = getattr(self.lm_head, "bias", None)
        logits = lp._apply_head(self.lm_head, hidden_states, bias)
        lp._mask_outside_vocab(logits, self.lm_head)
        local_max_vals, local_max_indices = logits.max(dim=-1)
        global_indices = (
            local_max_indices + self.lm_head.shard_indices.org_vocab_start_index
        )
        return self._reduce_local_argmax(
            local_max_vals, global_indices, self.lm_head.tp_size
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)""",
        marker="def post_share_weights(self, vllm_config: VllmConfig) -> None:",
        desc="mtp: add post_share_weights + get_top_tokens (local argmax + shortlist)",
    )

    # =========================================================================
    # 5. routed_moe_overlap.py: FLAN_ML5_MOE_OVERLAP_MAX_TOKENS gate (default 32)
    # =========================================================================
    overlap_py = ml5_dir / "routed_moe_overlap.py"

    apply_hunk(
        overlap_py,
        old="""            use_side_prologue = not (
                isinstance(self.runner._quant_method, _FLAN_FITQ_EXPERTS)
                and os.getenv("FLAN_ML5_MOE_OVERLAP_MAIN_PROLOGUE", "0") == "1"
            )
            self._launch(
                shortcut,
                use_side_prologue,
                num_tokens <= self.policy.side_all_reduce_max_tokens,
            )""",
        new="""            max_overlap = int(os.getenv("FLAN_ML5_MOE_OVERLAP_MAX_TOKENS", "32"))
            if (
                isinstance(self.runner._quant_method, _FLAN_FITQ_EXPERTS)
                and num_tokens > max_overlap
            ):
                self._launch(shortcut, False, False)
                return
            use_side_prologue = not (
                isinstance(self.runner._quant_method, _FLAN_FITQ_EXPERTS)
                and os.getenv("FLAN_ML5_MOE_OVERLAP_MAIN_PROLOGUE", "0") == "1"
            )
            self._launch(
                shortcut,
                use_side_prologue,
                num_tokens <= self.policy.side_all_reduce_max_tokens,
            )""",
        marker='max_overlap = int(os.getenv("FLAN_ML5_MOE_OVERLAP_MAX_TOKENS", "32"))',
        desc="routed_moe_overlap: gate FULL graph overlap on FLAN_ML5_MOE_OVERLAP_MAX_TOKENS in fork()",
    )

    apply_hunk(
        overlap_py,
        old="""        if (
            isinstance(self.runner._quant_method, _FLAN_FITQ_EXPERTS)
            and not torch.cuda.is_current_stream_capturing()
            and shortcut.shape[0] > 128
        ):
            assert not side_prologue and not side_epilogue
            self.pending = self.runner(routed_input, router_logits)
            self.join_event.record(current_stream())
            return""",
        new="""        _max_overlap = int(os.getenv("FLAN_ML5_MOE_OVERLAP_MAX_TOKENS", "32"))
        if (
            isinstance(self.runner._quant_method, _FLAN_FITQ_EXPERTS)
            and (
                (not torch.cuda.is_current_stream_capturing() and shortcut.shape[0] > 128)
                or (_captures_whole_forward() and shortcut.shape[0] > _max_overlap)
            )
        ):
            assert not side_prologue and not side_epilogue
            self.pending = self.runner(routed_input, router_logits)
            self.join_event.record(current_stream())
            return""",
        marker="_captures_whole_forward() and shortcut.shape[0] > _max_overlap",
        desc="routed_moe_overlap: single-stream fallback in _launch() when num_tokens > FLAN_ML5_MOE_OVERLAP_MAX_TOKENS",
    )

    # =========================================================================
    # 6. Wire Wave B2 SM120 CUDA kernels into flan_ml5_1m.py, moe.py, wide_residual.py:
    #    - mxfp8_smallm_sm120 (W8A16 lossless TC for 2 <= M <= 32; M=1 stays mxfp8_gemv_sm120 v2)
    #    - fitq2_ml5_prefill_tc (zero-materialization grouped TC prefill for M > 128)
    #    - fp32_gate_gemv_sm120 (exact FP32 router GEMV for M <= 16)
    # =========================================================================
    apply_hunk(
        flan_py,
        old="""_FITQ_EXT = None
_FITQ2_EXT = None""",
        new="""_FITQ_EXT = None
_FITQ2_EXT = None
_PREFILL_TC_EXT = None
_MXFP8_SMALLM_EXT = None""",
        marker="_MXFP8_SMALLM_EXT = None",
        desc="flan_ml5_1m: declare Wave B2 CUDA extension singletons",
    )

    apply_hunk(
        flan_py,
        old="""def _get_fitq2_ext():
    global _FITQ2_EXT
    if _FITQ2_EXT is None:
        from vllm.models.mistral.mistral_large5.nvidia import _flan_fitq2_ml5_C
        _FITQ2_EXT = _flan_fitq2_ml5_C
    return _FITQ2_EXT


_USE_FAST_MXFP8_GEMV = os.environ.get("FLAN_ML5_FAST_MXFP8_GEMV", "1") == "1"
_FAST_MXFP8_MAX_M = int(os.environ.get("FLAN_ML5_FAST_MXFP8_MAX_M", "4"))


@torch.library.custom_op("vllm::flan_mxfp8_linear", mutates_args=())
def flan_mxfp8_linear_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_swizzled: torch.Tensor,
    weight_scale_linear: torch.Tensor,
    bias: torch.Tensor | None,
    n_out: int,
) -> torch.Tensor:
    padded_n, k = weight.shape
    x_2d = x.reshape(-1, k)
    m = x_2d.shape[0]
    if _USE_FAST_MXFP8_GEMV and x.dtype == torch.bfloat16 and 0 < m <= _FAST_MXFP8_MAX_M and (k & 15) == 0:
        ext = _get_fitq_ext()
        out = ext.mxfp8_gemv_sm120(
            x_2d.contiguous(),
            weight.view(torch.uint8),
            weight_scale_linear,
            bias if (bias is not None and padded_n == n_out) else None,
        )
        if padded_n != n_out:
            out = out[:, :n_out].contiguous()
            if bias is not None:
                out = out + bias
        return out.view(*x.shape[:-1], n_out)""",
        new="""def _get_fitq2_ext():
    global _FITQ2_EXT
    if _FITQ2_EXT is None:
        from vllm.models.mistral.mistral_large5.nvidia import _flan_fitq2_ml5_C
        _FITQ2_EXT = _flan_fitq2_ml5_C
    return _FITQ2_EXT


def _get_prefill_tc_ext():
    global _PREFILL_TC_EXT
    if _PREFILL_TC_EXT is None:
        from vllm.models.mistral.mistral_large5.nvidia import _flan_fitq2_prefill_tc_C
        _PREFILL_TC_EXT = _flan_fitq2_prefill_tc_C
    return _PREFILL_TC_EXT


def _get_mxfp8_smallm_ext():
    global _MXFP8_SMALLM_EXT
    if _MXFP8_SMALLM_EXT is None:
        from vllm.models.mistral.mistral_large5.nvidia import _flan_mxfp8_smallm_C
        _MXFP8_SMALLM_EXT = _flan_mxfp8_smallm_C
    return _MXFP8_SMALLM_EXT


_USE_FAST_MXFP8_GEMV = os.environ.get("FLAN_ML5_FAST_MXFP8_GEMV", "1") == "1"
_FAST_MXFP8_MAX_M = int(os.environ.get("FLAN_ML5_FAST_MXFP8_MAX_M", "32"))
_USE_MXFP8_TC = os.environ.get("FLAN_ML5_MXFP8_TC", "1") == "1"
_MXFP8_TC_MODE = os.environ.get("FLAN_ML5_MXFP8_TC_MODE", "w8a16").strip().lower()
_USE_FITQ2_PREFILL_TC = os.environ.get("FLAN_ML5_FITQ2_PREFILL_TC", "1") == "1"
_USE_FAST_FP32_GATE = os.environ.get("FLAN_ML5_FAST_FP32_GATE", "1") == "1"
_FAST_FP32_GATE_MAX_M = int(os.environ.get("FLAN_ML5_FAST_FP32_GATE_MAX_M", "16"))


@torch.library.custom_op("vllm::flan_fp32_gate_linear", mutates_args=())
def flan_fp32_gate_linear_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    k = weight.shape[1]
    x_2d = x.reshape(-1, k).contiguous()
    out = _get_fitq2_ext().fp32_gate_gemv_sm120(x_2d, weight, bias)
    return out.view(*x.shape[:-1], weight.shape[0])


@flan_fp32_gate_linear_op.register_fake
def _flan_fp32_gate_linear_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return torch.empty((*x.shape[:-1], weight.shape[0]), dtype=torch.float32, device=x.device)


def flan_call_fp32_gate(gate: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    if (
        _USE_FAST_FP32_GATE
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float32)
        and hasattr(gate, "weight")
        and gate.weight.dtype == torch.float32
        and (gate.weight.shape[1] & 3) == 0
    ):
        m = x.numel() // gate.weight.shape[1] if gate.weight.shape[1] > 0 else 0
        if 0 < m <= _FAST_FP32_GATE_MAX_M:
            return torch.ops.vllm.flan_fp32_gate_linear(
                x, gate.weight, getattr(gate, "bias", None)
            )
    logits, _ = gate(x)
    return logits


@torch.library.custom_op("vllm::flan_mxfp8_linear", mutates_args=())
def flan_mxfp8_linear_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_swizzled: torch.Tensor,
    weight_scale_linear: torch.Tensor,
    bias: torch.Tensor | None,
    n_out: int,
) -> torch.Tensor:
    padded_n, k = weight.shape
    x_2d = x.reshape(-1, k)
    m = x_2d.shape[0]
    if _USE_FAST_MXFP8_GEMV and x.dtype == torch.bfloat16 and 0 < m <= _FAST_MXFP8_MAX_M and (k & 31) == 0:
        b_arg = bias if (bias is not None and padded_n == n_out) else None
        if _USE_MXFP8_TC and m >= 2 and (padded_n & 15) == 0:
            tc_ext = _get_mxfp8_smallm_ext()
            out = torch.empty((m, padded_n), dtype=torch.bfloat16, device=x.device)
            if _MXFP8_TC_MODE == "w8a8":
                tc_ext.mxfp8_w8a8_tc_sm120(
                    x_2d.contiguous(), weight.view(torch.uint8), weight_scale_linear, out, b_arg
                )
            else:
                tc_ext.mxfp8_w8a16_tc_sm120(
                    x_2d.contiguous(), weight.view(torch.uint8), weight_scale_linear, out, b_arg
                )
        elif m <= 16:
            ext = _get_fitq_ext()
            out = ext.mxfp8_gemv_sm120(
                x_2d.contiguous(),
                weight.view(torch.uint8),
                weight_scale_linear,
                b_arg,
            )
        else:
            out = None
        if out is not None:
            if padded_n != n_out:
                out = out[:, :n_out].contiguous()
                if bias is not None:
                    out = out + bias
            return out.view(*x.shape[:-1], n_out)""",
        marker="def _get_mxfp8_smallm_ext():",
        desc="flan_ml5_1m: wire mxfp8_w8a16_tc_sm120 (M=2..32) + fp32_gate_gemv_sm120 (M<=16)",
    )

    apply_hunk(
        flan_py,
        old="""                self.clamp_scale,
                out,
                self.w2_k_splits_override,
            )
            return out
        chunk = 2048
        for start in range(0, m_total, chunk):
            end = min(start + chunk, m_total)
            self._apply_prefill_triton(
                ext,
                layer,
                x_c[start:end],
                ids_c[start:end],
                wts_c[start:end],
                out[start:end],
            )
        return out""",
        new="""                self.clamp_scale,
                out,
                self.w2_k_splits_override,
            )
            return out
        chunk = 2048
        if _USE_FITQ2_PREFILL_TC:
            ptc = _get_prefill_tc_ext()
            for start in range(0, m_total, chunk):
                end = min(start + chunk, m_total)
                ptc.fitq2_ml5_prefill_tc_forward(
                    x_c[start:end],
                    ids_c[start:end],
                    wts_c[start:end],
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
                    out[start:end],
                )
            return out
        for start in range(0, m_total, chunk):
            end = min(start + chunk, m_total)
            self._apply_prefill_triton(
                ext,
                layer,
                x_c[start:end],
                ids_c[start:end],
                wts_c[start:end],
                out[start:end],
            )
        return out""",
        marker="ptc.fitq2_ml5_prefill_tc_forward(",
        desc="flan_ml5_1m: dispatch M > 128 FITQ2 prefill to zero-materialization SM120 TC kernel",
    )

    # Wire fp32_gate_gemv_sm120 into MistralLatentMoE (moe.py)
    moe_py = ml5_dir / "moe.py"
    apply_hunk(
        moe_py,
        old="""    def routed_prologue(
        self,
        shortcut: torch.Tensor,
        quantized: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        \"\"\"Compute `(routed_input, router_logits)` from the normed shortcut.\"\"\"
        router_logits, _ = self.gate(shortcut)""",
        new="""    def routed_prologue(
        self,
        shortcut: torch.Tensor,
        quantized: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        \"\"\"Compute `(routed_input, router_logits)` from the normed shortcut.\"\"\"
        from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
            flan_call_fp32_gate,
        )
        router_logits = flan_call_fp32_gate(self.gate, shortcut)""",
        marker="router_logits = flan_call_fp32_gate(self.gate, shortcut)",
        desc="moe: wire fp32_gate_gemv_sm120 into MistralLatentMoE.routed_prologue",
    )

    apply_hunk(
        moe_py,
        old="""        else:
            router_logits, _ = self.gate(router_input)
            routed_input, _ = self.routed_expert_down_proj(down_proj_input)""",
        new="""        else:
            from vllm.models.mistral.mistral_large5.nvidia.flan_ml5_1m import (
                flan_call_fp32_gate,
            )
            router_logits = flan_call_fp32_gate(self.gate, router_input)
            routed_input, _ = self.routed_expert_down_proj(down_proj_input)""",
        marker="router_logits = flan_call_fp32_gate(self.gate, router_input)",
        desc="moe: wire fp32_gate_gemv_sm120 into MistralLatentMoE.forward",
    )

    # Bump wide_residual.py default FLAN_ML5_FAST_MXFP8_MAX_M from 8 to 32
    wr_py = ml5_dir / "wide_residual.py"
    apply_hunk(
        wr_py,
        old='int(_os.environ.get("FLAN_ML5_FAST_MXFP8_MAX_M", "8"))',
        new='int(_os.environ.get("FLAN_ML5_FAST_MXFP8_MAX_M", "32"))',
        marker='int(_os.environ.get("FLAN_ML5_FAST_MXFP8_MAX_M", "32"))',
        desc="wide_residual: bump default FLAN_ML5_FAST_MXFP8_MAX_M to 32 for SM120 W8A16 TC",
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
