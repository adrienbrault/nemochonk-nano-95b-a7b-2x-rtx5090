#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Download the pinned FITQ 2.0 3.15 bpw checkpoint, Mistral params metadata, and
# BreadChonk v3 rsLoRA adapter, then export the self-contained TP=2 serving directory
# (BF16 trunk + merged BreadChonk v3 + pre-packed TP2 fitq2-shards/).
#
# Set RAW_FITQ2_DIR, RAW_META_DIR, RAW_LORA_DIR and MODEL_DIR in scripts/host.env first.

set -euo pipefail

export DO_NOT_TRACK=1
export HF_HUB_DISABLE_TELEMETRY=1

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

FITQ2_REPO="abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw"
FITQ2_REV="5635400964cc8f278d1d2ea9c03d441e66a5d241"

META_REPO="mistralai/NemoChonk-Nano-95B-A7B-Preview"
META_REV="001e8a39c5a0559a4da5683056bcc5547f0a2a18"

LORA_REPO="chleba/breadchonk-nano-95b-lora"
LORA_REV="65b79484bf5e30dfce7974b56f739c64711433ff"

RAW_FITQ2_DIR=${RAW_FITQ2_DIR:-$HOME/models/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw}
RAW_META_DIR=${RAW_META_DIR:-$HOME/models/NemoChonk-Nano-95B-A7B-Preview-meta}
RAW_LORA_DIR=${RAW_LORA_DIR:-$HOME/models/breadchonk-nano-95b-lora}
MODEL_DIR=${MODEL_DIR:-$HOME/models/nemochonk-nano-fitq2-breadchonk}

mkdir -p "$RAW_FITQ2_DIR" "$RAW_META_DIR" "$RAW_LORA_DIR" "$MODEL_DIR"

echo "Downloading $FITQ2_REPO @ $FITQ2_REV -> $RAW_FITQ2_DIR" >&2
hf download "$FITQ2_REPO" --revision "$FITQ2_REV" --local-dir "$RAW_FITQ2_DIR"

echo "Downloading params.json and tekken.json from $META_REPO @ $META_REV -> $RAW_META_DIR" >&2
hf download "$META_REPO" params.json tekken.json --revision "$META_REV" --local-dir "$RAW_META_DIR"

echo "Downloading $LORA_REPO @ $LORA_REV -> $RAW_LORA_DIR" >&2
hf download "$LORA_REPO" --revision "$LORA_REV" --local-dir "$RAW_LORA_DIR"

if [[ ${FETCH_ONLY:-0} == 1 ]]; then
  echo "FETCH_ONLY=1 set; skipping export. Run tools/export_ml5_fitq2.py to build $MODEL_DIR." >&2
  exit 0
fi

echo "Exporting merged BF16 trunk + TP=2 FITQ 2.0 shards -> $MODEL_DIR" >&2
python3 "$REPO_ROOT/tools/export_ml5_fitq2.py" \
  --fitq2-dir "$RAW_FITQ2_DIR" \
  --meta-dir "$RAW_META_DIR" \
  --lora-dir "$RAW_LORA_DIR" \
  --out-dir "$MODEL_DIR"
