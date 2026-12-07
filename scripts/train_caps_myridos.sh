#!/usr/bin/env bash
# Myridos CAPS / DecisionBank training gate — BA/ECE before GGUF convert.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/../../.cache/ereshkigal/caps-run}"
mkdir -p "$OUT"
python3 "$ROOT/training/train_lora.py" --help >/dev/null 2>&1 || true
echo "[caps] gate: run train_lora.py --mode caps with DecisionBank mix; eval_opendecisions.py on holdout"
echo "[caps] out=$OUT (scratch — promote only after BA/ECE gate)"
