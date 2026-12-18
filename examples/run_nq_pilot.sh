#!/usr/bin/env bash
# Preliminary NQ short-table LoRA pilot (re-run).
# Requires one free CUDA GPU and the Qwen3-Embedding-0.6B weights.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT_DIR="${OUT_DIR:-$ROOT/outputs/nq_pilot_rerun}"
MODEL="${MODEL:-Qwen/Qwen3-Embedding-0.6B}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"

echo "[info] preliminary pilot only — not a final recipe"
echo "[info] GPU=$GPU model=$MODEL out=$OUT_DIR"

CUDA_VISIBLE_DEVICES="$GPU" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 \
  python scripts/train_pilot.py \
    --data "$ROOT/data/nq_binding_pilot.json" \
    --output "$OUT_DIR" \
    --model "$MODEL" \
    "$@"
