#!/usr/bin/env bash
# Evaluate the released NQ short-table joint adapter on Spider/BIRD length panels.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT="${OUT:-$ROOT/outputs/length_eval/metrics.json}"
MODEL="${MODEL:-Qwen/Qwen3-Embedding-0.6B}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"

mkdir -p "$(dirname "$OUT")"
CUDA_VISIBLE_DEVICES="$GPU" TOKENIZERS_PARALLELISM=false \
  python scripts/eval_long_pairs.py \
    --data "$ROOT/data/spider_bird_length_pilot.json" \
    --adapter "$ROOT/adapters/nq_small_joint" \
    --output "$OUT" \
    --model "$MODEL" \
    "$@"
