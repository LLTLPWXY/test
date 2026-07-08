#!/bin/bash
# BCCL-CSA 2026 验证评估脚本
# 用法: bash scripts/run_evaluate.sh <model_dir>

set -e

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

DATA_DIR="${PROJECT_DIR}/release_data"
MODEL_DIR="${1:-${PROJECT_DIR}/outputs/best_model}"
MODEL_NAME="Qwen/Qwen2.5-7B"

echo "============================================"
echo "  BCCL-CSA 2026 验证评估"
echo "============================================"

python3 -u src/evaluate.py \
    --data_dir "${DATA_DIR}" \
    --model_dir "${MODEL_DIR}" \
    --model_name "${MODEL_NAME}" \
    --batch_size 16 \
    --max_length 256 \
    --lang both \
    --difficulty_analysis
