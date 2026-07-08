#!/bin/bash
# BCCL-CSA 2026 推理与提交生成脚本
# 用法: bash scripts/run_inference.sh <model_dir>

set -e

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

DATA_DIR="${PROJECT_DIR}/release_data"
OUTPUT_DIR="${PROJECT_DIR}/submissions"

# 模型目录（第一个参数）
MODEL_DIR="${1:-${PROJECT_DIR}/outputs/best_model}"

if [ ! -d "$MODEL_DIR" ]; then
    echo "错误: 模型目录不存在: $MODEL_DIR"
    echo "用法: bash scripts/run_inference.sh <model_dir>"
    exit 1
fi

# 模型名称（与训练时一致）
MODEL_NAME="Qwen/Qwen2.5-7B"

echo "============================================"
echo "  BCCL-CSA 2026 推理与提交生成"
echo "============================================"
echo "  模型目录: ${MODEL_DIR}"
echo "  数据目录: ${DATA_DIR}"
echo "  输出目录: ${OUTPUT_DIR}"
echo "============================================"

# 运行推理（三个子任务）
python3 -u src/inference.py \
    --data_dir "${DATA_DIR}" \
    --model_dir "${MODEL_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --model_name "${MODEL_NAME}" \
    --batch_size 16 \
    --max_length 256 \
    --tasks "1,2,3"

echo ""
echo "推理完成! 提交文件列表:"
ls -la "${OUTPUT_DIR}"/
echo ""
echo "提交时请将以下文件打包为 submit.zip:"
echo "  - task1_pred.jsonl"
echo "  - task2_en2zh_pred.jsonl"
echo "  - task2_zh2en_pred.jsonl"
echo "  - task3_pred.jsonl"
