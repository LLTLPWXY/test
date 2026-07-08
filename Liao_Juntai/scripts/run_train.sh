#!/bin/bash
# BCCL-CSA 2026 训练脚本
# 用法: bash scripts/run_train.sh

set -e

# 项目根目录
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

# 数据目录
DATA_DIR="${PROJECT_DIR}/release_data"
OUTPUT_DIR="${PROJECT_DIR}/outputs"

echo "============================================"
echo "  BCCL-CSA 2026 模型训练"
echo "============================================"
echo "  项目目录: ${PROJECT_DIR}"
echo "  数据目录: ${DATA_DIR}"
echo "  输出目录: ${OUTPUT_DIR}"
echo "============================================"

# ========== 可选模型配置 ==========
# 1. Qwen2.5-7B (推荐, 需要 ~6GB VRAM with 4-bit QLoRA)
MODEL_NAME="Qwen/Qwen2.5-7B"
LORA_R=16
BATCH_SIZE=8

# 2. Qwen2.5-3B (更轻量, ~3GB VRAM)
# MODEL_NAME="Qwen/Qwen2.5-3B"
# LORA_R=16
# BATCH_SIZE=12

# 3. Qwen2.5-1.5B (快速实验, ~2GB VRAM)
# MODEL_NAME="Qwen/Qwen2.5-1.5B"
# LORA_R=8
# BATCH_SIZE=16

echo ""
echo "模型: ${MODEL_NAME}"
echo "Batch Size: ${BATCH_SIZE}"
echo ""

# 运行训练
python3 -u src/train.py \
    --data_dir "${DATA_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --model_name "${MODEL_NAME}" \
    --lora_r ${LORA_R} \
    --lora_alpha $((LORA_R * 2)) \
    --lora_dropout 0.1 \
    --batch_size ${BATCH_SIZE} \
    --eval_batch_size 16 \
    --epochs 10 \
    --lr 2e-4 \
    --warmup_ratio 0.1 \
    --weight_decay 0.01 \
    --max_length 256 \
    --gradient_accumulation_steps 2 \
    --max_grad_norm 1.0 \
    --alpha_sentiment 1.0 \
    --beta_point 0.5 \
    --gamma_emotion 1.0 \
    --seed 42 \
    --save_steps 500 \
    --eval_steps 200 \
    --logging_steps 50 \
    --early_stopping_patience 5

echo ""
echo "训练完成!"
