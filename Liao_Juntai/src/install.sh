#!/usr/bin/env bash
# BCCL-CSA 2026 依赖安装脚本
# 用法: bash src/install.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REQUIREMENTS="${SCRIPT_DIR}/requirements.txt"

echo "============================================"
echo "  BCCL-CSA 2026 环境安装"
echo "============================================"
echo "  项目目录: ${PROJECT_DIR}"
echo "  依赖文件: ${REQUIREMENTS}"
echo "============================================"

# 国内用户可使用 HuggingFace 镜像加速模型下载
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-${PROJECT_DIR}/.hf-cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${PROJECT_DIR}/.hf-cache}"

echo ""
echo "HF_ENDPOINT=${HF_ENDPOINT}"
echo "HF_HOME=${HF_HOME}"
echo ""

if ! command -v python3 &>/dev/null; then
    echo "错误: 未找到 python3，请先安装 Python 3.8+"
    exit 1
fi

PYTHON_VERSION="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "Python 版本: ${PYTHON_VERSION}"

# 检测 CUDA 版本，用于选择 bitsandbytes
CUDA_TAG="$(python3 - <<'PY' 2>/dev/null || echo "cpu"
import torch
if torch.cuda.is_available() and torch.version.cuda:
    print("cu" + torch.version.cuda.replace(".", ""))
else:
    print("cpu")
PY
)"
echo "PyTorch CUDA 标签: ${CUDA_TAG}"

echo ""
echo "[1/4] 升级 pip..."
python3 -m pip install --upgrade pip

echo ""
echo "[2/4] 安装基础依赖（不含 bitsandbytes）..."
python3 -m pip install \
    "torch>=2.0.0" \
    "transformers>=4.40.0" \
    "peft>=0.10.0" \
    "accelerate>=0.27.0" \
    "numpy>=1.24.0" \
    "scikit-learn>=1.3.0" \
    "tqdm>=4.65.0"

echo ""
echo "[3/4] 安装 bitsandbytes（4-bit QLoRA 需要）..."
BNB_OK=0
if [ "${CUDA_TAG}" = "cpu" ]; then
    echo "  警告: 未检测到 CUDA，bitsandbytes 无法使用。"
    echo "  训练时请添加 --no_4bit 参数。"
else
    # 按 CUDA 版本尝试安装兼容的 bitsandbytes
    for BNB_VER in 0.43.1 0.42.0 0.41.3; do
        echo "  尝试安装 bitsandbytes==${BNB_VER} ..."
        if python3 -m pip install "bitsandbytes==${BNB_VER}"; then
            if python3 -c "import bitsandbytes" 2>/dev/null; then
                echo "  ✓ bitsandbytes==${BNB_VER} 安装成功"
                BNB_OK=1
                break
            else
                echo "  ✗ bitsandbytes==${BNB_VER} 已安装但 import 失败，尝试下一版本..."
            fi
        fi
    done

    if [ "${BNB_OK}" -eq 0 ]; then
        echo ""
        echo "  bitsandbytes 自动安装失败，请手动执行:"
        echo "    python3 -m pip install bitsandbytes==0.43.1 --force-reinstall"
        echo ""
        echo "  若仍失败，可跳过 4-bit 量化，训练时加 --no_4bit："
        echo "    python3 src/train.py --model_name Qwen/Qwen2.5-1.5B --no_4bit ..."
    fi
fi

echo ""
echo "[4/4] 验证关键依赖..."
python3 - <<'PY'
import importlib
import sys

packages = [
    ("torch", True),
    ("transformers", True),
    ("peft", True),
    ("accelerate", True),
    ("bitsandbytes", False),  # 可选，失败不阻断
    ("numpy", True),
    ("sklearn", True),
    ("tqdm", True),
]

missing_required = []
bnb_failed = False

for name, required in packages:
    try:
        importlib.import_module(name)
        print(f"  ✓ {name}")
    except Exception as exc:
        print(f"  ✗ {name}: {exc}")
        if name == "bitsandbytes":
            bnb_failed = True
        elif required:
            missing_required.append(name)

if missing_required:
    raise SystemExit(f"以下必需依赖未安装: {', '.join(missing_required)}")

if bnb_failed:
    print("")
    print("  bitsandbytes 不可用，4-bit QLoRA 无法使用。")
    print("  请手动安装: python3 -m pip install bitsandbytes==0.43.1 --force-reinstall")
    print("  或使用全精度训练: python3 src/train.py --no_4bit ...")
    sys.exit(0)

print("")
print("  全部依赖验证通过。")
PY

echo ""
echo "安装完成！可运行以下命令验证环境:"
echo "  python3 scripts/test_pipeline.py"
echo ""
echo "开始训练 (4-bit QLoRA):"
echo "  bash scripts/run_train.sh"
echo ""
echo "显存不足或 bitsandbytes 不可用时:"
echo "  python3 src/train.py --model_name Qwen/Qwen2.5-1.5B --no_4bit --batch_size 8"
