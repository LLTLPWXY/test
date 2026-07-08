"""
管道测试脚本
验证数据加载、评分指标、模型构建是否正常
在完整训练前检查环境

国内用户请设置:
  export HF_ENDPOINT=https://hf-mirror.com
"""

import os
import sys
import json
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "release_data")


def test_data_loading():
    """测试数据加载"""
    logger.info("=" * 50)
    logger.info("测试 1: 数据加载")
    from src.data.dataset import load_jsonl, analyze_dataset

    zh_train = load_jsonl(os.path.join(DATA_DIR, "task1", "zh_train.jsonl"))
    en_train = load_jsonl(os.path.join(DATA_DIR, "task1", "en_train.jsonl"))
    zh_dev = load_jsonl(os.path.join(DATA_DIR, "task1", "zh_dev.jsonl"))
    en_dev = load_jsonl(os.path.join(DATA_DIR, "task1", "en_dev.jsonl"))
    test_pairs = load_jsonl(os.path.join(DATA_DIR, "task3", "test_pairs_public.jsonl"))

    assert len(zh_train) == 1562, f"中文训练集应为 1562, 实际 {len(zh_train)}"
    assert len(en_train) == 1562, f"英文训练集应为 1562, 实际 {len(en_train)}"
    assert len(zh_dev) == 263, f"中文验证集应为 263, 实际 {len(zh_dev)}"
    assert len(en_dev) == 263, f"英文验证集应为 263, 实际 {len(en_dev)}"
    assert len(test_pairs) == 782, f"配对测试集应为 782, 实际 {len(test_pairs)}"

    logger.info(f"  ✓ 中文训练集: {len(zh_train)} 条")
    logger.info(f"  ✓ 英文训练集: {len(en_train)} 条")
    logger.info(f"  ✓ 中文验证集: {len(zh_dev)} 条")
    logger.info(f"  ✓ 英文验证集: {len(en_dev)} 条")
    logger.info(f"  ✓ 配对测试集: {len(test_pairs)} 条")

    # 检查字段
    sample = zh_train[0]
    required_fields = ["id", "source_book", "text", "sentiment", "emotion"]
    for field in required_fields:
        assert field in sample, f"缺少字段: {field}"
    assert "label" in sample["sentiment"]
    assert "point" in sample["sentiment"]
    emotion_keys = ["angry", "disgusted", "fearful", "happy", "sad", "surprised", "neutral"]
    for key in emotion_keys:
        assert key in sample["emotion"], f"缺少情绪维度: {key}"

    logger.info("  ✓ 所有必需字段完整")

    # 分析
    zh_stats = analyze_dataset(zh_train, "zh_train")
    en_stats = analyze_dataset(en_train, "en_train")
    logger.info(f"  ✓ 中文来源书目: {len(zh_stats['source_books'])} 部")
    logger.info(f"  ✓ 英文来源书目: {len(en_stats['source_books'])} 部")

    return True


def test_metrics():
    """测试评分指标"""
    logger.info("\n" + "=" * 50)
    logger.info("测试 2: 评分指标")
    from src.metrics.metrics import (
        macro_f1, accuracy, emos_score, compute_task1_score,
        label_consistency, correctness_anchor, compute_task3_score,
        mae_point, pearson_corr,
    )
    import numpy as np

    # 模拟数据
    y_true = np.array([0, 1, 2, 0, 1, 2, 1, 1, 2, 0])
    y_pred = np.array([0, 1, 2, 1, 1, 2, 0, 1, 2, 0])

    f1 = macro_f1(y_true, y_pred)
    acc = accuracy(y_true, y_pred)
    logger.info(f"  Macro-F1: {f1:.4f}")
    logger.info(f"  Accuracy: {acc:.4f}")
    assert 0 <= f1 <= 1, "Macro-F1 应在 [0,1]"
    assert 0 <= acc <= 1, "Accuracy 应在 [0,1]"

    # 情绪分布测试
    true_emotions = np.array([
        [0.1, 0.0, 0.1, 0.0, 0.3, 0.0, 0.5],
        [0.0, 0.0, 0.0, 0.6, 0.0, 0.0, 0.4],
    ])
    pred_emotions = np.array([
        [0.15, 0.05, 0.1, 0.0, 0.2, 0.0, 0.5],
        [0.0, 0.0, 0.05, 0.55, 0.0, 0.0, 0.4],
    ])

    emos = emos_score(pred_emotions, true_emotions)
    logger.info(f"  EMOS: {emos['EMOS']:.4f} (VSS={emos['VSS']:.4f}, LMR={emos['LMR']:.4f}, EDR={emos['EDR']:.4f})")
    assert 0 <= emos["EMOS"] <= 1, "EMOS 应在 [0,1]"

    # 综合评分
    task1 = compute_task1_score(y_true, y_pred, pred_emotions, true_emotions)
    logger.info(f"  Task Score: {task1['task_score']:.4f}")
    assert 0 <= task1["task_score"] <= 1, "Task Score 应在 [0,1]"

    # 一致性指标
    zh_pred = np.array([0, 1, 2, 1])
    en_pred = np.array([0, 1, 2, 2])
    lc = label_consistency(zh_pred, en_pred)
    logger.info(f"  LabelConsistency: {lc:.4f}")
    assert 0 <= lc <= 1

    ca = correctness_anchor(zh_pred, en_pred, zh_pred, en_pred)
    logger.info(f"  CorrectnessAnchor: {ca:.4f}")
    assert 0 <= ca <= 1

    logger.info("  ✓ 所有指标计算正常")
    return True


def test_dataset_and_tokenizer():
    """测试 Dataset 和 Tokenizer"""
    logger.info("\n" + "=" * 50)
    logger.info("测试 3: Dataset 和 Tokenizer")
    from src.data.dataset import (
        load_jsonl, SentimentDataset, MultilingualSentimentDataset,
    )
    from src.model.model import load_tokenizer

    # 尝试加载一个小的 tokenizer
    logger.info("  加载 Tokenizer...")
    try:
        tokenizer = load_tokenizer("Qwen/Qwen2.5-1.5B")
        logger.info("  ✓ Tokenizer 加载成功 (Qwen2.5-1.5B)")
    except Exception as e:
        logger.warning(f"  Qwen2.5 Tokenizer 加载失败: {e}")
        logger.info("  尝试使用 XLM-RoBERTa...")
        try:
            tokenizer = load_tokenizer("xlm-roberta-base")
            logger.info("  ✓ Tokenizer 加载成功 (XLM-RoBERTa)")
        except Exception as e2:
            logger.error(f"  Tokenizer 加载失败: {e2}")
            return False

    # 测试 Dataset
    zh_data = load_jsonl(os.path.join(DATA_DIR, "task1", "zh_train.jsonl"))[:100]
    en_data = load_jsonl(os.path.join(DATA_DIR, "task1", "en_train.jsonl"))[:100]

    zh_dataset = SentimentDataset(zh_data, tokenizer, max_length=128, lang="zh")
    en_dataset = SentimentDataset(en_data, tokenizer, max_length=128, lang="en")
    multi_dataset = MultilingualSentimentDataset(zh_data, en_data, tokenizer, max_length=128)

    logger.info(f"  ✓ 中文 Dataset: {len(zh_dataset)} 条")
    logger.info(f"  ✓ 英文 Dataset: {len(en_dataset)} 条")
    logger.info(f"  ✓ 多语言 Dataset: {len(multi_dataset)} 条")

    # 测试获取样本
    sample = zh_dataset[0]
    assert "input_ids" in sample
    assert "attention_mask" in sample
    assert "sentiment_label" in sample
    assert "sentiment_point" in sample
    assert "emotion" in sample
    logger.info(f"  ✓ 样本 shape: input_ids={sample['input_ids'].shape}")
    logger.info(f"  ✓ 情感标签: {sample['sentiment_label'].item()}")
    logger.info(f"  ✓ 情绪向量 sum: {sample['emotion'].sum().item():.4f}")

    return True


def test_model_creation():
    """测试模型创建（仅结构测试，不加载权重）"""
    logger.info("\n" + "=" * 50)
    logger.info("测试 4: 模型结构验证")
    from src.model.model import SentimentModelConfig

    config = SentimentModelConfig(
        base_model_name="Qwen/Qwen2.5-7B",
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        use_4bit=True,
    )
    logger.info(f"  ✓ 模型配置创建成功")
    logger.info(f"    - 基础模型: {config.base_model_name}")
    logger.info(f"    - LoRA rank: {config.lora_r}")
    logger.info(f"    - 4-bit 量化: {config.use_4bit}")
    logger.info(f"    - 隐藏维度: {config.hidden_size}")
    logger.info(f"    - 损失权重: α={config.alpha_sentiment}, β={config.beta_point}, γ={config.gamma_emotion}")

    return True


def test_inference_format():
    """测试提交格式"""
    logger.info("\n" + "=" * 50)
    logger.info("测试 5: 提交格式验证")
    from src.data.dataset import load_jsonl

    # 验证测试集格式
    zh_test = load_jsonl(os.path.join(DATA_DIR, "task1", "zh_test_public.jsonl"))
    en_test = load_jsonl(os.path.join(DATA_DIR, "task1", "en_test_public.jsonl"))
    pairs = load_jsonl(os.path.join(DATA_DIR, "task3", "test_pairs_public.jsonl"))

    # 检查测试集是否无标签（或只有文本）
    for item in zh_test:
        assert "id" in item
        assert "text" in item
        # 测试集没有 sentiment/emotion 标签

    for item in en_test:
        assert "id" in item
        assert "text" in item

    for item in pairs:
        assert "id" in item
        assert "zh" in item and "text" in item["zh"]
        assert "en" in item and "text" in item["en"]

    logger.info(f"  ✓ 中文测试集: {len(zh_test)} 条 (仅文本)")
    logger.info(f"  ✓ 英文测试集: {len(en_test)} 条 (仅文本)")
    logger.info(f"  ✓ 配对测试集: {len(pairs)} 条 (中英文本对)")
    logger.info(f"  ✓ 提交格式验证通过")

    return True


def main():
    logger.info("=" * 60)
    logger.info("  BCCL-CSA 2026 管道测试")
    logger.info("=" * 60)

    tests = [
        ("数据加载", test_data_loading),
        ("评分指标", test_metrics),
        ("Dataset & Tokenizer", test_dataset_and_tokenizer),
        ("模型结构", test_model_creation),
        ("提交格式", test_inference_format),
    ]

    results = {}
    for name, test_fn in tests:
        try:
            results[name] = test_fn()
        except Exception as e:
            logger.error(f"  ✗ {name} 测试失败: {e}")
            import traceback
            traceback.print_exc()
            results[name] = False

    # 汇总
    logger.info("\n" + "=" * 60)
    logger.info("  测试结果汇总")
    logger.info("=" * 60)
    all_passed = True
    for name, passed in results.items():
        status = "✓ 通过" if passed else "✗ 失败"
        logger.info(f"  {name:30s}: {status}")
        if not passed:
            all_passed = False

    if all_passed:
        logger.info("\n  ✓ 所有测试通过! 可以开始训练。")
    else:
        logger.error("\n  ✗ 部分测试失败，请检查环境配置。")
        sys.exit(1)


if __name__ == "__main__":
    main()
