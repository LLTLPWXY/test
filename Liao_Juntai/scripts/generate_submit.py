"""
按提交模板格式生成三任务 JSONL 提交文件
"""
import os, sys, json, logging
import torch, torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.paths import PROJECT_ROOT, resolve_path
from src.data.dataset import load_jsonl, ID2LABEL, EMOTION_KEYS
from scripts.distill import StudentModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)

DATA_DIR = resolve_path("release_data")
MODEL_DIR = resolve_path("outputs/student_model")
OUTPUT_DIR = resolve_path("result")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(path):
    from transformers import AutoTokenizer
    model = StudentModel.from_pretrained(path).to(DEVICE)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(path)
    return model, tokenizer


@torch.no_grad()
def predict_texts(model, tokenizer, texts, ids, max_length=192):
    """批量预测"""
    results = []
    # 逐条处理保证 id 对应
    for i, (text, sid) in enumerate(zip(texts, ids)):
        enc = tokenizer(text, max_length=max_length, padding="max_length",
                        truncation=True, return_tensors="pt")
        input_ids = enc["input_ids"].to(DEVICE)
        attention_mask = enc["attention_mask"].to(DEVICE)
        out = model(input_ids, attention_mask)

        label = ID2LABEL[int(torch.argmax(out["sentiment_logits"], dim=-1)[0].item())]
        point = float(out["sentiment_point"][0].item())
        emotion_probs = F.softmax(out["emotion_logits"], dim=-1)[0].cpu().numpy()

        # 确保 7 维和为 1
        emotion_probs = emotion_probs / emotion_probs.sum()

        results.append({
            "id": int(sid),
            "sentiment": {"label": label, "point": round(point, 4)},
            "emotion": {k: round(float(emotion_probs[j]), 6) for j, k in enumerate(EMOTION_KEYS)},
        })

    results.sort(key=lambda x: x["id"])
    return results


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    logger.info(f"设备: {DEVICE}")

    # 加载模型
    model, tokenizer = load_model(MODEL_DIR)
    logger.info("模型加载完成")

    # ====== Task 1: 单语言情感分类 ======
    logger.info("=" * 50)
    logger.info("子任务一：单语言情感分类")

    zh_test = load_jsonl(os.path.join(DATA_DIR, "task1", "zh_test_public.jsonl"))
    zh_texts = [d["text"] for d in zh_test]
    zh_ids = [d["id"] for d in zh_test]
    logger.info(f"  中文测试集: {len(zh_test)} 条")
    zh_results = predict_texts(model, tokenizer, zh_texts, zh_ids)

    # 保存为 JSONL（每行一个 JSON）
    with open(os.path.join(OUTPUT_DIR, "task1_pred.jsonl"), "w", encoding="utf-8") as f:
        for r in zh_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    logger.info(f"  task1_pred.jsonl ({len(zh_results)} 条)")

    # ====== Task 2: 跨语言零样本迁移 ======
    logger.info("=" * 50)
    logger.info("子任务二：跨语言零样本迁移")

    # ZH→EN: 英文测试集
    en_test = load_jsonl(os.path.join(DATA_DIR, "task2", "test_en_public.jsonl"))
    en_texts = [d["text"] for d in en_test]
    en_ids = [d["id"] for d in en_test]
    logger.info(f"  ZH→EN 英文测试集: {len(en_test)} 条")
    zh2en_results = predict_texts(model, tokenizer, en_texts, en_ids)
    with open(os.path.join(OUTPUT_DIR, "task2_zh2en_pred.jsonl"), "w", encoding="utf-8") as f:
        for r in zh2en_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    logger.info(f"  task2_zh2en_pred.jsonl ({len(zh2en_results)} 条)")

    # EN→ZH: 中文测试集
    zh_test2 = load_jsonl(os.path.join(DATA_DIR, "task2", "test_zh_public.jsonl"))
    zh2_texts = [d["text"] for d in zh_test2]
    zh2_ids = [d["id"] for d in zh_test2]
    logger.info(f"  EN→ZH 中文测试集: {len(zh_test2)} 条")
    en2zh_results = predict_texts(model, tokenizer, zh2_texts, zh2_ids)
    with open(os.path.join(OUTPUT_DIR, "task2_en2zh_pred.jsonl"), "w", encoding="utf-8") as f:
        for r in en2zh_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    logger.info(f"  task2_en2zh_pred.jsonl ({len(en2zh_results)} 条)")

    # ====== Task 3: 平行文本一致性 ======
    logger.info("=" * 50)
    logger.info("子任务三：平行文本一致性")

    pairs = load_jsonl(os.path.join(DATA_DIR, "task3", "test_pairs_public.jsonl"))
    logger.info(f"  平行句对: {len(pairs)} 对")

    task3_results = []
    for item in tqdm(pairs, desc="Task3 Predict"):
        row = {"id": item["id"]}
        for lang in ["zh", "en"]:
            text = item[lang]["text"]
            enc = tokenizer(text, max_length=192, padding="max_length",
                            truncation=True, return_tensors="pt")
            out = model(enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE))
            label = ID2LABEL[int(torch.argmax(out["sentiment_logits"], dim=-1)[0].item())]
            emot = F.softmax(out["emotion_logits"], dim=-1)[0].detach().cpu().numpy()
            emot = emot / emot.sum()
            row[lang] = {
                "sentiment": {"label": label},
                "emotion": {k: round(float(emot[j]), 6) for j, k in enumerate(EMOTION_KEYS)},
            }
        task3_results.append(row)

    task3_results.sort(key=lambda x: x["id"])
    with open(os.path.join(OUTPUT_DIR, "task3_pred.jsonl"), "w", encoding="utf-8") as f:
        for r in task3_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    logger.info(f"  task3_pred.jsonl ({len(task3_results)} 条)")

    # ====== 验证格式 ======
    logger.info("=" * 50)
    logger.info("格式验证")

    # 检查每个文件
    files = {
        "task1_pred.jsonl": ["id", "sentiment", "emotion"],
        "task2_zh2en_pred.jsonl": ["id", "sentiment", "emotion"],
        "task2_en2zh_pred.jsonl": ["id", "sentiment", "emotion"],
        "task3_pred.jsonl": ["id", "zh", "en"],
    }

    for fname, keys in files.items():
        path = os.path.join(OUTPUT_DIR, fname)
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        logger.info(f"  {fname}: {len(lines)} 行")

        # 检查第一行格式
        first = json.loads(lines[0])
        for k in keys:
            assert k in first, f"{fname} 缺少字段: {k}"

        # Task3 特殊检查
        if fname == "task3_pred.jsonl":
            assert "sentiment" in first["zh"], "task3 缺少 zh.sentiment"
            assert "sentiment" in first["en"], "task3 缺少 en.sentiment"

        # emotion 校验
        if fname != "task3_pred.jsonl":
            emot = first["emotion"]
            assert len(emot) == 7, f"emotion 应为 7 维"
            total = sum(emot.values())
            assert abs(total - 1.0) < 0.01, f"emotion 和应为 1，实际 {total}"

        # sentiment.label 校验
        if fname != "task3_pred.jsonl":
            assert first["sentiment"]["label"] in ["positive", "neutral", "negative"]

    logger.info("  全部格式验证通过 ✓")
    logger.info(f"\n提交文件已生成至: {OUTPUT_DIR}")
    logger.info("文件列表:")
    for f in ["task1_pred.jsonl", "task2_zh2en_pred.jsonl", "task2_en2zh_pred.jsonl", "task3_pred.jsonl"]:
        size = os.path.getsize(os.path.join(OUTPUT_DIR, f))
        logger.info(f"  {f} ({size:,} bytes)")


if __name__ == "__main__":
    main()
