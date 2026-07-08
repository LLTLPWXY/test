# Task3：平行文本一致性评估

对同一 `zh-en` 平行句对预测情感极性与 7 维情绪，优化中英一致性。

## 评分公式（评分细则 §6）

```
Score_Pair = 0.4 × LabelConsistency
           + 0.3 × EMOS_cross
           + 0.3 × CorrectnessAnchor
```

| 指标 | 含义 |
|------|------|
| LabelConsistency | 中英标签预测相同的比例 |
| EMOS_cross | 中英情绪分布的 EMOS 相似度 |
| CorrectnessAnchor | 中英一致且至少一侧预测正确的比例 |

## 方法

- **PairConsistencyModel**：共享 mDeBERTa 编码器 + 三任务头
- **初始化**：Task1 `zh_best` 与 `en_best` 权重平均（**不修改 Task1**）
- **一致性损失**：中英情感 soft-KL + 情绪 cross cosine/KL
- **预测融合**（默认）：`(zh_logits + en_logits)` 与情绪均值，保证 LabelConsistency=1

## 一键运行

```bash
cd task3
python run_all.py
```

## 输出（均在 `task3/outputs/`）

```
task3/outputs/
├── pair_best/              # 最佳模型 checkpoint
├── train_history.json      # 训练曲线
├── dev_metrics.json        # 验证集 Score_Pair
├── predictions/
│   └── task3_pred.jsonl    # 测试集提交
└── submissions/
    └── task3_pred.jsonl    # 提交副本
```

## 其他命令

```bash
# 只预测（无 Task3 模型时回退 Task1 双模型）
python run_all.py --skip_train

# 分步
python train.py
python evaluate.py
python predict.py

# 关闭预测融合（中英独立输出）
python run_all.py --no_fuse
```

## 提交格式

```json
{
  "id": 2,
  "zh": {
    "sentiment": {"label": "neutral"},
    "emotion": {"angry": 0.05, "disgusted": 0.05, "fearful": 0.10, "happy": 0.20, "sad": 0.20, "surprised": 0.10, "neutral": 0.30}
  },
  "en": {
    "sentiment": {"label": "neutral"},
    "emotion": {"angry": 0.04, "disgusted": 0.05, "fearful": 0.11, "happy": 0.22, "sad": 0.20, "surprised": 0.08, "neutral": 0.30}
  }
}
```

## 数据

| 文件 | 说明 |
|------|------|
| `release_data/task3/test_pairs_public.jsonl` | 782 对测试（无标签） |
| `release_data/task1/zh_*.jsonl` + `en_*.jsonl` | 训练/验证（按 id 对齐） |

## 依赖

与 Task1 共用 `models/` 目录：

```bash
cd ../task1 && python download_model.py   # 若尚未下载
cd ../task3 && pip install -r requirements.txt
python smoke_test.py
```
