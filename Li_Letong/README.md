# BCCL-CSA 2026 — XLM-RoBERTa-large 双头方案

基于 **XLM-RoBERTa-large** 的共享编码器 + **双任务头** 完成 BCCL-CSA 2026 三个子任务。

## 模型结构

```
XLM-RoBERTa-large ([CLS])
        │
        ├── Sentiment Head → 3-class (negative / neutral / positive)
        └── Emotion Head   → 7-dim softmax (angry, disgusted, fearful, happy, sad, surprised, neutral)
```

- **损失函数**：`L = 1.0 × CE(sentiment) + 2.0 × KL(emotion)`
- **类别不均衡**：sentiment 使用逆频率 class weight
- **sentiment.point**：由预测 label + emotion 分布启发式推导（提交所需，不参与训练）

## 任务与模型对应

| 子任务 | 训练数据 | 测试数据 | 模型 |
|--------|----------|----------|------|
| Task1 中文 | `zh_train` | `zh_test_public` | `task1_zh` |
| Task1 英文 | `en_train` | `en_test_public` | `task1_en` |
| Task2 ZH→EN | `train_zh` | `test_en_public` | `task2_zh2en`（验证集用 `dev_en`） |
| Task2 EN→ZH | `train_en` | `test_zh_public` | `task2_en2zh`（验证集用 `dev_zh`） |
| Task3 一致性 | `zh_train` + `en_train` 联合 | `test_pairs_public` | `joint` |

Task3 使用双语联合训练的同一模型分别预测中英两侧，共享编码器有利于跨语一致性。

## 环境安装

```bash
cd d:\daima\SQSX
pip install -r requirements.txt
```

首次运行会自动从 HuggingFace 下载 `xlm-roberta-large`（约 2.2GB）。

## 一键运行

```bash
# 训练全部 5 个模型 + 生成提交文件 + 打包 zip
python run_all.py --team_name myteam

# 快速调试（1 epoch）
python run_all.py --team_name myteam --quick

# 仅推理（需已有 checkpoint）
python run_all.py --team_name myteam --skip_train
```

提交文件输出至 `submissions/myteam/`，压缩包为 `submissions/myteam_submit.zip`。

## 分步运行

### 训练

```bash
python -m src.train --task task1_zh
python -m src.train --task task1_en
python -m src.train --task task2_zh2en
python -m src.train --task task2_en2zh
python -m src.train --task joint
```

### 推理

```bash
python -m src.predict --task task1_zh --checkpoint outputs/task1_zh --output_file submissions/task1_pred.jsonl
python -m src.predict --task task2_zh2en --checkpoint outputs/task2_zh2en --output_file submissions/task2_zh2en_pred.jsonl
python -m src.predict --task task2_en2zh --checkpoint outputs/task2_en2zh --output_file submissions/task2_en2zh_pred.jsonl
python -m src.predict --task task3 --checkpoint outputs/joint --output_file submissions/task3_pred.jsonl
```

### 本地评估（dev 集）

```bash
python -m src.evaluate --task task1_zh --checkpoint outputs/task1_zh
python -m src.evaluate --task task3 --checkpoint outputs/joint
```

## 目录结构

```
SQSX/
├── -BCCL-CSA-2026--main/     # 官方数据
├── src/
│   ├── config.py             # 超参与标签定义
│   ├── model.py              # 双头模型
│   ├── dataset.py            # 数据加载
│   ├── metrics.py            # Macro-F1 / EMOS / Task3 指标
│   ├── train.py              # 训练
│   ├── predict.py            # 推理与提交生成
│   └── evaluate.py           # 本地评估
├── run_all.py                # 全流程脚本
├── requirements.txt
└── outputs/                  # checkpoint（训练后生成）
```

## 硬件建议

| 配置 | batch_size | 预计单模型训练时间 |
|------|------------|-------------------|
| 单卡 24GB (RTX 3090/4090) | 8 | ~15 min / 5 epochs |
| 单卡 16GB | 4 | ~25 min / 5 epochs |
| CPU | 2 | 不推荐 |

显存不足时可调小 `--batch_size` 并增大 `config.py` 中 `gradient_accumulation_steps`。

## 赛道说明

本方案属于 **Track-B（微调）**：XLM-RoBERTa-large 约 560M 参数，远低于 7B 上限。
