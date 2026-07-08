# Task2：跨语言零样本迁移

在 **固定划分** 上评估跨语言情感迁移能力：

| 方向 | 训练/验证 | 测试（零样本） |
|------|-----------|----------------|
| **ZH→EN** | 中文 train + dev | 英文 test |
| **EN→ZH** | 英文 train + dev | 中文 test |

预测目标与 Task1 相同：`sentiment.label` + `sentiment.point` + 7 维 `emotion`。

## 方法

- 复用 Task1 的 **mDeBERTa-v3-base 多任务模型**（极性 / 强度 / 情绪）
- 默认 **Warm-start**：从 Task1 对应语种的 checkpoint 初始化（`task1/outputs/{lang}_best`）
- 在源语言 Task2 数据上继续微调，测试时在目标语言上零样本推理
- 训练过程额外监控 **目标语言 dev 零样本分数**（诊断迁移效果）

## 目录结构

```
task2/
├── src/
│   ├── config.py        # Task2Config（direction / 数据路径）
│   ├── task1_bridge.py  # 复用 Task1 模型与工具
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── train.py
├── evaluate.py
├── predict.py
├── run_all.py           # 一键训练两个方向
└── smoke_test.py
```

## 环境

与 Task1 共用项目根目录下的 `models/`（需先完成 Task1 模型下载）：

```bash
cd task1
python download_model.py   # 若尚未下载
```

```bash
cd task2
pip install -r requirements.txt
python smoke_test.py       # 验证环境
```

## 一键运行（推荐）

```bash
cd task2
python run_all.py
```

自动完成：检查模型 → 训练 zh2en + en2zh → 预测 → 复制到 `../submissions/`

```bash
# 只预测（已有 checkpoint）
python run_all.py --skip_train

# 不从 Task1 热启动
python run_all.py --no_init
```

## 分步运行

### 1. 训练 ZH→EN（中文训练，英文测试）

```bash
python train.py --direction zh2en
```

### 2. 训练 EN→ZH（英文训练，中文测试）

```bash
python train.py --direction en2zh
```

### 3. 一键训练两个方向

```bash
python run_all.py --batch_size 2
```

### 4. 从零训练（不用 Task1 初始化）

```bash
python train.py --direction zh2en --no_init
```

### 5. 指定初始化 checkpoint

```bash
python train.py --direction zh2en --init_checkpoint ../task1/outputs/zh_best
```

### 6. 评估

```bash
# 源语言验证集（训练语种 dev）
python evaluate.py --direction zh2en --split source_dev

# 目标语言验证集（零样本迁移诊断）
python evaluate.py --direction zh2en --split target_dev
```

### 7. 生成提交文件

```bash
python predict.py --direction both
```

输出：

- `outputs/predictions/task2_zh2en_pred.jsonl` → 提交名 `task2_zh2en_pred.jsonl`
- `outputs/predictions/task2_en2zh_pred.jsonl` → 提交名 `task2_en2zh_pred.jsonl`

## 提交格式示例

**ZH→EN（英文测试集 id）：**

```json
{"id": 2, "sentiment": {"label": "neutral", "point": 0.05}, "emotion": {"angry": 0.04, "disgusted": 0.05, "fearful": 0.11, "happy": 0.22, "sad": 0.20, "surprised": 0.08, "neutral": 0.30}}
```

**EN→ZH（中文测试集 id）：**

```json
{"id": 2, "sentiment": {"label": "neutral", "point": 0.10}, "emotion": {"angry": 0.05, "disgusted": 0.04, "fearful": 0.10, "happy": 0.18, "sad": 0.23, "surprised": 0.10, "neutral": 0.30}}
```

## 数据说明

数据位于 `release_data/task2/`（与 Task1 字段相同，划分独立）：

| 文件 | 规模 |
|------|------|
| train_zh / train_en | 各 1562 |
| dev_zh / dev_en | 各 263 |
| test_zh_public / test_en_public | 各 782 |

## 评分

与 Task1 相同（各方向独立计算）：

```
Score = 0.5 × Macro-F1(label) + 0.3 × EMOS + 0.2 × Accuracy
```
