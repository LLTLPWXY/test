# Task1：古典文学单语情感分析模型

基于 `release_data/task1` 数据，实现 **Track-B（微调）** 方案：对中文、英文分别训练多任务情感模型，预测情感极性、情感强度与 7 维情绪分布。

## 任务目标

| 输出 | 说明 |
|------|------|
| `sentiment.label` | 三分类：`positive` / `neutral` / `negative` |
| `sentiment.point` | 情感强度，范围约 `[-0.8, 0.9]` |
| `emotion` | 7 维概率向量（和为 1） |

## 模型设计

```
文本 → mDeBERTa-v3-base 编码器
         ├─ 情感极性头（3 类交叉熵，带类别权重）
         ├─ 情感强度头（MSE 回归）
         └─ 情绪分布头（Softmax + KL 散度）
```

**设计要点：**

- 中英文 **独立训练**（约 15% 样本标签不一致，独立标注更合理）
- 使用 `microsoft/mdeberta-v3-base`（多语言、约 278M 参数，符合 Track-B ≤7B）
- 类别不均衡：对 `neutral` 占多数的情况使用 **class weight**
- 早停：验证集 `official_score` 连续 3 轮不提升则停止

## 目录结构

```
task1/
├── src/
│   ├── config.py      # 路径与超参数
│   ├── data.py        # 数据加载
│   ├── model.py       # 多任务模型
│   ├── metrics.py     # Acc / Macro-F1 / EMOS / SubScore1
│   ├── train.py       # 训练逻辑
│   ├── evaluate.py    # 验证集评估
│   └── predict.py     # 测试集预测与提交
├── train.py           # 训练入口
├── evaluate.py        # 评估入口
├── predict.py         # 预测入口
├── run_all.py         # 一键训练中英文
└── requirements.txt
```

## 环境安装

**请勿使用 `phigros` 等旧环境**（易出现 NumPy/SciPy 二进制不兼容）。推荐新建独立环境：

```powershell
cd task1
.\setup_env.ps1
```

或手动创建：

```powershell
D:\anaconda\Scripts\conda.exe create -n bccl-csa python=3.10 -y
D:\anaconda\Scripts\conda.exe run -n bccl-csa pip install -r requirements.txt
```

训练时无需 `conda activate`（避免 PowerShell 执行策略报错）：

```powershell
cd task1
$env:HF_ENDPOINT = "https://hf-mirror.com"
D:\anaconda\Scripts\conda.exe run -n bccl-csa python run_all.py
```

建议使用 Python 3.10+，有 GPU 时训练更快（CPU 亦可运行）。

**国内网络下载 HuggingFace 模型：** 可先设置镜像再训练：

```bash
# Windows PowerShell
$env:HF_ENDPOINT = "https://hf-mirror.com"

# Linux / macOS
export HF_ENDPOINT=https://hf-mirror.com
```

也可将已下载模型放到本地目录，训练时指定：

```bash
python train.py --lang zh --model_name D:/models/mdeberta-v3-base
```

### 下载模型到项目目录（推荐，不占 C 盘）

默认会把模型保存到项目根目录：

```
-BCCL-CSA-2026--main/
  models/
    microsoft--mdeberta-v3-base/   ← 约 370MB
```

**下载命令：**

```cmd
conda activate nlp
cd /d D:\HuaweiMoveData\Users\86189\Desktop\-BCCL-CSA-2026--main\task1
set HF_ENDPOINT=https://hf-mirror.com
python download_model.py
```

下载完成后，`run_all.py` / `train.py` 会 **自动优先使用** `models/` 下的本地模型，不再依赖 C 盘缓存。

**手动指定本地路径也可以：**

```cmd
python run_all.py --model_name D:\HuaweiMoveData\Users\86189\Desktop\-BCCL-CSA-2026--main\models\microsoft--mdeberta-v3-base
```

## 使用方法

### 0. 离线快速基线（无需下载预训练模型）

若无法访问 HuggingFace，可先用 TF-IDF + 线性模型验证流程：

```bash
python baseline.py --lang both          # 训练并评估
python baseline.py --lang both --predict  # 生成测试预测
```

### 1. 训练中文模型

```bash
python train.py --lang zh
```

### 2. 训练英文模型

```bash
python train.py --lang en
```

### 3. 一键训练中英文

```bash
python run_all.py
```

### 4. 验证集评估

```bash
python evaluate.py --lang zh --split dev
python evaluate.py --lang en --split dev
```

### 5. 生成测试集预测（提交文件）

```bash
python predict.py --lang both
```

输出文件：

- `outputs/predictions/zh_test_pred.jsonl`
- `outputs/predictions/en_test_pred.jsonl`
- `outputs/predictions/task1_pred.jsonl`（合并版，可按需拆分提交）

## 评分指标

**官方评分（中文/英文分别计算）：**

```
Score = 0.5 × Macro-F1(label) + 0.3 × EMOS + 0.2 × Accuracy
```

**EMOS** = (VSS + LMR + EDR) / 3  
- VSS：预测与真值情绪向量的余弦相似度  
- LMR：主情绪 argmax 是否一致  
- EDR：1 − Jensen-Shannon 距离  

**用户描述子分数：**

```
SubScore1 = 0.4 × Acc_pol + 0.6 × F1_emo（6 类基本情绪 Macro-F1）
```

## 可选：更换基座模型

Track-B 允许 ≤7B 参数，可尝试：

```bash
# 更强的多语言模型（需更多显存）
python train.py --lang zh --model_name xlm-roberta-large

# 中文增强（仅中文侧）
python train.py --lang zh --model_name hfl/chinese-macbert-large
```

## 数据说明

| 分割 | 中文 | 英文 |
|------|------|------|
| 训练集 | 1,562 | 1,562 |
| 验证集 | 263 | 263 |
| 测试集 | 782 | 782 |

标签分布以 `neutral` 为主（约 62–70%），Macro-F1 比 Accuracy 更能反映真实性能。

## 提交格式示例

```json
{"id": 2, "sentiment": {"label": "neutral", "point": 0.10}, "emotion": {"angry": 0.05, "disgusted": 0.05, "fearful": 0.10, "happy": 0.20, "sad": 0.20, "surprised": 0.10, "neutral": 0.30}}
```

详见项目根目录 `提交模板.md`。
