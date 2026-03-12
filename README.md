# Ticket Intent Classifier Lab

一个用于记录中文工单 / IM 消息意图分类训练过程的学习型仓库。目标不是直接追求最强模型，而是完整走通一次监督学习项目闭环：任务定义、标签设计、数据构建、baseline、BERT 微调、评估、错误分析与复盘沉淀。

## 当前范围

第一版标签体系固定为 4 类：

- `fault`：故障、报错、异常
- `consult`：咨询、提问、使用说明
- `process`：流程、审批、申请、操作步骤
- `chat`：闲聊、确认、无效消息

## 仓库结构

```text
.
├── README.md
├── requirements.txt
├── configs/
│   ├── bert_base_chinese.yaml
│   └── tfidf_logreg.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── README.md
├── docs/
│   ├── project_plan.md
│   ├── label_design.md
│   ├── experiment_log.md
│   └── learning_notes.md
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_error_analysis.ipynb
│   └── 03_inference_demo.ipynb
├── outputs/
│   ├── checkpoints/
│   ├── logs/
│   └── figures/
├── scripts/
│   ├── build_dataset.py
│   ├── train_sklearn.py
│   ├── train_bert.py
│   ├── evaluate.py
│   └── predict.py
└── src/
    ├── dataset.py
    ├── metrics.py
    ├── model.py
    ├── trainer.py
    └── utils.py
```

## 快速开始

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

1. 准备原始数据，格式为 `text,label`，放到 `data/raw/intent_cls_v1.csv`
2. 切分训练集、验证集、测试集

```bash
python scripts/build_dataset.py --input data/raw/intent_cls_v1.csv
```

3. 训练 `TF-IDF + Logistic Regression` baseline

```bash
python scripts/train_sklearn.py --config configs/tfidf_logreg.yaml
```

4. 训练 `bert-base-chinese`

```bash
python scripts/train_bert.py --config configs/bert_base_chinese.yaml
```

## 里程碑

- [x] 初始化仓库骨架
- [x] 固定第一版标签体系
- [x] 准备基础脚本与配置模板
- [ ] 标注 400~600 条首版数据
- [ ] 跑通 sklearn baseline
- [ ] 跑通 BERT 微调
- [ ] 完成错误分析与复盘

## 说明

- `data/raw/sample_intent_cls_v0.csv` 只是用于脚手架验证的示例数据，不代表正式训练数据。
- `docs/` 目录用于沉淀标签设计、实验记录、学习笔记和项目计划。
- `outputs/` 目录用于保存 checkpoint、日志、图表等训练产物。
