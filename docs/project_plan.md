# Project Plan

## Goal

完成一个可复现的中文意图分类训练学习项目，覆盖：

- 标签体系设计
- 数据构建与切分
- `TF-IDF + Logistic Regression` baseline
- `bert-base-chinese` 微调
- 评估与错误分析
- 实验记录与复盘

## Label Set v1

- `fault`
- `consult`
- `process`
- `chat`

## Dataset Target

- 每类 80~150 条
- 首版总量 400~600 条
- 使用分层抽样切分 `train/val/test = 70/15/15`

## Model Roadmap

1. `TF-IDF + Logistic Regression`
2. `bert-base-chinese`
3. 视效果考虑 `hfl/chinese-roberta-wwm-ext`

## Core Metrics

- Accuracy
- Precision
- Recall
- Macro-F1
- Weighted-F1

## Execution Checklist

- [x] 初始化仓库骨架
- [x] 建立文档模板与脚本入口
- [ ] 设计并冻结标签边界
- [ ] 标注首版数据
- [ ] 跑通 baseline
- [ ] 跑通 BERT
- [ ] 做错误分析与第二轮迭代
