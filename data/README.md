# Data Layout

- `raw/`: 原始标注数据或人工构造数据
- `processed/`: 切分后的 train / val / test
- `external/`: 外部补充语料或参考数据

建议首版数据采用 CSV：

```csv
text,label
接口调用一直报500,fault
这个功能怎么配置,consult
上线审批找谁,process
好的收到,chat
```
