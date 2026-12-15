# labs 脚本说明

每个脚本都能单独运行，末尾打印关键指标；失败时返回非 0 退出码。

| 脚本 | 对应实验 | 主要输出 |
| --- | --- | --- |
| `lab0_env_check.py` | 环境自检 | 依赖版本、语料条数、`ENV_OK` |
| `lab1_corpus_stats.py` | 语料与清洗 | 类别分布、长度统计、两张图 |
| `lab2_segment.py` | 分词 | 三种模式对比、自定义词典效果、Top15 词频 |
| `lab3_keyword.py` | 关键词 | TextRank 与 TF-IDF 对比、LDA 主题 |
| `lab4_vector_search.py` | 向量化 | TF-IDF 矩阵形状、LSA 向量、相似度检索 |
| `lab5_train.py` | 分类训练 | 准确率 / 宏 F1 / 分类报告 / 混淆矩阵 |
| `lab6_analyze.py` | 单条分析 | 分词、关键词、类别、Top-3 置信度 |
| `lab7_gui_check.py` | 界面 | 页签列表、`GUI_OK` |

## 常用参数

```powershell
python labs\lab5_train.py --model nb|svm|cnn --epochs 5
python labs\lab6_analyze.py --text "国足逆转取胜" --model svm
```

## 输出位置

- 模型：`outputs/models/{nb.pkl, svm.pkl, cnn.pt}`
- 图：`outputs/figures/*.png`
- 语料：`data/processed/news.jsonl`
