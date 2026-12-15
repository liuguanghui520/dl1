# TextLab · 中文文本分析平台

课程实验工程：从**语料 → 分词 → 关键词 → 向量 → 分类 → 单条分析**走完一条完整的中文文本处理链路，
最后用 PyQt5 把各环节串成桌面程序。

- 核心层 `textlab/core/` **不依赖 Qt**，可被命令行、GUI、测试脚本复用
- 每个实验一个脚本，放在 `labs/`，可单独运行、单独验收
- 语料由 `sampledata.py` 离线生成，**不需要联网下载**

## 快速开始

换电脑或重新解压后，在作业总目录运行 `python setup_env.py`，再选择项目内的 `.venv\Scripts\python.exe`。也可以双击“启动平台.bat”。

```powershell
.\.venv\Scripts\Activate.ps1

python labs\lab0_env_check.py        # 环境自检，期望输出 ENV_OK
python labs\lab1_corpus_stats.py     # 语料统计
python labs\lab2_segment.py          # 分词对比
python labs\lab3_keyword.py          # 关键词与主题
python labs\lab4_vector_search.py    # 向量与检索
python labs\lab5_train.py --model nb # 训练分类模型
python labs\lab6_analyze.py          # 单条文本分析
python labs\lab7_gui_check.py        # 界面自检
python tools\qt_doctor.py            # Qt 环境诊断（界面报错时先跑它）
python run_gui.py                    # 启动完整界面
```

## 目录

```
中文文本分析/
├── run_gui.py                # GUI 入口
├── bootstrap.py              # 环境引导（torch/Qt 加载顺序、matplotlib 后端）
├── requirements.txt
├── tools/qt_doctor.py        # Qt 环境诊断
├── data/processed/           # 生成的语料 news.jsonl
├── outputs/{models,figures,reports}/
├── resources/stopwords.txt
├── labs/                     # lab0 ~ lab7
├── docs/实验指导书.md
└── textlab/
    ├── core/                 # corpus / segment / keyword / vectorize / trainer / evaluator / analyze / visualize
    └── gui/                  # main_window / workers / widgets / tabs
```

## 结果（实测）

| 模型 | 测试准确率 | 宏平均 F1 | 说明 |
| --- | --- | --- | --- |
| 朴素贝叶斯 | 0.9583 | 0.9591 | TF-IDF + MultinomialNB |
| 线性 SVM | 0.9583 | 0.9585 | TF-IDF + LinearSVC |
| TextCNN | 0.9667 | 0.9669 | 5 epoch，CPU 约 20 秒 |

> 语料是模板生成的，并混入了约 8% 通用句式、8% 跨类主体、2% 标签噪声，
> 所以分数不会到 1.00，混淆矩阵里能看到真实的类别混淆。
