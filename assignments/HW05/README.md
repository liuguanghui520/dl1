# HW05 中文文本分析

[原题](../../2026-东北大学-深度学习-第5次作业.md) · [进度](STATUS.md) · [实测记录](tasks/DL26-H05-P04-T01-R01.md) · [报告](report/HW05.docx)

## 复现实验

在仓库根用 PowerShell 7 与项目的 Python 3.11 环境，依赖见[环境记录](../../docs/coordination/P02.md)。无需构建、预训练词向量或图形界面。原语料、分词资源、教学脚本和核心模块位于 `中文文本分析/中文文本分析/`。直接调用下列命令可重建本次模型。建议在干净副本中运行，避免替换已有的本次输出。

```powershell
$py = '.\.venv\Scripts\python.exe'
$c = 'assignments/HW05/code'
$env:PYTHONHASHSEED = '42'
$env:PYTHONIOENCODING = 'utf-8'
$OutputEncoding = [Text.UTF8Encoding]::new($false)
& $py -B -X utf8 "$c/lab.py" lab1_corpus_stats.py
if (!(Test-Path -LiteralPath assignments/HW05/results/split.json)) {
  & $py -B -X utf8 "$c/split.py"
}
& $py -B -X utf8 "$c/lab.py" lab2_segment.py
& $py -B -X utf8 "$c/dictionary.py"
& $py -B -X utf8 "$c/lab.py" lab3_keyword.py
& $py -B -X utf8 "$c/lab.py" lab4_vector_search.py
& $py -B -X utf8 "$c/lab.py" lab5_train.py --model nb
& $py -B -X utf8 "$c/lab.py" lab5_train.py --model svm
& $py -B -X utf8 "$c/lab.py" lab5_train.py --model cnn --epochs 5
& $py -B -X utf8 "$c/evaluate.py"
& $py -B -X utf8 "$c/lab.py" lab6_analyze.py --model nb --text "国足逆转取胜，球迷热议"
& $py -B -X utf8 "$c/lab.py" lab6_analyze.py --model cnn --text "国产芯片实现突破"
& $py -B -X utf8 "$c/lab.py" lab6_analyze.py --model nb --text "电影《国足逆转取胜》宣布定档"
& $py -B -X utf8 "$c/lab.py" lab6_analyze.py --model nb --text "某企业召开会议，引发讨论"
& $py -B -X utf8 "$c/cli.py" --help
Get-Content -Encoding utf8 "$c/samples.txt" | & $py -B -X utf8 "$c/cli.py" --model nb
& $py -B -X utf8 "$c/features.py"
& $py -B -X utf8 "$c/inventory.py"
& $py -B -X utf8 -m unittest discover -s tests -p 'test_hw05*.py' -v
```

只加载本地可信模型。新模型在 `results/outputs/models/`，纳入本地忽略规则。未训练时需要权重的测试会跳过。原图表和权重保留在教学工程，实验入口只写本作业的输出目录。入口用三个控制台辅助函数替代 GUI 初始化，串行使用单线程 CPU 和静态绘图后端。

## 划分和对照

- [划分清单](results/split.json)的索引从 0 开始。保留原始分层行号、跨集文本、同类交换对和最终行号。先按种子 42 分层，再将跨集的测试行与同类的训练单例互换，候选用独立的种子 42 选取。所有分类训练均校验清单和清洗语料摘要。实验 2–4 是全语料描述分析，其词表不传入分类训练。
- [分类结果](results/metrics.json)按测试行顺序列出三组预测和矩阵。复核脚本同时读取本轮 `evidence/05_*.log` 核对准确率与宏 F1，训练耗时取自对应日志。若做新的计时复测，需在另一个副本中配套更新日志。
- [特征对照](results/features.json)给出分类器参数、训练语料词表覆盖、逐条预测及错判清单。分类输入统一用 jieba 精确模式、同一停用词表和小写转换。两种特征的分类器设置保持一致，`dual=auto` 可随特征维度选择求解方式。
- CLI 每条输出一个 JSON 对象。输入为空或遇空行返回 2，检查不到指定模型返回 1。诊断信息只写标准错误，已完成行的顺序保持不变。

## 证据和报告

[日志和窗口截图](evidence/)按实验编号命名。`record.ps1` 记录命令、实际标准输出和错误流、开始时间、总耗时及退出码。`screen.ps1` 用 Windows 原生日志窗口截取记录，报告按行选用相关部分，保留脚本名和参数。复测需用新名称，例如下列命令。

```powershell
& ./assignments/HW05/code/record.ps1 -Name review_dictionary -Arguments @('assignments/HW05/code/dictionary.py')
```

报告使用 [M007 模板](report/template/HW05.docx)，正文见 [notes](report/notes/)。安装了 python-docx 的环境可运行 `python -B -X utf8 assignments/HW05/report/build.py` 生成公开稿。具名稿和原始未脱敏记录留在本机私有目录。
