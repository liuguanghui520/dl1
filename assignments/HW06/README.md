# HW06 离线实验与附件

本轮使用 M008 的教学工程、10 份原始语料和本地 BGE。运行编号为 `DL26-H06-P04-T01-R01`。实验报告按 Step 0–8 编排，附两处独立实现、离线集成测试、综合任务 B。Step 7 和 Step 8 的 LLM 对照未测。

## 结果入口

- [公开报告](report/HW06.docx)和[按任务编号归档的核验说明](tasks/)。
- [34 份关键产物的实际路径及大小](results/R01/directory/console.txt)、[目录截图](evidence/R01/directory.png)。下表各目录均有实测命令和控制台记录 `console.txt`，输出在各自的 `output/steps/` 下。未删行的日志副本以仓库根为相对路径，原始进程输出与向量库仅留在本地。
- [日志截图和图表](evidence/R01/)来自本轮的控制台记录和统计文件。截图中的行号对应原始行序，长日志仅截取关键行，未重排结果。Step 0 复用 P02 记录，不重复运行。

| 步骤 | 实测与复核 | 重点 |
| --- | --- | --- |
| 0 | [环境](evidence/env_report.md) | 真实编码、降级恢复、隔离库读写 |
| 1 | [解析](results/R01/load/) | 10 份全部成功，12,856 字 |
| 2 | [四组切分](results/R01/split/)和[独立切分](results/R01/my_split/) | 40 组对照，文本及重叠位置无差异 |
| 3 | [矩阵](results/R01/embed/)和[两种后端](results/R01/pairs/) | 同义改写 0.72977 与 0.02068 |
| 4 | [首次](results/R01/build1/)、[再次](results/R01/build2/)、[同库重写](results/R01/update/) | 35 块，增量重写后数量不变 |
| 5 | [基准](results/R01/search/)和[问题改写](results/R01/rewrite/) | Recall@5 为 1.000，MRR 为 0.868 |
| 6 | [三套模板](results/R01/prompt/)和[长度](results/R01/cost/) | 两题、两个候选数量，每题完整上下文 |
| 7 | [离线原答](results/R01/answer/)和[阈值、引用](results/R01/threshold/) | 远域拒答 5/5，GIL 误接受，逐句有多余引用 |
| 8 | [K=3](results/R01/k3/)、[K=5](results/R01/k5/)、[K=10](results/R01/k10/) | K=3 的 Recall@5 仅观察到三块 |
| 拓展一 | [回归](results/R01/regression/)和[全部 24 项测试](evidence/R01/unit-tests.txt) | 按 ID 对齐，内存中构造反例 |
| 拓展二 | [向量、BM25、RRF](results/R01/hybrid/)和[逐块名次](results/R01/trace/) | 保留基准，按块融合，未对词法分或融合分套用余弦阈值 |

## 复现实验

附件按仓库相对路径组织。将补充文件用于一份单独的课程工程副本，保留原版以便对照。使用仓库根目录的 Python 3.11 环境及已备好的 `RAG/RAG/models/bge-small-zh-v1.5/`、`RAG/RAG/samples/`。依赖版本见环境记录。无需构建或外部服务。运行入口只接受已列出的本地任务，子进程使用两条 CPU 线程，关闭模型联网、凭据自动加载和遥测。每个任务名对应一个单独进程，脚本本身不做网络下载。

在仓库根目录使用 PowerShell。R01 为本次留存的结果，以下示例用新的批次名。若目录已存在，请换一个未用名。关掉正在使用本次实验库的其他进程，保持顺序执行。

```powershell
$batch = 'local02'
$python = '.\.venv\Scripts\python.exe'
$steps = @(
  'load', 'split', 'my_split', 'embed', 'pairs',
  'build1', 'build2', 'update', 'search', 'rewrite',
  'prompt', 'cost', 'answer', 'threshold', 'k5', 'k3', 'k10',
  'regression', 'hybrid', 'trace'
)
foreach ($step in $steps) {
  & $python -B -X utf8 -u assignments/HW06/code/run_local.py $step $batch
  if ($LASTEXITCODE -ne 0) { throw "Stopped at $step" }
}
& $python -B -X utf8 assignments/HW06/code/charts.py $batch
& $python -B -X utf8 assignments/HW06/code/inventory.py $batch
```

首次建库要求批次库目录全新。第二次重建前比对首轮成功记录和唯一集合名，随后验证同一文档重写。原工程库和历史批次不参与。计时依赖机器和首次加载，文档 ID 跟随本地文件路径，集合内部名每次新建时不同。

单独复核附件中的 R01，不重新编码或建库，运行以下命令。四份测试分别覆盖切分、阈值、混合检索和集成回归。复核另一批次时设置当前进程的 `HW06_SERIES` 为相应名称。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -p 'test_hw06*.py' -v
```

独立实现分别在 `RAG/RAG/steps/step2_my_split.py` 和 `step7_my_threshold.py`。综合任务 B 的检索器保留原调用方式，可选 `mode="bm25"` 或 `mode="rrf"`，仅用于检索评测。截图工具只读取本地日志，使用可加载 Playwright 的 Node 和 Edge，以未用批次运行 `node assignments/HW06/code/capture.cjs load` 可截取完整日志。报告生成使用 M007 原模板、python-docx 和本次 R01 证据，`python assignments/HW06/code/report.py draft3` 只生成本地匿名预览。
