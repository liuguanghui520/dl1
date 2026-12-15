# README（RAG 检索增强生成实验平台）

一个可以直接跑通、也可以逐步复现的 RAG 教学工程：本地向量库 + 中文嵌入模型 + 可切换的大模型生成，
配套 10 个可单独运行的分步实验脚本、一个五页签 PyQt5 图形界面、一套可量化的评测集。

## 一、快速开始

换电脑或重新解压后，在作业总目录运行 `python setup_env.py`，再选择项目内的 `.venv\Scripts\python.exe`。下面的命令适用于单独部署 RAG。

```powershell
# 1) 一键准备环境（建 .venv、装依赖、准备嵌入模型、装 PyQt5、自检）
powershell -ExecutionPolicy Bypass -File .\setup_env.ps1

# 2) 建索引：把 samples/docs 里的语料切分、向量化、写入本地向量库
.\.venv\Scripts\python.exe run.py build

# 3) 提问（默认：有 API Key 用大模型，没有就用离线抽取式）
.\.venv\Scripts\python.exe run.py ask "RAG 上线前要检查哪些工程项？" --show-prompt

# 4) 打开图形界面（或直接双击 启动界面.bat）
.\.venv\Scripts\python.exe run_gui.py
```

只有第 2 步之后才有知识库可用；`run.py build` 会重建名为「课程知识库」的库。

## 二、目录结构

```
RAG/
├─ run.py                     # 命令行入口（info/build/search/ask/eval）
├─ run_gui.py                 # 图形界面入口
├─ bootstrap.py               # 运行环境引导（登记 ASCII 目录下的 PyQt5）
├─ setup_env.ps1              # 一键建 .venv + 装依赖 + 准备模型 + 自检
├─ requirements.txt
├─ 启动界面.bat
├─ .env.example               # 大模型 Key 模板（复制成 .env 再填）
├─ ragcore/                   # 核心库（不含任何 Qt 代码）
│  ├─ config.py               # 路径、切分参数、阈值、.env 读取
│  ├─ loader.py               # 多格式解析：txt/md/csv/pdf/docx/xlsx/pptx/html
│  ├─ splitter.py             # 文本切分（段落→句子→硬切，带重叠）
│  ├─ embedder.py             # 向量化（本地 BGE / 哈希兜底）
│  ├─ store.py                # Chroma 持久化向量库封装
│  ├─ retriever.py            # 检索（问题向量 → Top-K）
│  ├─ prompt.py               # 三套提示词模板与上下文拼装
│  ├─ generator.py            # 答案生成（离线抽取式 / OpenAI 兼容大模型）
│  ├─ pipeline.py             # 入库与问答两条流水线
│  └─ evaluate.py             # Recall@K / MRR / 要点覆盖率 / 拒答率
├─ raggui/                    # 图形界面（业务在 services.py，界面在 tabs/）
├─ steps/                     # 10 个可单独运行的分步实验
├─ tools/
│  ├─ build_samples.py        # 生成 docx/pdf/pptx 教学语料
│  ├─ download_model.py       # 下载并校验本地嵌入模型
│  ├─ shot_gui.py             # 真实窗口截图（5 个页签各一张，写报告用）
│  └─ drive_all.py            # 五页签全流程自动点一遍（回归自检，看到 DRIVE_DONE 即通过）
├─ samples/
│  ├─ docs/                   # 10 篇多格式语料
│  ├─ qa.jsonl                # 17 道带标准答案的评测题
│  └─ qa_out_of_scope.jsonl   # 6 道知识库外问题（5 道必须拒答 + 1 道已知局限）
├─ chroma_data/               # 向量库持久化目录（自动生成）
├─ models/bge-small-zh-v1.5/  # 本地嵌入模型（约 92 MB）
└─ output/                    # 所有实验产物
```

## 三、分步实验脚本

每个脚本都能单独运行（自带造数据、自带产物），从工程根目录执行：

| 脚本 | 内容 | 产物 |
| --- | --- | --- |
| `steps/step0_env.py` | 环境自检（依赖、模型、目录、Key 状态） | `env_report.md` |
| `steps/step1_load.py` | 多格式文档解析 | `load_report.csv`、`preview.txt` |
| `steps/step2_split.py` | 切分参数对照、重叠验证 | `split_stats.csv`、`chunk_examples.txt` |
| `steps/step3_embed.py` | 向量维度、相似度矩阵、语义分层 | `embed_report.md` |
| `steps/step4_index.py` | 构建知识库（入库） | `index_report.md`、`kb_name.txt` |
| `steps/step5_search.py` | 只考核检索：Recall@K / MRR | `search_report.md`、`search_results.csv` |
| `steps/step6_prompt.py` | 三套模板的提示词组装与长度对照 | `prompt_samples.txt` |
| `steps/step7_generate.py` | 完整问答 + 拒答验证 | `answers.md` |
| `steps/step8_evaluate.py` | 端到端评测 + 指标图 | `eval_report.md`、`eval_details.csv`、`metrics.png` |
| `steps/step9_gui_check.py` | 界面离屏自检 | `gui_preview.png` |

跑完一遍：

```powershell
Get-ChildItem steps\step*.py | ForEach-Object { .\.venv\Scripts\python.exe $_.FullName }
```

## 四、图形界面（五个页签）

| 页签 | 能做什么 |
| --- | --- |
| ① 知识库 | 新建 / 删除 / 清空知识库；查看库内文档与每个分块的原文 |
| ② 文档入库 | 选文件或文件夹，设 chunk_size / overlap，实时进度与入库结果、失败原因 |
| ③ 检索测试 | 只做向量检索，看 Top-K 的相似度、来源、命中块全文与阈值判断 |
| ④ RAG 问答 | 检索 + 提示词 + 生成，可切换模板与生成方式，能直接看到完整提示词 |
| ⑤ 评估 | 在评测集上跑 Recall@K / MRR / 覆盖率 / 拒答率，显示指标图 |

入库、检索、问答、评测这些耗时操作都在后台线程执行，随时可点「停止」；列库、列文档、查看分块这类
毫秒级动作直接在主线程完成。关闭窗口时会提示仍有任务的页签。
每个页签切过去时都会刷新「目标知识库」下拉并保留你原来的选择，所以在 ① 新建或删除知识库之后，
②③④⑤ 立刻就能选到新库，不会拿着已删掉的旧库名去检索。

想批量出图（写报告用）：`.\.venv\Scripts\python.exe tools\shot_gui.py`，5 张截图存到 `output/gui_shot/`。

想验证「五个页签真点一遍也不出错」：`.\.venv\Scripts\python.exe tools\drive_all.py`，
它会把刷新、建库、入库、浏览分块、检索、问答、评估、清空删除依次跑一遍，
最后打印 `ERRORS=0` 与 `DRIVE_DONE`（中途任何页签报错都会被收集并打印）。

## 五、大模型配置（可选）

不配置 Key 也能完整跑通实验：生成环节自动使用「离线抽取式」，把检索到的资料里最相关的句子摘出来，
用来观察“有检索、无生成模型”的质量上限。

要接真实大模型，把 `.env.example` 复制为 `.env` 并填入 Key（通义千问或 DeepSeek，均走 OpenAI 兼容接口）：

```powershell
Copy-Item .env.example .env
notepad .env      # 填 QWEN_API_KEY 或 DEEPSEEK_API_KEY
```

`run.py ask --mode llm`、`run.py eval --mode llm` 以及界面里的「大模型生成」都会使用它。

## 六、常见问题

**Q：`steps/step4_index.py` 报“模型不完整”？**
运行 `.\.venv\Scripts\python.exe tools\download_model.py`，或把别的机器上的 `models/bge-small-zh-v1.5` 整个目录复制过来。

**Q：界面报 `could not find or load the Qt platform plugin windows`？**
PyQt5 装到了含中文的路径。请把 PyQt5 装到 `%LOCALAPPDATA%\YOLOPlatform\pylibs`（`setup_env.ps1` 已处理），
或设置环境变量 `RAG_QT_LIBS` 指向实际目录。

**Q：界面弹 `ValueError: An instance of Chroma already exists for ... with different settings`？**
同一进程里已经有一段代码用另一套 Settings 打开过 `chroma_data`（多见于在 PyCharm 里先跑过别的脚本、
又在同一解释器里启动界面，或自己写的调试代码直接 `chromadb.PersistentClient(path=...)`）。
`ragcore/store.py` 已经做了兜底：检测到这个错误时自动改用默认 Settings 复用已有实例，功能不受影响。
若仍看到该报错，说明冲突的 Settings 差异更大，此时**新开一个进程**运行 `run_gui.py` 即可（不要在一个
Python 进程里既跑自写脚本又跑界面）。

**Q：为什么相似度都很低（0.3 以下）？**
先看 `run.py info` 里的后端：如果是 `hash`，说明本地模型缺失，此时只有字面相似度，语义检索能力为零。

**Q：重建索引后提问还是旧答案？**
知识库按 doc_id 增量覆盖，重建请用 `run.py build`（默认先删库再建），或在界面「② 文档入库」勾选“先清空该库”。

**Q：想换成自己的资料？**
把文件放进任意目录，在界面「② 文档入库 → 添加文件夹」里选它；或改 `steps/step4_index.py` 的 `docs_dir` 参数。

## 七、与实验文档的关系

- `实验说明.md`：教学用实验指导（每步的目标、运行方法、验收标准、思考题、评分表）
- `CODE.md`：代码说明（模块职责、关键算法、数据流、二次开发指引）
- 本 README：使用说明（怎么装、怎么跑、怎么排错）
