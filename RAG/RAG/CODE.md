# CODE（代码说明）

本文说明工程的分层、关键实现与二次开发要点。阅读顺序建议：
`config.py` → `loader.py` → `splitter.py` → `embedder.py` → `store.py` → `retriever.py` → `prompt.py` → `generator.py` → `pipeline.py` → `evaluate.py`。

---

## 1. 分层结构

```
命令行 run.py ─┐
               ├─→ ragcore（纯 Python，无 Qt 依赖） ─→ Chroma / 本地模型 / 大模型 HTTP 接口
界面 raggui ───┘        ↑
                        └─ steps/*.py（分步实验，直接调用 ragcore）
```

- `ragcore/`：全部业务逻辑，可被脚本、界面、测试任意复用；不 import PyQt5。
- `raggui/services.py`：界面业务层，把「参数 → 调用 ragcore → 结构化结果」包一层，不画界面。
- `raggui/tabs/*.py`：只做参数收集与结果渲染；耗时活交给 `BaseTab.start_job`（线程），快操作走 `run_sync`。
- `steps/*.py`：教学脚本，每步只演示一个环节并打印可读结论。

这样分层的好处：换界面框架不影响核心逻辑；核心逻辑出问题可以用命令行复现，不必起界面。

---

## 2. 两条主流水线

入库（离线，`RagPipeline.add_files`）：

```
文件路径
  └─ loader.load_file()         → 纯文本（PDF/Word/Excel/PPT 各自解析）
      └─ splitter.split_text()  → List[str]（带 overlap 的块）
          └─ embedder.encode()  → np.ndarray (n, 512)
              └─ store.add_chunks() → 写入 Chroma（先按 doc_id 删旧块）
```

问答（在线，`RagPipeline.ask`）：

```
问题
  └─ embedder.encode_one()      → (512,) 向量
      └─ store.search()          → Top-K 命中（含 distance/score）
          ├─ 相似度 < 阈值 ──→ 直接拒答（不调用模型）
          └─ prompt.build_prompt() → system + user
                └─ generator.answer() → 答案文本（大模型 / 离线抽取）
```

关键设计：**先判阈值再生成**。幻觉最常见的来源不是模型“坏”，而是上下文里根本没有答案却被要求作答。
把「不达标就拒答」放在生成之前，是成本最低、效果最直接的抑制手段。

---

## 3. 关键实现细节

### 3.1 切分算法（splitter.py）

三级切分：按空行分段 → 超长段落按句末标点切句 → 单句超长则按 `chunk_size-overlap` 步长硬切。
聚合时把上一块最后 `overlap` 个字符拼到下一块开头，保证跨块的关键句至少在某一块里完整出现。
`split_stats()` 给块数、平均/最长/最短长度，用来判断切分是否合理。

### 3.2 嵌入与兜底（embedder.py）

- 默认 `BAAI/bge-small-zh-v1.5`，512 维，CPU 推理；加载前设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`，
  避免每次启动联网检查（教学机常常没有稳定外网）。
- 向量统一 L2 归一化后再入库，因此余弦相似度可以用点积快速计算。
- 模型缺失时自动回退 `HashEmbedder`：字符 2-3 gram 用 md5 哈希到 512 维、带符号、sublinear tf、再归一化。
  它只有字面相似度，用于保证全流程可跑通，所有报告都会显式标注 `backend=hash`。

### 3.3 向量库封装（store.py）

- `chromadb.PersistentClient(path=chroma_data)`，关闭遥测；集合创建时 `metadata` 必须带 `hnsw:space=cosine`。
- Chroma 集合名只允许 3~512 个 ASCII 字符，因此内部名用 `kb_` + 12 位十六进制，中文显示名放在
  metadata 的 `display_name`；界面上看到的是中文，程序里用的是内部名。
- `score = max(0, 1 - distance)`：Chroma 返回的是余弦距离，展示与排序前必须换算，否则顺序会反。
- 文档身份 `doc_id = "doc_" + md5(绝对路径小写)[:16]`：同一文件重复入库先删旧块再加新块，
  既不会重复堆积，也不需要用户手动清理。
- 分块 id 为 `{doc_id}__{序号:05d}`，metadata 记录 `source / source_path / chunk_index / chunk_total / char_count / added_at`，
  便于按文档聚合与追溯。
- 所有写操作加 `threading.RLock`，避免界面线程与后台线程同时写库。
- 客户端按「解析后的绝对路径」缓存在模块级 `_CLIENTS` 里：同一进程内无论多少个 `VectorStore`
  都复用同一个 client，重复创建会让 Chroma 的 Rust 侧状态打架。
- 若进程里已有别的代码用**不同 Settings** 打开过同一目录，Chroma 会抛
  `ValueError: An instance of Chroma already exists ... with different settings`；
  这里捕获该错误并**改用默认 Settings 复用已有实例**（本工程只做集合读写，settings 差异不影响功能）。

### 3.4 生成（generator.py）

- `ExtractiveGenerator`：把命中块按句切开，用「问题字符二元组 ∩ 句子二元组」的重合率 + 检索得分为句子打分，
  取前 4 句拼成答案并标注来源。它不调用任何网络接口，是**可复现的 baseline**。
- `LLMGenerator`：`POST {base_url}/chat/completions`，OpenAI 兼容；连接超时 10s、读超时 `LLM_TIMEOUT`（默认 60s），
  失败重试一次，401/403 不重试；Key 只从 `.env` 读取。
- `make_generator("auto")`：有 Key 用大模型，没有就用离线；大模型调用抛 `LLMError` 时 `pipeline.ask` 会降级为离线并
  在答案前加说明，保证实验链路不会因为网络问题中断。

### 3.5 提示词（prompt.py）

三套模板：`strict`（强约束 + 引用编号 + 不足则说明）、`brief`（三句话）、`compare`（先要点后结论）。
`format_context()` 给每条命中加 `[来源i] 《文件名》第 n 块（相似度 x.xxx）` 前缀，并把单块截断到 700 字，
控制上下文预算。`prompt_stats()` 估算字符数与 token 数（中文按 1 字 ≈ 1.5 token 粗估）。

### 3.6 评估（evaluate.py）

- 检索：`Recall@1/3/5`（正确来源文件是否出现在前 K 条）、`MRR`（正确来源名次的倒数均值）。
- 生成：`要点覆盖率`（参考答案关键词出现在答案里的比例），粗粒度但客观、无需评判模型。
- 拒答：`refuse_rate`，反映阈值策略的触发频率；越界问题是否被拒答由 `qa_out_of_scope.jsonl` 单独验证。
- 产物：`eval_report.md`（人读）、`eval_details.csv`（机器读）、`metrics.png`（柱状图，matplotlib 缺字体时自动降级为空）。

### 3.7 界面线程模型（raggui）

- 分工：**耗时的事进后台线程，毫秒级的事直接在主线程做**。
  - `BaseTab.start_job(func, **params)`：入库、检索、问答、评测走这里，内部用
    `threading.Thread`（`TaskWorker` 住在界面线程，只有计算在子线程），结果通过
    `finished(object)` 信号回到界面线程；
  - `BaseTab.run_sync(func, **params)`：列知识库、列文档、读分块这类快操作直接调，省线程开销。
- `func` 约定签名 `func(cb, cancel, **kw)`：`cb["log"]` 写日志、`cb["progress"](cur,total)` 推进度，
  `cancel` 是 `threading.Event`，流水线在文件边界检查并提前退出。
- **异常兜底**：PyQt5 里槽函数抛出未捕获异常会让整个进程直接退出（Windows 上是 0xC0000409，
  连 Python 栈都看不到）。因此渲染统一走 `_dispatch_finished / _dispatch_failed`，
  异常只写进「运行日志」并带 `[界面异常]` 前缀，界面不闪退。
- 不要在 `itemSelectionChanged` 这类信号回调里直接读向量库：`kb_tab` 里统一用
  `QTimer.singleShot(0, ...)` 延后一拍再干活。
- `pyqtSignal(object)` 传递 `dict/list` 无需注册类型；不要传 `np.ndarray` 以外的自定义对象。

### 3.8 启动引导（bootstrap.py）

`bootstrap.setup()` 做三件事，顺序都有讲究：

1. 登记工程根与 PyQt5 所在的 ASCII 目录（`RAG_QT_LIBS`，默认 `%LOCALAPPDATA%\YOLOPlatform\pylibs`）；
2. 把 `PyQt5\Qt5\bin` **前置到 PATH**（不能用 `os.add_dll_directory`：Qt 自带的旧版
   `vcruntime140.dll/msvcp140.dll` 会抢在 Chroma 的 Rust 扩展前面加载，导致读库时崩溃）；
3. **预热向量库**：先 `VectorStore()` 建一次 Chroma 客户端，再让界面导入 PyQt5。
   顺序反了（先 Qt 后 Chroma）在 Windows 上会 0xC0000409 崩溃，这是本项目踩过的坑。

---

## 4. 二次开发指引

| 想做的事 | 改哪里 | 注意 |
| --- | --- | --- |
| 换嵌入模型（如 bge-base、m3e） | `config.EMBED_MODEL_NAME/DIR`、`EMBED_DIM` | 换了模型必须重建索引，旧向量不可复用 |
| 换向量库（Milvus / Qdrant / pgvector） | 重写 `store.py` 的类接口（`list_kbs/create_kb/add_chunks/search/...`） | 其余模块只依赖这组方法 |
| 加 BM25 混合检索 | 新增 `retriever.hybrid.py`，在 `RagPipeline.search` 里融合 | 用 RRF 合并两路排名，别直接加权分数 |
| 加重排（rerank） | `RagPipeline.ask` 里检索后、拼提示词前插一层 | 只对 Top-20~50 做，控制延迟 |
| 换生成模型（本地 Ollama / vLLM） | `config.LLM_PROVIDERS` 增加一项，`base_url` 指向本地 | 接口需 OpenAI 兼容 |
| 加新的文档格式 | `loader.SUPPORTED_EXTENSIONS` + 一个 `load_xxx()` | 解析失败统一抛 `FileParseError` |

---

## 5. 调试清单

1. **检索结果为空**：`run.py info` 看 `chunk_count` 是否为 0；为 0 说明没入库。
2. **相似度普遍 < 0.3**：先看后端是不是 `hash`（模型缺失），再看文档与问题是否同语言、同领域。
3. **答案与资料不符**：把 `steps/step6_prompt.py` 生成的提示词原文贴到其它模型对比，判断是提示词还是模型问题。
4. **排序反了**：检查是否忘写 `score = 1 - distance`。
5. **界面卡死**：确认耗时逻辑走的是 `start_job` 而不是在按钮回调里直接调用 services。
6. **中文路径报错**：Windows 下部分库对非 ASCII 路径敏感，PyQt5 必须装到 ASCII 目录（见 `bootstrap.py`）。
7. **界面闪退（无任何报错）**：PyQt5 槽函数里的异常会杀进程。先看有没有走 `_dispatch_finished`；
   再看日志里是否留下 `[界面异常]` 的堆栈。
8. **相似度阈值怎么定**：看 `output/steps/step5_search` 里正题的最高相似度分布，与
   `qa_out_of_scope.jsonl` 的越界问题分布，取两者之间（本项目取 0.42）。
9. **报 `An instance of Chroma already exists ... with different settings`**：同一进程里
   已有代码用另一套 Settings 打开过 `chroma_data`。`store.py` 已自动降级复用；
   若仍报错，换一个干净进程运行（不要在自写脚本里再手工 `PersistentClient`）。
10. **想知道「五个页签点一遍会不会崩」**：`python tools/drive_all.py`，打印 `ERRORS=0` 与
    `DRIVE_DONE` 即通过，任何页签的异常都会带堆栈收集在最末尾。
11. **知识库页日志说有 N 个库、列表却是空的**：这是早期版本的坑，已修复。原因是 `on_finished`
    靠「结果形状」猜这批数据是知识库、文档还是分块——空文档列表 `[]` 和空知识库列表 `[]`
    长得一样，于是「该库没有文档」被当成「没有知识库」渲染，把表格刷空了。现在改成
    每个请求先打类型标注（`_pending = kbs / docs / chunks`），按标注分发，不再猜。
    自己扩展页签时也要遵守这一点：**不要用结果字段去推断调用来源**。

---

## 6. 代码量与依赖

| 目录 | 文件数 | 说明 |
| --- | --- | --- |
| `ragcore/` | 11 | 核心库，约 1400 行 |
| `raggui/` | 10 | 界面与业务，约 1500 行 |
| `steps/` | 11 | 分步实验，约 900 行 |
| `tools/` | 4 | 语料生成、模型下载、界面截图、五页签回归驱动 |

主要依赖：`chromadb`、`sentence-transformers`、`pypdf`、`python-docx`、`openpyxl`、`python-pptx`、
`beautifulsoup4`、`matplotlib`、`reportlab`、`requests`、`python-dotenv`。
PyQt5 单独装在 ASCII 目录，不参与 `requirements.txt`（原因见 `bootstrap.py` 注释）。
