# Step 0 环境自检记录

2026-12-19（北京时间） · `DL26-H06-E00-T01-R01` · 非 Qt 部分通过

复核范围为 [Step 0](../../../RAG/RAG/steps/step0_env.py) 的计算依赖、模型、语料、评测集、配置状态和库目录。使用 [P02 工具](../../../tools/check_p02.py)，未加载 Qt，未运行完整原脚本。

```powershell
.\.venv\Scripts\python.exe -X utf8 -u -m tools.check_p02 --require-cuda
```

[原始输出](../../../docs/coordination/p02/cuda.txt) · [实测日志摘录截图](../../../docs/coordination/p02/HW06.png) · [复现与数据准备](../../../docs/coordination/P02.md)

## 离线实测

| 检查项 | 结果 |
| --- | --- |
| 解释器和配置 | Python 3.11.18，未检测到课程工程支持的服务密钥，自动模式为 `offline`，未调用外部服务 |
| 嵌入模型 | 本地 `BAAI/bge-small-zh-v1.5` 权重通过 SHA-256 校验。用 CPU 编码一条中文探针，实际后端 `bge`，形状为 (1, 512)，数值有限且 L2 范数接近 1 |
| 异常对照 | 在临时副本将 `config.json` 改名，清空本次自动选择的缓存后，实测 `hash`。还原配置并重新选择后为 `bge`。两次均实际编码并通过维度与范数检查。原模型保持不变 |
| 向量库 | `chroma_data/` 临时文件可写。独立 Chroma 内存库写入单条向量并按向量查询，命中原 ID，随后删除临时集合。未清空已有库 |
| 资源 | 10 份文档，17 道库内题来源均存在。另有 6 道库外题，其中 5 道预期拒答、1 道允许回答 |
| 退出状态 | `PASS HW06`，全量检查末行 `P02_PASS (non-Qt)`，退出码 0 |

本次只验证运行条件。降级结果不用于语义检索结论。后续还需完成 Step 0 思考题、正式建库与检索评测，双模式证据尚未取得。

## 依赖版本

以下包均已实际导入。最后一项供后续 BM25 拓展使用。

| 包 | 实测版本 |
| --- | --- |
| torch | 2.15.0+cu132 |
| numpy | 2.4.6 |
| requests | 2.34.2 |
| python-dotenv | 1.2.4 |
| tqdm | 4.70.2 |
| chromadb | 1.5.9 |
| sentence-transformers | 6.0.1 |
| pypdf | 6.19.0 |
| python-docx | 1.2.0 |
| openpyxl | 3.1.5 |
| python-pptx | 1.0.2 |
| beautifulsoup4 | 4.15.0 |
| lxml | 6.1.3 |
| chardet | 7.6.0 |
| matplotlib | 3.11.2 |
| reportlab | 5.1.3 |
| rank-bm25 | 0.2.2 |
