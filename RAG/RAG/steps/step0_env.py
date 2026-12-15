"""Step 0：环境自检（可单独运行）

运　行： python steps/step0_env.py
做什么： 检查 Python 版本、依赖包、本地嵌入模型、向量库目录、评测集，
        以及大模型 API Key 是否已配置（只报告状态，不显示 Key 内容）。
验　收： 末尾打印 ENV_OK，退出码 0；若有依赖缺失会列出缺失项并返回 1。
"""

from __future__ import annotations

import importlib
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from steps._util import banner, ensure_model, save_text, table  # noqa: E402

from ragcore import config, embedder, generator  # noqa: E402

REQUIRED = [
    ("numpy", "数值计算"),
    ("requests", "HTTP 调用（大模型接口）"),
    ("chromadb", "本地向量数据库"),
    ("sentence_transformers", "本地嵌入模型"),
    ("pypdf", "PDF 解析"),
    ("docx", "Word 解析（python-docx）"),
    ("openpyxl", "Excel 解析"),
    ("pptx", "PPT 解析（python-pptx）"),
    ("bs4", "HTML 解析（beautifulsoup4）"),
    ("chardet", "文本编码探测"),
    ("matplotlib", "评估图表"),
    ("reportlab", "生成教学 PDF"),
]


def main() -> int:
    out = banner("step0_env", "Step 0  环境自检",
                 "目标：确认本机是否具备跑通 RAG 全链路的最小条件。")

    rows, missing = [], []
    print(f"Python 版本 : {sys.version.split()[0]}  (要求 3.10 ~ 3.12)")
    for mod, desc in REQUIRED:
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "")
            rows.append((mod, desc, ver or "已安装", "OK"))
        except Exception as exc:  # noqa: BLE001
            rows.append((mod, desc, "-", f"缺失：{type(exc).__name__}"))
            missing.append(mod)
    print(table(["模块", "用途", "版本", "状态"], rows, [26, 26, 12, 18]))

    print()
    ok_model = ensure_model()
    info = embedder.embedder_info()
    print(f"嵌入模型    : {info['configured']}")
    print(f"本地目录    : {info['local_dir']}")
    print(f"就绪        : {info['ready']}   维度 : {info['dim']}   实际后端 : {info['backend']}")

    config.ensure_dirs()
    writable = True
    try:
        with tempfile.NamedTemporaryFile(dir=config.CHROMA_DIR, delete=True) as f:
            f.write(b"ok")
    except Exception as exc:  # noqa: BLE001
        writable = False
        print(f"!! 向量库目录不可写：{exc}")
    print(f"向量库目录  : {config.CHROMA_DIR}  可写={writable}")

    qa_ok = config.QA_PATH.exists()
    print(f"评测集      : {config.QA_PATH}  存在={qa_ok}")
    docs = list(config.DOCS_DIR.glob("*")) if config.DOCS_DIR.exists() else []
    print(f"语料目录    : {config.DOCS_DIR}  文件 {len(docs)} 个")

    keys = config.llm_keys_status()
    gen = generator.generator_description("auto")
    print()
    print("大模型配置（只报告状态，不显示密钥）：")
    for name, cfg in config.LLM_PROVIDERS.items():
        print(f"  {name:<9} Key={'已配置' if cfg['api_key'] else '未配置'}  "
              f"model={cfg['model']}  base_url={cfg['base_url']}")
    print(f"当前生成器  : {gen['mode']} / {gen.get('provider', '')}  —— {gen.get('detail', '')}")

    # PyQt5 可选（图形界面才需要）
    qt_ok = False
    try:
        import bootstrap

        bootstrap.setup()
        qt_ok = bootstrap.qt_ready()
    except Exception:  # noqa: BLE001
        pass
    print(f"PyQt5 可用  : {qt_ok}  （仅在需要图形界面时必需）")

    report = [
        f"# Step 0 环境自检报告",
        "",
        f"- Python：{sys.version.split()[0]}",
        f"- 依赖缺失：{missing or '无'}",
        f"- 嵌入模型就绪：{ok_model}（后端 {info['backend']}，维度 {info['dim']}）",
        f"- 向量库目录可写：{writable}",
        f"- 评测集存在：{qa_ok}；语料文件数：{len(docs)}",
        f"- 大模型 Key：{ {k: ('已配置' if v else '未配置') for k, v in keys.items()} }",
        f"- 当前生成器：{gen['mode']}（{gen.get('detail', '')}）",
        f"- PyQt5：{qt_ok}",
    ]
    save_text(out / "env_report.md", "\n".join(report) + "\n")

    print("-" * 74)
    if missing:
        print("ENV_FAIL  缺少依赖：", ", ".join(missing))
        print("安装： .\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt")
        return 1
    if not ok_model:
        print("ENV_WARN  依赖齐全，但本地嵌入模型缺失，将回退 hash 后端。")
        print("ENV_OK（降级模式）")
        return 0
    if not writable:
        print("ENV_FAIL  向量库目录不可写")
        return 1
    print("ENV_OK  依赖齐全、模型就绪、目录可写，可以开始 Step 1。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
