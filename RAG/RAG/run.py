# -*- coding: utf-8 -*-
"""RAG 实验平台命令行入口（对照用法，图形界面在 run_gui.py）。

示例：
    .\\.venv\\Scripts\\python.exe run.py info
    .\\.venv\\Scripts\\python.exe run.py build --rebuild
    .\\.venv\\Scripts\\python.exe run.py search "为什么长文本推理显存占用高"
    .\\.venv\\Scripts\\python.exe run.py ask "RAG 上线前要检查哪些工程项" --mode offline
    .\\.venv\\Scripts\\python.exe run.py eval --top-k 5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ragcore import config, evaluate  # noqa: E402
from ragcore.pipeline import RagPipeline, kb_overview  # noqa: E402


def cmd_info(_args) -> int:
    print(f"工程根目录 : {config.ROOT}")
    print(f"嵌入模型   : {config.EMBED_MODEL_NAME}")
    print(f"模型目录   : {config.EMBED_MODEL_DIR}  就绪={config.model_ready()}")
    print(f"向量库目录 : {config.CHROMA_DIR}")
    print(f"切分参数   : chunk_size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP}")
    print(f"相似度阈值 : {config.RELEVANCE_THRESHOLD}")
    print(f"大模型 Key : { {k: bool(v['api_key']) for k, v in config.LLM_PROVIDERS.items()} }")
    pipeline = RagPipeline()
    rows = kb_overview(pipeline)
    print(f"知识库     : {len(rows)} 个")
    for r in rows:
        print(f"  - {r['display_name']}: 文档 {r['doc_count']} 篇，块 {r['chunk_count']}，"
              f"模型 {r['embedding_model']}")
    print(f"磁盘占用   : {pipeline.store.store_size()}")
    return 0


def cmd_build(args) -> int:
    pipeline = RagPipeline()
    report = pipeline.build_demo_index(kb_name=args.kb, rebuild=args.rebuild,
                                       chunk_size=args.chunk_size,
                                       chunk_overlap=args.overlap,
                                       progress=lambda p, m: print(f"[{p:3d}%] {m}"))
    print(f"\n完成：{len(report['files'])} 篇，{report['total_chunks']} 块，"
          f"耗时 {report['elapsed']}s，失败 {len(report['failed'])}")
    return 0 if not report["failed"] else 1


def _resolve_kb(pipeline: RagPipeline, name: str) -> str:
    row = pipeline.store.find_kb(name)
    if not row:
        raise SystemExit(f"知识库不存在：{name}（先运行 run.py build）")
    return row["name"]


def cmd_search(args) -> int:
    pipeline = RagPipeline()
    kb = _resolve_kb(pipeline, args.kb)
    res = pipeline.search(args.query, kb, top_k=args.top_k)
    print(f"问题：{args.query}")
    print(f"命中 {len(res['hits'])} 块，最高相似度 {res['top_score']:.4f}，耗时 {res['elapsed']}s\n")
    for h in res["hits"]:
        print(f"[{h['rank']}] {h['score']:.4f}  {h['source']} 第{h['chunk_index']}块")
        print(f"    {h['content'][:120].replace(chr(10), ' ')}…")
    return 0


def cmd_ask(args) -> int:
    pipeline = RagPipeline()
    kb = _resolve_kb(pipeline, args.kb)
    res = pipeline.ask(args.query, kb, top_k=args.top_k, template=args.template,
                       gen_mode=args.mode)
    print(f"问题：{args.query}")
    print(f"模式：{res['mode']}（{res['provider']}）  相似度上界 {res['top_score']:.4f}  "
          f"耗时 {res['elapsed']}s\n")
    print(res["answer"])
    print("\n来源：")
    for i, h in enumerate(res["hits"], start=1):
        print(f"  [来源{i}] {h['source']} 第{h['chunk_index']}块  相似度 {h['score']:.3f}")
    if args.show_prompt:
        print("\n--- 完整提示词 ---\n" + res["prompt"]["full"])
    return 0


def cmd_eval(args) -> int:
    pipeline = RagPipeline()
    kb = _resolve_kb(pipeline, args.kb)
    qa = evaluate.load_qa()
    result = evaluate.evaluate(pipeline, kb, qa, top_k=args.top_k,
                               gen_mode=args.mode, template=args.template,
                               progress=lambda p, m: None)
    s = result["summary"]
    print(json.dumps(s, ensure_ascii=False, indent=2))
    paths = evaluate.save_report(result, config.STEPS_OUT_DIR / "run_eval")
    print("\n报告：", paths["report"])
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG 实验平台命令行")
    parser.add_argument("--kb", default="课程知识库", help="知识库显示名")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="环境与知识库信息").set_defaults(func=cmd_info)

    p_build = sub.add_parser("build", help="用 samples/docs 重建知识库")
    p_build.add_argument("--rebuild", action="store_true", default=True)
    p_build.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    p_build.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP)
    p_build.set_defaults(func=cmd_build)

    p_search = sub.add_parser("search", help="只做检索")
    p_search.add_argument("query")
    p_search.add_argument("--top-k", type=int, default=config.DEFAULT_TOP_K)
    p_search.set_defaults(func=cmd_search)

    p_ask = sub.add_parser("ask", help="完整 RAG 问答")
    p_ask.add_argument("query")
    p_ask.add_argument("--top-k", type=int, default=config.DEFAULT_TOP_K)
    p_ask.add_argument("--template", default="strict", choices=["strict", "brief", "compare"])
    p_ask.add_argument("--mode", default="auto", choices=["auto", "offline", "llm"])
    p_ask.add_argument("--show-prompt", action="store_true")
    p_ask.set_defaults(func=cmd_ask)

    p_eval = sub.add_parser("eval", help="跑评测集")
    p_eval.add_argument("--top-k", type=int, default=config.DEFAULT_TOP_K)
    p_eval.add_argument("--mode", default="offline", choices=["auto", "offline", "llm"])
    p_eval.add_argument("--template", default="strict", choices=["strict", "brief", "compare"])
    p_eval.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
