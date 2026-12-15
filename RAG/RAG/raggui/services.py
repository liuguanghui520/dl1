# -*- coding: utf-8 -*-
"""界面业务层：所有耗时操作的“无 Qt 版本”实现。

界面（tabs）只负责收集参数、展示结果；真正的活都交给这里。
好处有两个：① 可以在命令行/测试里直接调用，不必起界面；② 换成其它界面框架时不用重写。

约定：每个函数签名都是 ``func(cb, cancel, **kw)``：
    cb     : dict，含 "log"（写日志）与 "progress"(current, total) 两个回调
    cancel : threading.Event，置位后尽快返回
返回值都是可直接塞进表格/文本框的普通 Python 结构（dict / list）。
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ragcore import config, evaluate, loader, prompt as prompt_mod
from ragcore.pipeline import RagPipeline, kb_overview


def _noop_log(_msg: str) -> None:
    pass


def _noop_progress(_cur: int, _total: int) -> None:
    pass


def _cbs(cb: Optional[Dict]):
    cb = cb or {}
    return cb.get("log", _noop_log), cb.get("progress", _noop_progress)


def _resolve(pipeline: RagPipeline, name_or_display: str) -> Dict:
    row = pipeline.store.find_kb(name_or_display)
    if not row:
        raise ValueError(f"知识库不存在：{name_or_display}")
    return row


# ------------------------------------------------------------------ 知识库
def list_kbs(cb=None, cancel=None) -> List[Dict]:
    log, _ = _cbs(cb)
    pipeline = RagPipeline()
    rows = kb_overview(pipeline)
    log(f"共 {len(rows)} 个知识库，块总数 {sum(r['chunk_count'] for r in rows)}")
    return rows


def create_kb(cb=None, cancel=None, display_name: str = "", description: str = "",
              chunk_size: int = config.CHUNK_SIZE,
              chunk_overlap: int = config.CHUNK_OVERLAP) -> Dict:
    log, progress = _cbs(cb)
    progress(10, 100)
    pipeline = RagPipeline()
    log(f"正在加载嵌入模型（{pipeline.embedder.backend}，{pipeline.embedder.dim} 维）……")
    progress(40, 100)
    name = pipeline.store.create_kb(
        display_name, description=description,
        embedding_model=getattr(pipeline.embedder, "name", config.EMBED_MODEL_NAME),
        embedding_dim=pipeline.embedder.dim,
        chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    progress(100, 100)
    log(f"已创建知识库「{display_name}」，内部名 {name}")
    return pipeline.store.find_kb(name)


def delete_kb(cb=None, cancel=None, name: str = "") -> str:
    log, progress = _cbs(cb)
    pipeline = RagPipeline()
    progress(30, 100)
    display = pipeline.store.delete_kb(name)
    progress(100, 100)
    log(f"已删除知识库「{display}」")
    return display


def clear_kb(cb=None, cancel=None, name: str = "") -> int:
    log, progress = _cbs(cb)
    pipeline = RagPipeline()
    progress(30, 100)
    n = pipeline.store.clear_kb(name)
    progress(100, 100)
    log(f"已清空 {n} 个分块")
    return n


def list_docs(cb=None, cancel=None, kb: str = "") -> List[Dict]:
    pipeline = RagPipeline()
    row = _resolve(pipeline, kb)
    return pipeline.store.list_docs(row["name"])


def get_chunks(cb=None, cancel=None, kb: str = "", doc_id: str = "",
               limit: int = 200) -> List[Dict]:
    pipeline = RagPipeline()
    row = _resolve(pipeline, kb)
    return pipeline.store.get_chunks(row["name"], doc_id or None, limit=limit)


# ------------------------------------------------------------------ 入库
def ingest(cb=None, cancel=None, kb: str = "", files: Sequence[str] = (),
           chunk_size: int = config.CHUNK_SIZE,
           chunk_overlap: int = config.CHUNK_OVERLAP,
           rebuild: bool = False) -> Dict:
    log, progress = _cbs(cb)
    pipeline = RagPipeline()
    row = pipeline.store.find_kb(kb)
    if not row:
        log(f"知识库「{kb}」不存在，自动创建")
        row = pipeline.ensure_kb(kb, chunk_size, chunk_overlap)
    if rebuild:
        log("按“重建”方式入库：先清空该知识库")
        pipeline.store.clear_kb(row["name"])
    files = [f for f in files if f]
    log(f"目标知识库：{row['display_name']}（{row['name']}）")
    log(f"待处理文件 {len(files)} 个，chunk_size={chunk_size}, overlap={chunk_overlap}")

    def _progress(percent: int, msg: str) -> None:
        log(msg)
        progress(percent, 100)

    report = pipeline.add_files(files, row["name"], chunk_size, chunk_overlap,
                                progress=_progress, cancel=cancel)
    kb_now = pipeline.store.find_kb(row["name"])
    report["kb_meta"] = kb_now
    log(f"入库完成：成功 {len(report['files'])} 个，失败 {len(report['failed'])} 个，"
        f"新增块 {report['total_chunks']}，库内总计 {kb_now['chunk_count']} 块，"
        f"耗时 {report['elapsed']}s")
    progress(100, 100)
    return report


# ------------------------------------------------------------------ 检索与问答
def search(cb=None, cancel=None, kb: str = "", query: str = "",
           top_k: int = config.DEFAULT_TOP_K) -> Dict:
    log, progress = _cbs(cb)
    pipeline = RagPipeline()
    row = _resolve(pipeline, kb)
    log(f"检索：{query}  （Top-{top_k}）")
    progress(20, 100)
    result = pipeline.search(query, row["name"], top_k=top_k)
    progress(100, 100)
    log(f"完成：命中 {len(result['hits'])} 块，最高相似度 {result['top_score']:.4f}，"
        f"耗时 {result['elapsed']}s")
    log(f"是否达到作答阈值 {config.RELEVANCE_THRESHOLD:.2f}："
        f"{'是' if result['confident'] else '否（正式问答会拒答）'}")
    return result


def ask(cb=None, cancel=None, kb: str = "", query: str = "",
        top_k: int = config.DEFAULT_TOP_K, template: str = "strict",
        mode: str = "auto") -> Dict:
    log, progress = _cbs(cb)
    pipeline = RagPipeline()
    row = _resolve(pipeline, kb)
    log(f"问答：{query}")
    log(f"知识库 {row['display_name']}，Top-{top_k}，模板 {template}，生成方式 {mode}")
    progress(20, 100)
    result = pipeline.ask(query, row["name"], top_k=top_k, template=template, gen_mode=mode)
    progress(100, 100)
    log(f"检索 {len(result['hits'])} 块，最高相似度 {result['top_score']:.4f}，"
        f"模式 {result['mode']}（{result['provider']}），耗时 {result['elapsed']}s")
    return result


# ------------------------------------------------------------------ 评测
def run_eval(cb=None, cancel=None, kb: str = "", top_k: int = config.DEFAULT_TOP_K,
             mode: str = "offline", template: str = "strict",
             qa_path: Optional[str] = None) -> Dict:
    log, progress = _cbs(cb)
    pipeline = RagPipeline()
    row = _resolve(pipeline, kb)
    qa = evaluate.load_qa(qa_path or config.QA_PATH)
    log(f"评测集 {len(qa)} 题，知识库 {row['display_name']}，Top-{top_k}，生成方式 {mode}")

    def _progress(percent: int, msg: str) -> None:
        if percent % 10 == 0:
            log(msg)
        progress(percent, 100)

    result = evaluate.evaluate(pipeline, row["name"], qa, top_k=top_k,
                               gen_mode=mode, template=template,
                               with_answers=True, progress=_progress)
    out_dir = config.OUTPUT_DIR / "gui_eval"
    paths = evaluate.save_report(result, out_dir, title="RAG 评估报告（图形界面）")
    result["paths"] = paths
    s = result["summary"]
    log(f"Recall@1={s['recall@1']:.3f}  Recall@3={s['recall@3']:.3f}  "
        f"Recall@5={s['recall@5']:.3f}  MRR={s['mrr']:.3f}  "
        f"覆盖率={s['answer_coverage']:.3f}  拒答率={s['refuse_rate']:.3f}")
    log(f"报告已保存：{paths['report']}")
    progress(100, 100)
    return result


def support_info() -> Dict:
    """界面顶部展示的环境信息（不加载模型，秒回）。"""
    from ragcore import embedder, generator

    info = embedder.embedder_info()
    keys = config.llm_keys_status()
    gen = generator.generator_description("auto")
    return {
        "backend": info["backend"],
        "model": info["configured"],
        "model_ready": info["ready"],
        "dim": info["dim"],
        "chroma_dir": str(config.CHROMA_DIR),
        "keys": keys,
        "generator": gen,
        "templates": {k: v["label"] for k, v in prompt_mod.TEMPLATES.items()},
        "docs": len(loader.iter_docs(config.DOCS_DIR)),
    }
