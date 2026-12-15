# -*- coding: utf-8 -*-
"""RAG 全链路编排：入库（加载→切分→向量化→写库）与问答（检索→拼提示词→生成）。

把各模块串成两条主流水线，实验脚本和 GUI 都只调用这里：

    入库：load_file → split_text → embedder.encode → store.add_chunks
    问答：embedder.encode_one → store.search → build_prompt → generator.answer

回调约定（GUI 后台线程与命令行共用）：
    progress_cb(percent: int, message: str)
    cancel     : threading.Event，置位后流水线在当前文件结束后停止
"""
from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from . import config, loader, prompt as prompt_mod, splitter
from .embedder import EmbedderBase, get_embedder
from .generator import ExtractiveGenerator, LLMError, make_generator
from .retriever import Retriever
from .store import DEFAULT_KB_NAME, VectorStore

ProgressCb = Optional[Callable[[int, str], None]]


def _noop(_percent: int, _message: str) -> None:
    pass


def doc_id_for_path(path: Path) -> str:
    """文档身份：路径的 md5 前 16 位（同一文件重复入库会覆盖，不会重复堆积）。"""
    key = str(Path(path).resolve()).lower().encode("utf-8")
    return "doc_" + hashlib.md5(key).hexdigest()[:16]


class RagPipeline:
    """RAG 实验平台的核心编排类。"""

    def __init__(self, store: Optional[VectorStore] = None,
                 embedder: Optional[EmbedderBase] = None,
                 backend: str = "auto") -> None:
        self.store = store or VectorStore()
        self._embedder = embedder
        self.backend = backend

    # ------------------------------------------------------------ 基础设施
    @property
    def embedder(self) -> EmbedderBase:
        if self._embedder is None:
            self._embedder = get_embedder(self.backend)
        return self._embedder

    def retriever(self, kb: str) -> Retriever:
        return Retriever(self.store, kb, self.embedder)

    def ensure_kb(self, display_name: str = DEFAULT_KB_NAME,
                  chunk_size: int = config.CHUNK_SIZE,
                  chunk_overlap: int = config.CHUNK_OVERLAP) -> Dict:
        """知识库不存在则创建，返回其信息。"""
        row = self.store.find_kb(display_name)
        if not row:
            name = self.store.create_kb(
                display_name, description="实验自动创建",
                embedding_model=getattr(self.embedder, "name", config.EMBED_MODEL_NAME),
                embedding_dim=self.embedder.dim,
                chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            row = self.store.find_kb(name)
        return row

    # ------------------------------------------------------------ 入库
    def add_files(self, files: Sequence, kb: str,
                  chunk_size: int = config.CHUNK_SIZE,
                  chunk_overlap: int = config.CHUNK_OVERLAP,
                  progress: ProgressCb = None,
                  cancel: Optional[threading.Event] = None) -> Dict:
        """把一个或多个文件切分、向量化后写入知识库。"""
        progress = progress or _noop
        files = [Path(f) for f in files]
        report: Dict = {"kb": kb, "files": [], "failed": [], "total_chunks": 0,
                        "elapsed": 0.0, "backend": self.embedder.backend}
        t_start = time.time()
        total = max(len(files), 1)

        for i, path in enumerate(files):
            if cancel is not None and cancel.is_set():
                report["cancelled"] = True
                break
            progress(int(i / total * 100), f"处理 {path.name}")
            t0 = time.time()
            try:
                text = loader.load_file(path)
                chunks = splitter.split_text(text, chunk_size, chunk_overlap)
                if not chunks:
                    raise loader.FileParseError("切分结果为空")
                vecs = self.embedder.encode(chunks)
                doc_id = doc_id_for_path(path)
                self.store.add_chunks(kb, doc_id, path.name, chunks, vecs,
                                      source_path=str(path))
                report["files"].append({
                    "source": path.name,
                    "path": str(path),
                    "doc_id": doc_id,
                    "chars": len(text),
                    "chunks": len(chunks),
                    "seconds": round(time.time() - t0, 2),
                })
                report["total_chunks"] += len(chunks)
                progress(int((i + 1) / total * 100),
                         f"完成 {path.name}（{len(chunks)} 块）")
            except Exception as exc:  # noqa: BLE001 - 单文件失败不影响其余文件
                report["failed"].append({"source": path.name, "error": str(exc)})
                progress(int((i + 1) / total * 100), f"失败 {path.name}：{exc}")

        report["elapsed"] = round(time.time() - t_start, 2)
        return report

    def build_demo_index(self, kb_name: str = DEFAULT_KB_NAME, rebuild: bool = True,
                         chunk_size: int = config.CHUNK_SIZE,
                         chunk_overlap: int = config.CHUNK_OVERLAP,
                         progress: ProgressCb = None,
                         cancel: Optional[threading.Event] = None,
                         docs_dir=None) -> Dict:
        """用 samples/docs 里的语料重建一个实验知识库（脚本默认行为）。"""
        progress = progress or _noop
        if rebuild:
            row = self.store.find_kb(kb_name)
            if row:
                self.store.delete_kb(row["name"])
        kb_row = self.ensure_kb(kb_name, chunk_size, chunk_overlap)
        files = loader.iter_docs(docs_dir or config.DOCS_DIR)
        progress(3, f"语料 {len(files)} 篇，开始入库")
        report = self.add_files(files, kb_row["name"], chunk_size, chunk_overlap,
                                progress=progress, cancel=cancel)
        report.update({"kb": kb_row["name"], "kb_display": kb_row["display_name"],
                       "kb_meta": self.store.find_kb(kb_row["name"])})
        return report

    # ------------------------------------------------------------ 检索
    def search(self, question: str, kb: str, top_k: int = config.DEFAULT_TOP_K) -> Dict:
        t0 = time.time()
        retriever = self.retriever(kb)
        hits = retriever.retrieve(question, top_k=top_k)
        return {
            "question": question,
            "hits": hits,
            "top_score": retriever.top_score(hits),
            "confident": retriever.is_confident(hits),
            "elapsed": round(time.time() - t0, 3),
            "kb": kb,
        }

    # ------------------------------------------------------------ 问答
    def ask(self, question: str, kb: str, top_k: int = config.DEFAULT_TOP_K,
            template: str = prompt_mod.DEFAULT_TEMPLATE,
            gen_mode: str = "auto",
            min_score: Optional[float] = None) -> Dict:
        """完整 RAG 问答：检索 → 阈值判断 → 拼提示词 → 生成。"""
        question = (question or "").strip()
        if not question:
            raise ValueError("问题不能为空。")
        t0 = time.time()
        retriever = self.retriever(kb)
        hits = retriever.retrieve(question, top_k=top_k)
        threshold = config.RELEVANCE_THRESHOLD if min_score is None else float(min_score)
        confident = retriever.is_confident(hits, threshold)
        prompt = prompt_mod.build_prompt(question, hits, template)

        result: Dict = {
            "question": question,
            "kb": kb,
            "hits": hits,
            "prompt": prompt,
            "prompt_stats": prompt_mod.prompt_stats(prompt),
            "top_score": retriever.top_score(hits),
            "threshold": threshold,
            "confident": confident,
        }

        if not hits or not confident:
            # 检索不达标就不让模型硬答——这是抑制幻觉最有效的一招
            result.update({
                "answer": prompt_mod.NO_HIT_ANSWER.format(threshold=threshold),
                "mode": "refuse",
                "provider": "-",
                "elapsed": round(time.time() - t0, 2),
            })
            return result

        generator = make_generator(gen_mode)
        try:
            gen_result = generator.answer(prompt, question, hits)
        except LLMError as exc:
            fallback = ExtractiveGenerator().answer(prompt, question, hits)
            fallback["text"] = (f"[大模型不可用，已降级为离线抽取式]\n原因：{exc}\n\n"
                                + fallback["text"])
            gen_result = fallback

        result.update({
            "answer": gen_result["text"],
            "mode": gen_result["mode"],
            "provider": gen_result.get("provider", ""),
            "elapsed": round(time.time() - t0, 2),
        })
        return result


def kb_overview(pipeline: RagPipeline) -> List[Dict]:
    """知识库概览（含每个库的文档数），供界面与脚本共用。"""
    rows = []
    for kb in pipeline.store.list_kbs():
        docs = pipeline.store.list_docs(kb["name"])
        kb = dict(kb)
        kb["doc_count"] = len(docs)
        rows.append(kb)
    return rows
