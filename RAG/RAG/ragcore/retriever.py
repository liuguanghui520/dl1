# -*- coding: utf-8 -*-
"""检索器：问题 -> 向量 -> Top-K 分块。

检索质量是 RAG 的上限：检索不到，生成再强也只能编。
因此本模块只做一件事，把它做对：
  1. 用与入库**相同**的 embedder 编码问题；
  2. 在知识库里做余弦相似度检索；
  3. 返回带相似度、来源、块序号的命中列表，供上层拼提示词或写报告。
"""
from __future__ import annotations

from typing import Dict, List, Optional

from . import config
from .embedder import EmbedderBase
from .store import VectorStore


class Retriever:
    """面向单个知识库的检索器。"""

    def __init__(self, store: VectorStore, kb: str, embedder: EmbedderBase) -> None:
        self.store = store
        self.kb = kb
        self.embedder = embedder

    def retrieve(self, query: str, top_k: int = config.DEFAULT_TOP_K,
                 min_score: float = 0.0, *, mode: str = "vector") -> List[Dict]:
        """检索与问题最相关的分块。

        Args:
            query: 用户问题
            top_k: 返回条数
            min_score: 相似度下限（低于该值直接丢弃，用于“宁缺毋滥”）
            mode: vector 使用余弦分。bm25 与 rrf 仅用于检索排名对照。

        Returns:
            [{rank, score, distance, source, chunk_index, doc_id, content}, ...]
        """
        if mode != "vector":
            if min_score:
                raise ValueError("仅向量模式支持余弦相似度阈值")
            from .hybrid import alternative
            return alternative(self, query, top_k, mode)
        query = (query or "").strip()
        if not query:
            return []
        vec = self.embedder.encode_one(query)
        hits = self.store.search(self.kb, vec, top_k=top_k)
        if min_score > 0:
            hits = [h for h in hits if h["score"] >= min_score]
        for i, hit in enumerate(hits, start=1):
            hit["rank"] = i
        return hits

    def top_score(self, hits: List[Dict]) -> float:
        return max((h["score"] for h in hits), default=0.0)

    def is_confident(self, hits: List[Dict], threshold: float = None) -> bool:
        """最高相似度是否达到“可以据实作答”的阈值。"""
        th = config.RELEVANCE_THRESHOLD if threshold is None else threshold
        return bool(hits) and self.top_score(hits) >= th


def best_source(hits: List[Dict]) -> Optional[str]:
    """最高分命中来自哪个文件（评估时判断“检索是否命中正确文档”）。"""
    return hits[0]["source"] if hits else None
