# -*- coding: utf-8 -*-
"""关键词提取：TF-IDF、TextRank、LDA 主题。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import TfidfVectorizer

from .segment import tokenize


@dataclass
class KeywordResult:
    keywords: list = field(default_factory=list)   # [(词, 权重)]
    method: str = "tfidf"


@dataclass
class TopicResult:
    topics: list = field(default_factory=list)     # [[词, 词, ...], ...]
    perplexity: float = 0.0
    n_topics: int = 0


def build_tfidf(texts: list[str], stopwords: set[str] | None = None,
                max_features: int = 2000):
    """按字粒度 + 词粒度都可以；这里用 jieba 分词后做词级 TF-IDF。"""
    def cut(t):
        return " ".join(tokenize(t, use_stopwords=True, stopwords=stopwords).tokens)

    corpus = [cut(t) for t in texts]
    vec = TfidfVectorizer(max_features=max_features, token_pattern=r"(?u)\S+")
    matrix = vec.fit_transform(corpus)
    return vec, matrix, corpus


def tfidf_keywords(text: str, vectorizer, topn: int = 8,
                   stopwords: set[str] | None = None) -> KeywordResult:
    tokens = tokenize(text, use_stopwords=True, stopwords=stopwords).tokens
    vocab = vectorizer.vocabulary_
    scores = vectorizer.idf_ if hasattr(vectorizer, "idf_") else None
    # 简单做法：用词频 × IDF，IDF 直接取自训练好的向量器
    pairs = []
    for w in set(tokens):
        if w not in vocab:
            continue
        idx = vocab[w]
        idf = float(scores[idx]) if scores is not None else 1.0
        tf = tokens.count(w) / max(1, len(tokens))
        pairs.append((w, round(tf * idf, 4)))
    pairs.sort(key=lambda x: -x[1])
    return KeywordResult(keywords=pairs[:topn], method="tfidf")


def textrank_keywords(text: str, topn: int = 8, window: int = 4,
                      damping: float = 0.85, iters: int = 30) -> KeywordResult:
    """在词共现图上跑 PageRank，不依赖第三方库。"""
    tokens = [t for t in tokenize(text).tokens if len(t) > 1]
    if not tokens:
        return KeywordResult(keywords=[], method="textrank")

    graph: dict[str, dict[str, float]] = {w: {} for w in tokens}
    for i, w in enumerate(tokens):
        for j in range(i + 1, min(i + window, len(tokens))):
            v = tokens[j]
            if v == w:
                continue
            graph[w][v] = graph[w].get(v, 0.0) + 1.0
            graph[v][w] = graph[v].get(w, 0.0) + 1.0

    score = {w: 1.0 for w in tokens}
    for _ in range(iters):
        new = {}
        for w in tokens:
            s = 1.0 - damping
            for v, weight in graph[w].items():
                total = sum(graph[v].values()) or 1.0
                s += damping * weight / total * score[v]
            new[w] = s
        score = new

    ranked = sorted(score.items(), key=lambda x: -x[1])[:topn]
    return KeywordResult(keywords=[(w, round(s, 4)) for w, s in ranked], method="textrank")


def lda_topics(texts: list[str], n_topics: int = 3, n_words: int = 6) -> TopicResult:
    vec = TfidfVectorizer(token_pattern=r"(?u)\S+", max_features=2000)
    corpus = [" ".join(tokenize(t).tokens) for t in texts]
    matrix = vec.fit_transform(corpus)

    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42,
                                    learning_method="batch", max_iter=20)
    lda.fit(matrix)
    names = vec.get_feature_names_out()
    topics = []
    for comp in lda.components_:
        idx = np.argsort(-comp)[:n_words]
        topics.append([str(names[i]) for i in idx])
    return TopicResult(topics=topics, perplexity=float(lda.perplexity(matrix)),
                       n_topics=n_topics)
