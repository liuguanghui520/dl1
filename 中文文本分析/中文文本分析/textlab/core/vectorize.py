# -*- coding: utf-8 -*-
"""文本向量化：TF-IDF 稀疏向量 + LSA 稠密向量 + 相似度检索。"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .segment import tokenize


@dataclass
class VectorResult:
    vectorizer: object
    matrix: object
    n_features: int = 0
    n_samples: int = 0


@dataclass
class SearchHit:
    index: int
    score: float
    text: str


@dataclass
class SearchResult:
    query: str
    hits: list = field(default_factory=list)


def build_tfidf(texts: list[str], max_features: int = 5000,
                ngram_range=(1, 2)) -> VectorResult:
    corpus = [" ".join(tokenize(t).tokens) for t in texts]
    vec = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range,
                          token_pattern=r"(?u)\S+")
    matrix = vec.fit_transform(corpus)
    return VectorResult(vectorizer=vec, matrix=matrix,
                        n_features=matrix.shape[1], n_samples=matrix.shape[0])


def transform(vectorizer, texts: list[str]):
    corpus = [" ".join(tokenize(t).tokens) for t in texts]
    return vectorizer.transform(corpus)


def lsa_vectors(result: VectorResult, n_components: int = 50):
    """用截断 SVD 把稀疏 TF-IDF 压成稠密向量（LSA）。"""
    n = min(n_components, max(2, min(result.matrix.shape) - 1))
    svd = TruncatedSVD(n_components=n, random_state=42)
    dense = svd.fit_transform(result.matrix)
    return svd, dense


def search(query: str, result: VectorResult, texts: list[str], topk: int = 5) -> SearchResult:
    q = transform(result.vectorizer, [query])
    sims = cosine_similarity(q, result.matrix)[0]
    order = np.argsort(-sims)[:topk]
    hits = [SearchHit(index=int(i), score=round(float(sims[i]), 4), text=texts[i])
            for i in order]
    return SearchResult(query=query, hits=hits)
