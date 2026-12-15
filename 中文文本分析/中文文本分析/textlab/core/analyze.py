# -*- coding: utf-8 -*-
"""单条文本分析：分词 → 关键词 → 分类 → Top-3 置信度。"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .keyword import textrank_keywords
from .segment import tokenize


@dataclass
class AnalyzeResult:
    text: str
    tokens: list = field(default_factory=list)
    keywords: list = field(default_factory=list)     # [(词, 分数)]
    label: str = ""
    confidence: float = 0.0
    top3: list = field(default_factory=list)         # [(类别, 概率)]


def analyze_text(text: str, model, topk: int = 3, keyword_topn: int = 5) -> AnalyzeResult:
    tokens = tokenize(text).tokens
    kw = textrank_keywords(text, topn=keyword_topn).keywords
    proba = model.predict_proba([text])[0]
    order = np.argsort(-proba)[:topk]
    top3 = [(model.classes[i], round(float(proba[i]), 4)) for i in order]
    return AnalyzeResult(
        text=text, tokens=tokens, keywords=kw,
        label=top3[0][0], confidence=top3[0][1], top3=top3,
    )
