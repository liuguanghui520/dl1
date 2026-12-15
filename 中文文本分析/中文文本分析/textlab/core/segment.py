# -*- coding: utf-8 -*-
"""中文分词：三种模式、自定义词典、停用词、词频统计。"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import jieba

from . import paths

# 领域词：不加进来会被切碎
DEFAULT_USER_WORDS = ["大模型", "国产芯片", "新能源汽车", "折叠屏手机",
                      "量子计算", "卫星互联网", "跨境电商", "自动驾驶"]

_MODES = {"accurate": jieba.cut, "full": jieba.cut, "search": jieba.cut_for_search}
_search_mode = {"accurate": False, "full": True, "search": False}
_HMM_MODE = {"accurate": True, "full": True, "search": True}


@dataclass
class SegmentResult:
    text: str
    tokens: list
    mode: str
    with_stopwords: bool


@dataclass
class FreqResult:
    pairs: list = field(default_factory=list)   # [(词, 次数)]

    def top(self, n: int = 20) -> list:
        return self.pairs[:n]


def load_stopwords(path: Path | str | None = None) -> set[str]:
    p = Path(path) if path else paths.STOPWORDS_FILE
    if not p.exists():
        return set()
    with p.open(encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip() and not line.startswith("#")}


def register_user_words(words: list[str] | None = None) -> None:
    for w in (words or DEFAULT_USER_WORDS):
        jieba.add_word(w)


def tokenize(text: str, mode: str = "accurate", use_stopwords: bool = True,
             stopwords: set[str] | None = None) -> SegmentResult:
    if mode not in _MODES:
        raise ValueError(f"mode 只能是 {list(_MODES)}")
    stop = stopwords if stopwords is not None else (load_stopwords() if use_stopwords else set())

    if mode == "search":
        raw = list(jieba.cut_for_search(text))
    else:
        raw = list(jieba.cut(text, cut_all=_search_mode[mode], HMM=_HMM_MODE[mode]))

    tokens = [t.strip() for t in raw
              if t.strip() and t.strip() not in stop
              and re.search(r"[\u4e00-\u9fffA-Za-z0-9]", t)]
    return SegmentResult(text=text, tokens=tokens, mode=mode, with_stopwords=use_stopwords)


def tokenize_many(texts: list[str], mode: str = "accurate",
                  use_stopwords: bool = True) -> list[list[str]]:
    stop = load_stopwords() if use_stopwords else set()
    return [tokenize(t, mode=mode, use_stopwords=use_stopwords, stopwords=stop).tokens
            for t in texts]


def word_freq(token_lists: list[list[str]], topn: int = 20) -> FreqResult:
    counter = Counter()
    for tokens in token_lists:
        counter.update(tokens)
    return FreqResult(pairs=counter.most_common(topn))


def compare_modes(text: str) -> dict[str, list[str]]:
    """同一个句子在三种模式下的切分结果，用于实验对比。"""
    out = {}
    for mode in ("accurate", "full", "search"):
        out[mode] = tokenize(text, mode=mode, use_stopwords=False).tokens
    return out
