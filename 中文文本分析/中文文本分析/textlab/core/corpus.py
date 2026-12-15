# -*- coding: utf-8 -*-
"""语料加载、清洗、划分与统计。"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from . import paths

URL_RE = re.compile(r"https?://\S+|www\.\S+")
SPACE_RE = re.compile(r"\s+")
EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF]")


@dataclass
class CorpusStats:
    total: int
    train: int
    test: int
    num_classes: int
    label_counts: dict
    length_min: int
    length_max: int
    length_mean: float


@dataclass
class CorpusData:
    texts: list
    labels: list
    classes: list = field(default_factory=lambda: list(paths.CLASSES))

    def __len__(self) -> int:
        return len(self.texts)


def clean_text(text: str) -> str:
    """全角转半角、去 URL / emoji / 多余空白。"""
    text = unicodedata.normalize("NFKC", str(text))
    text = URL_RE.sub(" ", text)
    text = EMOJI_RE.sub("", text)
    text = SPACE_RE.sub(" ", text)
    return text.strip()


def load_jsonl(path: Path | str) -> CorpusData:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"语料不存在：{p}（先运行 lab1 或 sampledata.ensure_corpus）")
    texts, labels = [], []
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = clean_text(row.get("text", ""))
            label = row.get("label", "")
            if not text or label not in paths.CLASSES:
                continue
            texts.append(text)
            labels.append(label)
    return CorpusData(texts=texts, labels=labels)


def save_jsonl(data: CorpusData, path: Path | str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for t, y in zip(data.texts, data.labels):
            f.write(json.dumps({"text": t, "label": y}, ensure_ascii=False) + "\n")
    return p


def split_train_test(data: CorpusData, test_size: float = 0.2, seed: int = 42):
    """按类别分层抽样，保证每类都有训练和测试样本。"""
    import random

    rng = random.Random(seed)
    by_label: dict[str, list[int]] = {}
    for i, y in enumerate(data.labels):
        by_label.setdefault(y, []).append(i)

    train_idx, test_idx = [], []
    for y, idx in by_label.items():
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_size)))
        test_idx.extend(idx[:n_test])
        train_idx.extend(idx[n_test:])

    def take(idx):
        return CorpusData([data.texts[i] for i in idx], [data.labels[i] for i in idx])

    return take(train_idx), take(test_idx)


def stats(data: CorpusData, train: CorpusData | None = None,
          test: CorpusData | None = None) -> CorpusStats:
    counts = {c: data.labels.count(c) for c in paths.CLASSES}
    lengths = [len(t) for t in data.texts] or [0]
    return CorpusStats(
        total=len(data),
        train=len(train) if train else 0,
        test=len(test) if test else 0,
        num_classes=len(paths.CLASSES),
        label_counts=counts,
        length_min=min(lengths),
        length_max=max(lengths),
        length_mean=round(sum(lengths) / len(lengths), 1),
    )
