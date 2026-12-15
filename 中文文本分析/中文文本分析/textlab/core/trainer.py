# -*- coding: utf-8 -*-
"""分类模型：朴素贝叶斯、线性 SVM、TextCNN。"""
from __future__ import annotations

import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from . import paths
from .segment import tokenize


def _make_textcnn(vocab_size: int, num_classes: int):
    """惰性构造 TextCNN：只在真正用 CNN 时才 import torch。"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class TextCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, 64, padding_idx=0)
            self.convs = nn.ModuleList([nn.Conv1d(64, 64, k) for k in (2, 3, 4)])
            self.drop = nn.Dropout(0.3)
            self.fc = nn.Linear(64 * 3, num_classes)

        def forward(self, x):
            e = self.emb(x).transpose(1, 2)
            pooled = []
            for conv in self.convs:
                h = F.relu(conv(e))
                pooled.append(F.max_pool1d(h, h.shape[2]).squeeze(2))
            h = self.drop(torch.cat(pooled, dim=1))
            return self.fc(h)

    return TextCNN()


@dataclass
class TextModel:
    kind: str
    classes: list
    vectorizer: object = None
    clf: object = None
    vocab: dict = field(default_factory=dict)
    max_len: int = paths.MAX_LEN
    torch_model: object = None

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        if self.kind in ("nb", "svm"):
            corpus = [" ".join(tokenize(t).tokens) for t in texts]
            x = self.vectorizer.transform(corpus)
            if self.kind == "nb":
                return self.clf.predict_proba(x)
            d = np.atleast_2d(self.clf.decision_function(x))
            e = np.exp(d - d.max(axis=1, keepdims=True))
            return e / e.sum(axis=1, keepdims=True)

        import torch
        self.torch_model.eval()
        x = torch.tensor([self._encode(t) for t in texts], dtype=torch.long)
        with torch.no_grad():
            return torch.softmax(self.torch_model(x), dim=1).numpy()

    def _encode(self, text: str) -> list[int]:
        ids = [self.vocab.get(t, 1) for t in tokenize(text).tokens][: self.max_len]
        return ids + [0] * (self.max_len - len(ids))

    def predict(self, texts: list[str]) -> list[str]:
        idx = self.predict_proba(texts).argmax(axis=1)
        return [self.classes[i] for i in idx]


@dataclass
class TrainResult:
    success: bool
    model_name: str
    model: TextModel | None
    history: list = field(default_factory=list)
    train_acc: float = 0.0
    test_acc: float = 0.0
    seconds: float = 0.0
    message: str = ""


def _build_vocab(texts: list[str]) -> dict:
    from collections import Counter
    counter = Counter()
    for t in texts:
        counter.update(tokenize(t).tokens)
    return {w: i + 2 for i, (w, _) in enumerate(counter.most_common())}


def _train_cnn(texts, labels, epochs=5, batch_size=32, lr=1e-3,
               seed=paths.RANDOM_SEED, log=None):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    classes = list(paths.CLASSES)
    vocab = _build_vocab(texts)
    net = _make_textcnn(len(vocab) + 2, len(classes))

    def encode(s):
        ids = [vocab.get(t, 1) for t in tokenize(s).tokens][: paths.MAX_LEN]
        return ids + [0] * (paths.MAX_LEN - len(ids))

    X = torch.tensor([encode(s) for s in texts], dtype=torch.long)
    y = torch.tensor([classes.index(l) for l in labels], dtype=torch.long)

    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history, n = [], len(X)

    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n)
        total_loss, correct = 0.0, 0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            logits = net(X[idx])
            loss = loss_fn(logits, y[idx])
            loss.backward()
            opt.step()
            total_loss += float(loss) * len(idx)
            correct += int((logits.argmax(1) == y[idx]).sum())
        acc = correct / n
        history.append({"epoch": ep, "train_loss": round(total_loss / n, 4),
                        "train_acc": round(acc, 4)})
        if log:
            log(f"  epoch {ep}: loss={total_loss / n:.4f}  acc={acc:.4f}")
    return net, vocab, history


def train_model(texts: list[str], labels: list[str], model_name: str = "nb",
                epochs: int = 5, log=None, seed: int = paths.RANDOM_SEED) -> TrainResult:
    t0 = time.time()
    classes = list(paths.CLASSES)
    if model_name not in paths.MODEL_NAMES:
        return TrainResult(False, model_name, None, message=f"未知模型 {model_name}")

    if model_name in ("nb", "svm"):
        corpus = [" ".join(tokenize(t).tokens) for t in texts]
        vec = TfidfVectorizer(max_features=paths.MAX_FEATURES, ngram_range=(1, 2),
                              token_pattern=r"(?u)\S+")
        X = vec.fit_transform(corpus)
        y = np.array([classes.index(l) for l in labels])
        clf = MultinomialNB() if model_name == "nb" else LinearSVC()
        clf.fit(X, y)
        model = TextModel(kind=model_name, classes=classes, vectorizer=vec, clf=clf)
        acc = float((clf.predict(X) == y).mean())
        return TrainResult(True, model_name, model,
                           history=[{"epoch": 1, "train_acc": round(acc, 4)}],
                           train_acc=round(acc, 4), seconds=round(time.time() - t0, 2))

    net, vocab, history = _train_cnn(texts, labels, epochs=epochs, log=log)
    model = TextModel(kind="cnn", classes=classes, vocab=vocab, torch_model=net)
    acc = history[-1]["train_acc"] if history else 0.0
    return TrainResult(True, model_name, model, history=history, train_acc=acc,
                       seconds=round(time.time() - t0, 2))


def save_model(model: TextModel, path: Path | str | None = None) -> Path:
    path = Path(path) if path else paths.model_path(model.kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    if model.kind == "cnn":
        import torch
        torch.save({"state": model.torch_model.state_dict(), "vocab": model.vocab,
                    "classes": model.classes, "max_len": model.max_len}, path)
    else:
        with path.open("wb") as f:
            pickle.dump(model, f)
    return path


def load_model(path: Path | str) -> TextModel:
    path = Path(path)
    if path.suffix == ".pt":
        import torch
        blob = torch.load(path, map_location="cpu")
        net = _make_textcnn(len(blob["vocab"]) + 2, len(blob["classes"]))
        net.load_state_dict(blob["state"])
        net.eval()
        return TextModel(kind="cnn", classes=blob["classes"], vocab=blob["vocab"],
                         max_len=blob["max_len"], torch_model=net)
    with path.open("rb") as f:
        return pickle.load(f)
