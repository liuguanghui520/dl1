# -*- coding: utf-8 -*-
"""绘图：类别分布、长度分布、高频词、混淆矩阵、训练曲线。

所有图只做展示用，中文字体优先用 SimHei。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def plot_label_distribution(counts: dict, path) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    names = list(counts.keys())
    vals = [counts[k] for k in names]
    ax.bar(names, vals, color="#2e75b6")
    for i, v in enumerate(vals):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
    ax.set_title("各类别样本数")
    ax.set_ylabel("条数")
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)


def plot_length_distribution(lengths: list[int], path) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.hist(lengths, bins=20, color="#2e9e5b", edgecolor="white")
    ax.set_title("文本长度分布")
    ax.set_xlabel("字符数")
    ax.set_ylabel("条数")
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_top_words(pairs: list, path, title: str = "高频词 Top 15") -> Path:
    pairs = pairs[:15]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    words = [p[0] for p in pairs][::-1]
    vals = [p[1] for p in pairs][::-1]
    ax.barh(words, vals, color="#e07b2a")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, path)


def plot_confusion(cm: np.ndarray, classes: list, path) -> Path:
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=30)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title("混淆矩阵")
    fig.colorbar(im, ax=ax, shrink=0.8)
    return _save(fig, path)


def plot_history(history: list, path) -> Path:
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ep = [h["epoch"] for h in history]
    if "train_loss" in history[0]:
        ax.plot(ep, [h["train_loss"] for h in history], "o-", label="训练损失")
    ax2 = ax.twinx()
    ax2.plot(ep, [h["train_acc"] for h in history], "s--", color="#2e9e5b", label="训练准确率")
    ax.set_xlabel("epoch")
    ax.set_ylabel("损失")
    ax2.set_ylabel("准确率")
    ax.set_title("训练曲线")
    ax.grid(alpha=0.3)
    return _save(fig, path)
