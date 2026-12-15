# -*- coding: utf-8 -*-
"""matplotlib 绘图与中文字体配置。

所有绘图统一使用 ``Agg`` 后端(不弹窗), 结果保存到 ``outputs/``。
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import paths  # noqa: E402


def setup_matplotlib() -> None:
    """配置中文字体与负号显示。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False


def denormalize(tensor: "np.ndarray") -> np.ndarray:
    """把归一化到 [-1,1] 的 CHW 张量还原为 HWC、范围 [0,1] 的 ndarray。"""
    arr = np.asarray(tensor).transpose(1, 2, 0)
    arr = arr * np.array(paths.STD) + np.array(paths.MEAN)
    return np.clip(arr, 0.0, 1.0)


def plot_class_distribution(counts: Sequence[int], out_path: str | Path,
                            classes: Optional[list[str]] = None) -> Path:
    """绘制各类别样本数柱状图。"""
    setup_matplotlib()
    classes = classes or paths.CLASSES
    counts = np.asarray(counts)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(range(len(classes)), counts, color="#4C78A8")
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("样本数")
    ax.set_title("CIFAR-10 类别分布")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def plot_sample_grid(images: Sequence[np.ndarray], titles: Sequence[str],
                     out_path: str | Path, n_cols: int = 5,
                     cell: int = 32) -> Path:
    """把一组 HWC(0~255 或 0~1) 图像拼成网格并保存。"""
    setup_matplotlib()
    n = len(images)
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.6, n_rows * 1.8))
    axes = np.atleast_1d(axes).ravel()
    for i in range(n_rows * n_cols):
        ax = axes[i]
        ax.axis("off")
        if i < n:
            img = images[i]
            if img.dtype != np.uint8:
                img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
            ax.imshow(img)
            ax.set_title(titles[i], fontsize=7)
    fig.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def plot_augment_grid(samples: list[tuple[str, np.ndarray]],
                      out_path: str | Path) -> Path:
    """绘制「原图 + 各增强结果」横向对比图。

    Args:
        samples: ``[(标题, HWC 图像 ndarray), ...]``, 第一张为原图。
    """
    setup_matplotlib()
    fig, axes = plt.subplots(1, len(samples), figsize=(2.2 * len(samples), 2.6))
    axes = np.atleast_1d(axes).ravel()
    for ax, (name, img) in zip(axes, samples):
        if img.dtype != np.uint8:
            img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        ax.imshow(img)
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def plot_history(history: list[dict], out_path: str | Path) -> Path:
    """绘制训练 / 测试准确率(与损失)学习曲线。

    Args:
        history: 每轮一条 ``{epoch, train_acc, test_acc, train_loss, test_loss}``。
    """
    setup_matplotlib()
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))

    ax1.plot(epochs, [h["train_acc"] for h in history], "o-", label="train")
    ax1.plot(epochs, [h["test_acc"] for h in history], "s-", label="test")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("accuracy")
    ax1.set_title("准确率曲线"); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, [h["train_loss"] for h in history], "o-", label="train")
    ax2.plot(epochs, [h["test_loss"] for h in history], "s-", label="test")
    ax2.set_xlabel("epoch"); ax2.set_ylabel("loss")
    ax2.set_title("损失曲线"); ax2.legend(); ax2.grid(alpha=0.3)

    fig.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def plot_confusion(cm: np.ndarray, acc: float,
                   top_pairs: list[tuple[int, str, str, int]],
                   out_path: str | Path,
                   classes: Optional[list[str]] = None) -> Path:
    """绘制混淆矩阵热力图, 右侧列出 Top 易混淆类别对。"""
    setup_matplotlib()
    classes = classes or paths.CLASSES
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2),
                           gridspec_kw={"width_ratios": [3, 1.4]})
    im = ax[0].imshow(cm, cmap="Blues")
    ax[0].set_xticks(range(len(classes)))
    ax[0].set_xticklabels(classes, rotation=45, ha="right", fontsize=7)
    ax[0].set_yticks(range(len(classes)))
    ax[0].set_yticklabels(classes, fontsize=7)
    ax[0].set_title(f"混淆矩阵 (acc={acc:.3f})")
    fig.colorbar(im, ax=ax[0], fraction=0.046)

    ax[1].axis("off")
    ax[1].set_title("易混淆的类别对")
    for k, (_, a, b, n) in enumerate(top_pairs[:5], 1):
        ax[1].text(0.05, 0.85 - k * 0.15, f"{k}. {a} 被认成 {b}: {n} 次",
                   fontsize=10)
    fig.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p
