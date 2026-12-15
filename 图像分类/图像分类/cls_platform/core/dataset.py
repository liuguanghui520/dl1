# -*- coding: utf-8 -*-
"""CIFAR-10 数据集加载、预处理与子集划分。

核心层只返回 ``Dataset / DataLoader / 普通统计结果``, 不涉及界面。
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10

from . import paths


def build_transform(train: bool = False, use_augment: bool = False) -> transforms.Compose:
    """构造预处理流水线。

    Args:
        train: 是否为训练集(训练集 shuffle, 测试集不 shuffle; 此处只决定 transform)。
        use_augment: 训练集是否启用数据增强(裁剪 / 翻转 / 颜色抖动 / 随机擦除)。

    注意:
        - ``RandomCrop / HorizontalFlip / ColorJitter / Rotation`` 作用在 PIL 图像上;
        - ``ToTensor`` 之后才做 ``Normalize / RandomErasing``;
        - transform 的输入必须是 PIL Image 或 Tensor, 不能直接喂 ndarray。
    """
    mean, std = paths.MEAN, paths.STD
    if train and use_augment:
        return transforms.Compose([
            transforms.RandomCrop(paths.IMAGE_SIZE, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            transforms.RandomErasing(p=0.25, scale=(0.08, 0.15)),
        ])
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def load_cifar10(data_root: str | Optional[paths.Path] = None,
                 train: bool = True,
                 transform: Optional[transforms.Compose] = None) -> CIFAR10:
    """加载本地 CIFAR-10(``download=False``, 不联网下载)。

    Args:
        transform: 预处理流水线; 传 ``None`` 时不做变换, 样本为原始 PIL 图像
            (用于可视化 / 增强演示); 需要张量时显式传入 ``build_transform(...)``。
    """
    root = str(paths.DATA_DIR if data_root is None else data_root)
    return CIFAR10(root, train=train, download=False, transform=transform)


def subset_indices(n: int, size: Optional[int], seed: int = 0) -> np.ndarray:
    """固定随机种子抽取子集下标; ``size`` 为 ``None`` 或 >= n 时返回全部下标。"""
    if size is None or size >= n:
        return np.arange(n)
    rng = np.random.RandomState(seed)
    return rng.choice(n, size=size, replace=False)


def build_loaders(train_ds: CIFAR10, test_ds: CIFAR10,
                  train_size: Optional[int] = 6000,
                  test_size: Optional[int] = 1000,
                  batch_size: int = 64,
                  seed: int = 0,
                  num_workers: int = 0) -> tuple[DataLoader, DataLoader, Subset, Subset]:
    """按子集规模划分训练 / 测试集, 并返回对应 DataLoader。

    Returns:
        ``(train_loader, test_loader, train_subset, test_subset)``
    """
    tr_idx = subset_indices(len(train_ds), train_size, seed=seed)
    te_idx = subset_indices(len(test_ds), test_size, seed=seed + 1)
    train_sub = Subset(train_ds, tr_idx.tolist())
    test_sub = Subset(test_ds, te_idx.tolist())
    train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers)
    test_loader = DataLoader(test_sub, batch_size=256, shuffle=False,
                             num_workers=num_workers)
    return train_loader, test_loader, train_sub, test_sub


def class_counts(targets: Sequence[int]) -> list[int]:
    """统计每一类样本数(长度 10, 顺序对应 ``paths.CLASSES``)。"""
    counts = np.bincount(np.asarray(targets), minlength=paths.NUM_CLASSES)
    return counts.tolist()


def dataset_summary(train_ds: CIFAR10, test_ds: CIFAR10) -> dict:
    """汇总数据集规模、类别数与各类样本数。"""
    return {
        "train_size": len(train_ds),
        "test_size": len(test_ds),
        "num_classes": paths.NUM_CLASSES,
        "classes": list(paths.CLASSES),
        "train_counts": class_counts(train_ds.targets),
        "test_counts": class_counts(test_ds.targets),
        "image_size": paths.IMAGE_SIZE,
        "channels": 3,
    }
