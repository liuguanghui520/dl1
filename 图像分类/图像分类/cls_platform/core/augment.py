# -*- coding: utf-8 -*-
"""数据增强演示算子。

对应课件「数据增强」章节: 几何变换(裁剪 / 翻转 / 旋转)、颜色抖动、随机擦除。
增强算子分两类作用对象:
  - PIL 图像: 裁剪、翻转、颜色抖动、旋转;
  - Tensor: ToTensor 之后再做随机擦除。
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torchvision.transforms as T
from PIL import Image

from . import paths


def demo_ops() -> list[tuple[str, object]]:
    """返回演示算子列表 ``[(名称, transform 或 None 表示原图), ...]``。

    除「随机擦除」作用在 Tensor 上, 其余算子作用在 PIL 图像上。
    """
    return [
        ("原图", None),
        ("水平翻转", T.RandomHorizontalFlip(p=1.0)),
        ("裁剪+翻转", T.Compose([
            T.RandomCrop(paths.IMAGE_SIZE, padding=4),
            T.RandomHorizontalFlip(p=1.0),
        ])),
        ("颜色抖动", T.ColorJitter(0.4, 0.4, 0.4)),
        ("旋转 15°", T.RandomRotation(15)),
    ]


def _pil_to_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img, dtype=np.float32) / 255.0


def demo_augment(image: Image.Image,
                 index: int = 7) -> list[tuple[str, np.ndarray]]:
    """对单张 PIL 图依次施加各演示增强, 返回 ``[(标题, HWC 0~1 图像), ...]``。

    最后额外追加一张「随机擦除」结果(作用在 Tensor 上)。
    """
    samples: list[tuple[str, np.ndarray]] = []
    for name, tf in demo_ops():
        out_img = image if tf is None else tf(image)
        samples.append((name, _pil_to_array(out_img)))

    # 随机擦除作用在 ToTensor 之后的 Tensor 上
    erased = T.Compose([
        T.ToTensor(),
        T.RandomErasing(p=1.0, scale=(0.08, 0.15)),
    ])(image)
    arr = erased.permute(1, 2, 0).numpy()
    samples.append(("随机擦除", arr))
    return samples


def build_train_augment() -> T.Compose:
    """训练集实际使用的增强流水线(与 ``dataset.build_transform(train=True, use_augment=True)`` 一致)。"""
    return T.Compose([
        T.RandomCrop(paths.IMAGE_SIZE, padding=4),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        T.ToTensor(),
        T.Normalize(paths.MEAN, paths.STD),
        T.RandomErasing(p=0.25, scale=(0.08, 0.15)),
    ])
