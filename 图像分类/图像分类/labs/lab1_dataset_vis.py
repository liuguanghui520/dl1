# -*- coding: utf-8 -*-
"""实验 1: 数据加载与可视化。

加载本地 CIFAR-10, 输出规模 / 类别分布统计, 绘制类别分布柱状图与样本网格。

运行:
    .venv\\Scripts\\python.exe labs\\lab1_dataset_vis.py
"""
from __future__ import annotations

import sys

import numpy as np

import _common
from cls_platform.core import dataset, paths, visualize


def main() -> int:
    _common.require_dataset()
    train_ds = dataset.load_cifar10(train=True)
    test_ds = dataset.load_cifar10(train=False)
    info = dataset.dataset_summary(train_ds, test_ds)

    print("=" * 56)
    print(f"训练集 {info['train_size']} 张, 测试集 {info['test_size']} 张, "
          f"共 {info['num_classes']} 类")
    print(f"每张图 {info['image_size']}×{info['image_size']}×{info['channels']}")
    print("各类别训练样本数:")
    for cls, n in zip(info["classes"], info["train_counts"]):
        print(f"  {cls:10s} {n}")

    dist_path = paths.OUTPUTS_DIR / "数据分布.png"
    visualize.plot_class_distribution(info["train_counts"], dist_path)

    images, titles = [], []
    for i, cls in enumerate(paths.CLASSES):
        idx = train_ds.targets.index(i)
        img, _ = train_ds[idx]
        images.append(np.asarray(img))
        titles.append(cls)
    grid_path = paths.OUTPUTS_DIR / "样本网格.png"
    visualize.plot_sample_grid(images, titles, grid_path, n_cols=5)

    print(f"\n已保存 {dist_path.name}、{grid_path.name} 到 outputs/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
