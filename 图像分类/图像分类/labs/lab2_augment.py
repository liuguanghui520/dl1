# -*- coding: utf-8 -*-
"""实验 2: 数据增强演示。

对单张训练样本依次施加水平翻转、裁剪+翻转、颜色抖动、旋转、随机擦除,
输出对比图, 理解各类几何 / 颜色增强的作用对象与效果。

运行:
    .venv\\Scripts\\python.exe labs\\lab2_augment.py [--index 7]
"""
from __future__ import annotations

import sys

import _common
from cls_platform.core import augment, dataset, paths, visualize


def main() -> int:
    _common.require_dataset()
    parser = _common.make_parser("数据增强演示")
    parser.add_argument("--index", type=int, default=7, help="训练集样本下标")
    args = parser.parse_args()

    ds = dataset.load_cifar10(train=True)
    img, label = ds[args.index]
    samples = augment.demo_augment(img, index=args.index)

    print("=" * 56)
    print("数据增强: 在不改变语义的前提下制造更多训练样本")
    print(f"样本下标 {args.index}, 原始类别: {paths.CLASSES[label]}")
    print("注意: transform 输入必须是 PIL Image 或 Tensor, 不能直接喂 ndarray")

    out = paths.OUTPUTS_DIR / "数据增强.png"
    visualize.plot_augment_grid(samples, out)
    print(f"已保存 {out.name} 到 outputs/")
    print("提示: 翻转会改变左右语义(如方向敏感任务), 需慎用。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
