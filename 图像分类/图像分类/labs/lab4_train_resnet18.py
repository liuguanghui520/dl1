# -*- coding: utf-8 -*-
"""实验 4: 训练 ResNet18(残差网络)。

按课件残差结构实现 BasicBlock, 在 CIFAR-10 子集上训练 ResNet18。
CPU 上参数量较大(约 1117 万), 默认使用小子集、少轮次做冒烟训练;
如需更高精度可调大子集与轮次。

运行:
    .venv\\Scripts\\python.exe labs\\lab4_train_resnet18.py
    .venv\\Scripts\\python.exe labs\\lab4_train_resnet18.py --epochs 5 --train-size 6000
"""
from __future__ import annotations

import sys

import _common
from cls_platform.core import paths, trainer, visualize


def main() -> int:
    _common.require_dataset()
    parser = _common.make_parser("训练 ResNet18")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--test-size", type=int, default=800)
    parser.add_argument("--augment", action="store_true", help="启用数据增强")
    args = parser.parse_args()

    cb = {"log": _common.log}
    result = trainer.train_model(
        model_name="resnet18", epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, train_size=args.train_size, test_size=args.test_size,
        use_augment=args.augment, cb=cb)

    if not result.success:
        print(f"训练失败: {result.message}")
        return 1

    if result.history:
        curve = paths.OUTPUTS_DIR / "训练曲线_resnet18.png"
        visualize.plot_history(result.history, curve)
        print(f"已保存学习曲线: {curve.name}")
    print(f"权重: {result.model_path}")
    print(f"最佳测试准确率: {result.best_acc:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
