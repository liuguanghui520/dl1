# -*- coding: utf-8 -*-
"""实验 3: 训练小型 CNN(SmallCNN)。

在 CIFAR-10 子集上训练两层卷积小网络, 记录训练 / 测试准确率与损失曲线,
保存权重到 outputs/models/small_cnn.pt。

运行:
    .venv\\Scripts\\python.exe labs\\lab3_train_smallcnn.py
    .venv\\Scripts\\python.exe labs\\lab3_train_smallcnn.py --epochs 5 --augment
"""
from __future__ import annotations

import sys

import _common
from cls_platform.core import paths, trainer, visualize


def main() -> int:
    _common.require_dataset()
    parser = _common.make_parser("训练 SmallCNN")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train-size", type=int, default=6000)
    parser.add_argument("--test-size", type=int, default=1000)
    parser.add_argument("--augment", action="store_true", help="启用数据增强")
    args = parser.parse_args()

    cb = {"log": _common.log}
    result = trainer.train_model(
        model_name="smallcnn", epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, train_size=args.train_size, test_size=args.test_size,
        use_augment=args.augment, cb=cb)

    if not result.success:
        print(f"训练失败: {result.message}")
        return 1

    if result.history:
        curve = paths.OUTPUTS_DIR / "训练曲线_smallcnn.png"
        visualize.plot_history(result.history, curve)
        print(f"已保存学习曲线: {curve.name}")
    print(f"权重: {result.model_path}")
    print(f"最佳测试准确率: {result.best_acc:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
