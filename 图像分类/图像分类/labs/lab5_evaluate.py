# -*- coding: utf-8 -*-
"""实验 5: 模型评估与混淆矩阵。

加载已训练权重, 在测试子集上计算总体准确率、每类召回率, 并生成混淆矩阵与
Top 易混淆类别对图。需先运行实验 3(或实验 4)生成权重。

运行:
    .venv\\Scripts\\python.exe labs\\lab5_evaluate.py
    .venv\\Scripts\\python.exe labs\\lab5_evaluate.py --model resnet18
"""
from __future__ import annotations

import sys

import _common
from cls_platform.core import evaluator, paths, visualize


def main() -> int:
    _common.require_dataset()
    parser = _common.make_parser("模型评估与混淆矩阵")
    parser.add_argument("--model", choices=["smallcnn", "resnet18"], default="smallcnn")
    parser.add_argument("--test-size", type=int, default=1000)
    args = parser.parse_args()

    cb = {"log": _common.log}
    result = evaluator.run_evaluate(model_name=args.model,
                                    test_size=args.test_size, cb=cb)
    if not result.success:
        print(f"评估失败: {result.message}")
        return 1

    cm_path = paths.OUTPUTS_DIR / "混淆矩阵.png"
    visualize.plot_confusion(result.confusion, result.acc, result.top_pairs, cm_path)
    print(f"\n已保存 {cm_path.name} 到 outputs/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
