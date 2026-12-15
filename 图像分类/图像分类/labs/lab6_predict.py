# -*- coding: utf-8 -*-
"""实验 6: 单图 Top-K 预测。

加载已训练权重, 对一张图片(外部图片或从测试集抽样)做 Top-3 类别预测。
需先运行实验 3(或实验 4)生成权重。

运行:
    .venv\\Scripts\\python.exe labs\\lab6_predict.py
    .venv\\Scripts\\python.exe labs\\lab6_predict.py --image 某张图片.png
    .venv\\Scripts\\python.exe labs\\lab6_predict.py --model resnet18 --index 123
"""
from __future__ import annotations

import random
import sys

import _common
from cls_platform.core import dataset, paths, predict


def main() -> int:
    _common.require_dataset()
    parser = _common.make_parser("单图预测")
    parser.add_argument("--model", choices=["smallcnn", "resnet18"], default="smallcnn")
    parser.add_argument("--image", help="外部图片路径; 缺省从测试集抽样")
    parser.add_argument("--index", type=int, default=-1,
                        help="测试集下标; -1 表示随机抽样")
    args = parser.parse_args()

    image = None
    true_label = None
    image_path = args.image
    if not image_path:
        ds = dataset.load_cifar10(train=False)
        idx = args.index if args.index >= 0 else random.randrange(len(ds))
        image, true_label = ds[idx]
        print(f"测试集第 {idx} 张, 真实类别: {paths.CLASSES[true_label]}")

    cb = {"log": _common.log}
    result = predict.run_predict(model_name=args.model, image_path=image_path,
                                 image=image, topk=3, cb=cb)
    if not result.success:
        print(f"预测失败: {result.message}")
        return 1

    print("Top-3 预测:")
    for p in result.predictions:
        print(f"  {p['class_name']:10s} {p['prob']:.3f}")
    if true_label is not None:
        top1 = result.predictions[0]["class_name"]
        ok = "正确" if top1 == paths.CLASSES[true_label] else "错误"
        print(f"判定: {ok}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
