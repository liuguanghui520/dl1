# -*- coding: utf-8 -*-
"""实验 0: 环境自检。

确认 Python、torch / torchvision、numpy、matplotlib、scikit-learn、Pillow、
PyQt5 导入正常, 数据集解压就位, 两个模型可构建并完成一次前向。

运行:
    .venv\\Scripts\\python.exe labs\\lab0_env_check.py
"""
from __future__ import annotations

import _common  # noqa: F401  (引导 sys.path 与环境)

import sys

import torch

from cls_platform.core import models, paths


def main() -> int:
    import numpy
    import matplotlib
    import sklearn
    import PIL
    import yaml  # noqa: F401

    print("=" * 56)
    print("环境自检")
    print(f"Python      : {sys.version.split()[0]}")
    print(f"torch       : {torch.__version__} (cuda={torch.cuda.is_available()})")
    import torchvision
    print(f"torchvision : {torchvision.__version__}")
    print(f"numpy       : {numpy.__version__}")
    print(f"matplotlib  : {matplotlib.__version__}")
    print(f"scikit-learn: {sklearn.__version__}")
    print(f"Pillow      : {PIL.__version__}")

    # PyQt5 由 bootstrap 从 ASCII 目录引导
    from PyQt5.QtCore import QT_VERSION_STR
    print(f"Qt5         : {QT_VERSION_STR}")

    if not paths.dataset_root_exists():
        print(f"[缺失数据集] {paths.DATA_DIR / 'cifar-10-batches-py'}")
        return 2
    print(f"数据集目录  : {paths.DATA_DIR} (就位)")

    x = torch.randn(2, 3, 32, 32)
    for name in ("smallcnn", "resnet18"):
        m = models.build_model(name)
        out = m(x)
        print(f"模型 {name:9s}: 输出 {tuple(out.shape)}, "
              f"参数 {models.count_parameters(m):,}")

    print("=" * 56)
    print("ENV_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
