# -*- coding: utf-8 -*-
"""工程目录、数据集与输出路径常量。

CIFAR-10 由 torchvision 直接从 ``data/cifar-10-batches-py`` 读取(内部走 pickle),
不经过 OpenCV 读图, 因此数据集路径中的中文不影响加载。
"""
from __future__ import annotations

from pathlib import Path

# 工程根目录(本文件位于 <root>/cls_platform/core/paths.py)
ROOT_DIR = Path(__file__).resolve().parents[2]

# 数据集根目录: torchvision 要求其下存在 ``cifar-10-batches-py/`` 目录
DATA_DIR = ROOT_DIR / "data"
# 结果与权重输出目录
OUTPUTS_DIR = ROOT_DIR / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"

# CIFAR-10 固定 10 类(顺序即标签 0..9)
CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
NUM_CLASSES = len(CLASSES)

# 归一化统计量(与示例脚本一致: 把像素映射到 [-1, 1])
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)

# 图像尺寸(CIFAR-10 固定 32×32)
IMAGE_SIZE = 32


def ensure_dirs() -> None:
    """确保运行所需目录存在。"""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def model_path(model_name: str) -> Path:
    """按模型名返回权重保存路径(``outputs/models/<name>.pt``)。"""
    safe = {"smallcnn": "small_cnn", "resnet18": "resnet18"}.get(
        model_name.lower(), model_name.lower())
    return MODELS_DIR / f"{safe}.pt"


def dataset_root_exists() -> bool:
    """判断解压后的 CIFAR-10 目录是否就位。"""
    return (DATA_DIR / "cifar-10-batches-py").is_dir()
