# -*- coding: utf-8 -*-
"""工程目录与路径管理(单一真相来源)。

所有运行产物(处理后数据集、训练/评估/推理结果、权重归档、日志)都落在本工程目录内,
不回写原始数据集所在的旧工程目录。
"""
from __future__ import annotations

from pathlib import Path

# 工程根目录(本文件位于 <root>/yolo_platform/core/paths.py)
ROOT_DIR = Path(__file__).resolve().parents[2]

# 数据目录
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"

# 运行产物目录
RUNS_DIR = ROOT_DIR / "runs"
WEIGHTS_DIR = ROOT_DIR / "weights"
LOGS_DIR = RUNS_DIR / "logs"

# 配置目录
CONFIG_DIR = ROOT_DIR / "config"

# 原始数据集默认放在工程内，避免依赖原电脑的盘符。
KNOWN_RAW_DATASETS: dict[str, Path] = {
    "rsod": RAW_DATA_DIR / "rsod",
}

# 图像扩展名
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def ensure_dirs() -> None:
    """确保运行所需目录存在。"""
    for d in (RAW_DATA_DIR, PROCESSED_DATA_DIR, RUNS_DIR, WEIGHTS_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def processed_dataset_dir(dataset_name: str) -> Path:
    """返回某个处理后数据集的根目录。"""
    return PROCESSED_DATA_DIR / dataset_name


def dataset_yaml_path(dataset_name: str) -> Path:
    """返回某个处理后数据集对应的 data.yaml 路径。"""
    return processed_dataset_dir(dataset_name) / "data.yaml"


def resolve_input(ref: str | Path) -> Path:
    """先尊重调用者给出的路径，再查找工程内同名输入。保留未找到的模型名供自动加载。"""
    path = Path(ref)
    if path.is_absolute() or path.exists():
        return path
    candidate = ROOT_DIR / path
    return candidate if candidate.exists() else path


def resolve_data_yaml(ref: str | Path) -> Path:
    """把数据集引用解析为 data.yaml 路径。

    - 传入已有文件路径: 直接返回;
    - 传入数据集名: 解析到 ``processed/<name>/data.yaml``。
    """
    p = resolve_input(ref)
    if p.is_file() or p.suffix.lower() in (".yaml", ".yml"):
        return p.resolve()
    return dataset_yaml_path(ref)
