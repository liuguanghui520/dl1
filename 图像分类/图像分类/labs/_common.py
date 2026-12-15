# -*- coding: utf-8 -*-
"""实验脚本公共引导模块。

每个 ``labX_*.py`` 先 ``import _common`` 完成:
  1. 把工程根目录加入 ``sys.path``;
  2. 调用 ``bootstrap.setup()`` 完成环境引导(torch/numpy 预加载、ASCII Qt5 库定位);
  3. 暴露工程路径、类别等常量;
  4. 提供命令行参数、日志回调、缺失资源检查等辅助。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import bootstrap  # noqa: E402

bootstrap.setup()

from cls_platform.core import paths  # noqa: E402

CLASSES = paths.CLASSES
DATA_DIR = paths.DATA_DIR
OUTPUTS_DIR = paths.OUTPUTS_DIR


def log(msg: str) -> None:
    print(msg, flush=True)


def make_parser(description: str) -> argparse.ArgumentParser:
    return argparse.ArgumentParser(description=description)


def die_if_missing(path: Path | str, what: str) -> None:
    p = Path(path)
    if not p.exists():
        print(f"[缺少{what}] {p}\n请先按实验指导书准备资源, 或用命令行参数指定有效路径。",
              flush=True)
        sys.exit(2)


def require_dataset() -> None:
    """检查解压后的 CIFAR-10 是否就位, 缺失则退出。"""
    if not paths.dataset_root_exists():
        print(f"[缺少数据集] {paths.DATA_DIR / 'cifar-10-batches-py'}\n"
              "请先把 cifar-10-python.tar.gz 解压到 data/ 目录。", flush=True)
        sys.exit(2)
