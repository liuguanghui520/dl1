# -*- coding: utf-8 -*-
"""实验脚本公共引导模块。

每个 ``labX_*.py`` 都先 ``import _common`` 完成:
  1. 把工程根目录加入 ``sys.path``;
  2. 调用 ``bootstrap.setup()`` 完成环境引导(torch 预加载、ASCII Qt5 库定位);
  3. 暴露工程路径、默认数据集与默认权重等常量;
  4. 提供命令行参数、日志回调、缺失路径检查等通用辅助。

注意: 本模块在导入阶段**不**直接导入 torch / PyQt5, 保持引导顺序与 ``bootstrap`` 约定一致。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

# --------------------------------------------------------------------------- #
# 路径与环境引导
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import bootstrap  # noqa: E402

bootstrap.setup()

# 引导完成后再导入业务路径(此时重依赖加载顺序已就绪)
from yolo_platform.core import paths  # noqa: E402

# --------------------------------------------------------------------------- #
# 默认常量(本机 rsod 数据集)
# --------------------------------------------------------------------------- #
DATASET_NAME = "rsod"
RAW_RSOD = paths.KNOWN_RAW_DATASETS.get(DATASET_NAME)
DATA_YAML = paths.dataset_yaml_path(DATASET_NAME)
WEIGHTS_BEST = paths.WEIGHTS_DIR / "rsod_best.pt"
WEIGHTS_PRETRAIN = paths.WEIGHTS_DIR / "yolo11n.pt"


def log(msg: str) -> None:
    """带刷新的日志回调, 供各核心服务的 ``log=`` 参数使用。"""
    print(msg, flush=True)


def make_parser(description: str) -> argparse.ArgumentParser:
    """创建公共命令行解析器, 各脚本可在此基础上追加参数。"""
    parser = argparse.ArgumentParser(description=description)
    return parser


def die_if_missing(path: Path | str, what: str) -> None:
    """路径缺失时给出明确提示并以非零退出码结束。"""
    p = Path(path)
    if not p.exists():
        print(f"[缺少{what}] {p}\n请先按实验指导书完成前置步骤, 或通过命令行参数指定有效路径。",
              flush=True)
        sys.exit(2)


def default_source_dir() -> Optional[Path]:
    """返回推理默认输入目录: 处理后数据集 test 划分(若存在)。"""
    test_dir = paths.processed_dataset_dir(DATASET_NAME) / "images" / "test"
    if test_dir.exists():
        return test_dir
    return None


def print_kv(title: str, mapping: dict) -> None:
    """以等宽两列形式打印一个字典。"""
    print(f"\n== {title} ==", flush=True)
    if not mapping:
        print("  (空)")
        return
    width = max(len(str(k)) for k in mapping)
    for k, v in mapping.items():
        print(f"  {str(k):<{width}}  {v}")
