# -*- coding: utf-8 -*-
"""实验 0：环境自检。

运行：python labs/lab0_env_check.py
"""
from __future__ import annotations

import _common

import sys


def main() -> int:
    import numpy
    import matplotlib
    import sklearn
    import jieba

    print("=" * 56)
    print("环境自检")
    print(f"Python     : {sys.version.split()[0]}")
    print(f"numpy      : {numpy.__version__}")
    print(f"matplotlib : {matplotlib.__version__}")
    print(f"scikit-learn: {sklearn.__version__}")
    print(f"jieba      : {jieba.__version__}")

    try:
        import torch
        print(f"torch      : {torch.__version__}（可选，TextCNN 用）")
    except Exception:
        print("torch      : 未安装（TextCNN 实验可跳过）")

    try:
        from PyQt5.QtCore import QT_VERSION_STR
        print(f"PyQt5      : Qt {QT_VERSION_STR}")
    except Exception as e:
        print(f"PyQt5      : 导入失败 {e}")
        return 1

    path = _common.ensure_corpus()
    n = sum(1 for _ in path.open(encoding="utf-8"))
    print(f"语料       : {path}（{n} 条）")
    print("-" * 56)
    if n < 100:
        print("语料条数过少，检查 data/processed/news.jsonl")
        return 1
    print("ENV_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
