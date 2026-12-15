# -*- coding: utf-8 -*-
"""实验脚本公共引导。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import bootstrap  # noqa: E402

bootstrap.setup()

from textlab.core import paths, sampledata  # noqa: E402


def log(msg: str) -> None:
    print(msg, flush=True)


def parser(desc: str) -> argparse.ArgumentParser:
    return argparse.ArgumentParser(description=desc)


def ensure_corpus():
    paths.ensure_dirs()
    return sampledata.ensure_corpus()
