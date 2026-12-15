# -*- coding: utf-8 -*-
"""工程路径与全局常量。"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
REPORTS_DIR = OUTPUTS_DIR / "reports"
FIGURES_DIR = OUTPUTS_DIR / "figures"

CORPUS_FILE = PROCESSED_DIR / "news.jsonl"
STOPWORDS_FILE = PROJECT_ROOT / "resources" / "stopwords.txt"

# 新闻标题分类：类别顺序即标签编号
CLASSES = ["科技", "财经", "体育", "娱乐", "社会"]

# 建模参数
MAX_FEATURES = 5000
MAX_LEN = 32
RANDOM_SEED = 42

MODEL_NAMES = ["nb", "svm", "cnn"]


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def model_path(name: str) -> Path:
    suffix = ".pt" if name == "cnn" else ".pkl"
    return MODELS_DIR / f"{name}{suffix}"


def figure_path(name: str) -> Path:
    return FIGURES_DIR / name


def report_path(name: str) -> Path:
    return REPORTS_DIR / name
