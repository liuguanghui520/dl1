"""Run one unmodified teaching script with an isolated output path and no GUI bootstrap."""
import argparse
import os
from pathlib import Path
import runpy
import sys
from types import ModuleType


HW = Path(__file__).resolve().parents[1]
PROJECT = HW.parents[1] / "中文文本分析" / "中文文本分析"
sys.path.insert(0, str(PROJECT))
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("MPLCONFIGDIR", str(HW / "private" / "mpl-cache"))

from textlab.core import corpus, paths  # noqa: E402


def setup():
    import logging
    import jieba
    import numpy as np

    jieba.setLogLevel(logging.WARNING)
    np.random.seed(42)
    paths.CORPUS_FILE = Path(os.path.relpath(paths.CORPUS_FILE))
    if not paths.CORPUS_FILE.is_file():
        raise FileNotFoundError(paths.CORPUS_FILE)
    paths.OUTPUTS_DIR = Path(os.path.relpath(HW / "results" / "outputs"))
    paths.MODELS_DIR = paths.OUTPUTS_DIR / "models"
    paths.FIGURES_DIR = paths.OUTPUTS_DIR / "figures"
    paths.REPORTS_DIR = paths.OUTPUTS_DIR / "reports"


def main():
    setup()
    name = sys.argv.pop(1)
    script = PROJECT / "labs" / name
    if name not in {p.name for p in (PROJECT / "labs").glob("lab[1-6]_*.py")}:
        raise ValueError("仅接受实验 1–6 的脚本文件名")
    sys.argv[0] = str(script)
    # The three console helpers used by the labs. Do not import the GUI initializer.
    common = ModuleType("_common")
    common.ensure_corpus = lambda: paths.CORPUS_FILE
    common.parser = lambda desc: argparse.ArgumentParser(description=desc)
    common.log = lambda msg: print(msg, flush=True)
    sys.modules["_common"] = common
    if name.startswith("lab5_"):
        from split import frozen_split
        corpus.split_train_test = frozen_split
        print("分组划分  results/split.json  seed=42  CPU × 1")
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
