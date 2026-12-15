# -*- coding: utf-8 -*-
"""端到端功能测试(使用本地 rsod 处理后数据集)。

用法:
    python docs/func_test.py infer
    python docs/func_test.py eval
    python docs/func_test.py train
    python docs/func_test.py all
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

proj = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(proj))
import bootstrap  # noqa: E402
bootstrap.setup()

from yolo_platform.core import paths  # noqa: E402
from yolo_platform.core.config_models import InferConfig, ValConfig, TrainConfig  # noqa: E402
from yolo_platform.core.inferencer import run_inference  # noqa: E402
from yolo_platform.core.evaluator import evaluate_model  # noqa: E402
from yolo_platform.core.trainer import train_model  # noqa: E402

DATA_YAML = paths.dataset_yaml_path("rsod")
WEIGHTS_BEST = paths.WEIGHTS_DIR / "rsod_best.pt"
WEIGHTS_PRETRAIN = paths.WEIGHTS_DIR / "yolo11n.pt"


def _log(msg: str) -> None:
    print(msg, flush=True)


def stage_infer() -> dict:
    sample_dir = proj / "docs" / "sample_in"
    sample_dir.mkdir(parents=True, exist_ok=True)
    test_imgs = sorted((paths.PROCESSED_DATA_DIR / "rsod" / "images" / "test").glob("*"))[:3]
    for im in sample_dir.glob("*"):
        im.unlink()
    for im in test_imgs:
        shutil.copy2(im, sample_dir / im.name)

    cfg = InferConfig(
        source=str(sample_dir), conf=0.25, iou=0.7, imgsz=320,
        max_det=300, save=True, name="smoke_infer",
    )
    frames: list[int] = []
    res = run_inference(cfg, WEIGHTS_BEST, log=_log,
                        frame_cb=lambda f: frames.append(1))
    out = {"success": res.success, "message": res.message,
           "stats": res.stats, "output_dir": str(res.output_dir) if res.output_dir else None,
           "frames_displayed": len(frames)}
    print("INFER_RESULT " + json.dumps(out, ensure_ascii=False))
    return out


def stage_eval() -> dict:
    cfg = ValConfig(
        data=str(DATA_YAML), split="val", conf=0.001, iou=0.6,
        imgsz=320, batch=16, half=False, plots=False, name="smoke_eval",
    )
    res = evaluate_model(cfg, WEIGHTS_BEST, log=_log)
    out = {"success": res.success, "message": res.message,
           "save_dir": str(res.save_dir) if res.save_dir else None,
           "metrics": res.metrics}
    print("EVAL_RESULT " + json.dumps(out, ensure_ascii=False))
    return out


def stage_train() -> dict:
    cfg = TrainConfig(
        model=str(WEIGHTS_PRETRAIN), data=str(DATA_YAML),
        name="smoke_train", epochs=1, imgsz=320, batch=8, workers=0,
        device="cpu", fraction=0.1, plots=False, cache=False, verbose=True,
    )
    res = train_model(cfg, DATA_YAML, log=_log)
    out = {"success": res.success, "message": res.message,
           "save_dir": str(res.save_dir) if res.save_dir else None,
           "best_weight": str(res.best_weight) if res.best_weight else None,
           "metrics": res.metrics}
    print("TRAIN_RESULT " + json.dumps(out, ensure_ascii=False))
    return out


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("infer", "all"):
        stage_infer()
    if stage in ("eval", "all"):
        stage_eval()
    if stage in ("train", "all"):
        stage_train()
