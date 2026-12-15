# -*- coding: utf-8 -*-
"""模型评估服务: 封装 ultralytics YOLO.val, 抽取 P/R/mAP 等指标。"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from . import paths
from .config_models import ValConfig

LogFn = Callable[[str], None]


@dataclass
class EvalResult:
    success: bool
    save_dir: Optional[Path] = None
    metrics: dict[str, Any] = field(default_factory=dict)
    message: str = ""


def _safe_float(value: Any, default: float = math.nan) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def evaluate_model(
    cfg: ValConfig,
    weights: str | Path,
    *,
    log: Optional[LogFn] = None,
) -> EvalResult:
    """在验证/测试集上评估模型。"""
    from ultralytics import YOLO

    logger = logging.getLogger("platform.eval")
    weights = Path(weights)
    if not weights.exists():
        # 允许官方模型名 / weights 目录下查找
        candidate = paths.WEIGHTS_DIR / str(weights)
        weights = candidate if candidate.exists() else Path(str(weights))

    data_path = paths.resolve_data_yaml(cfg.data) if cfg.data else None
    if data_path is not None and not data_path.exists():
        return EvalResult(success=False, message=f"数据集配置不存在: {data_path}")

    project = cfg.project or str(paths.RUNS_DIR / "val")
    name = cfg.name or "val"

    logger.info("评估开始 | 权重=%s | 数据=%s | split=%s", weights, data_path, cfg.split)
    (log or (lambda m: None))(
        f"评估开始 | 权重={weights} | split={cfg.split}")

    model = YOLO(str(weights))
    kwargs = cfg.to_kwargs()
    kwargs.pop("data", None)
    kwargs.update(project=project, name=name, exist_ok=cfg.exist_ok)

    try:
        results = model.val(data=str(data_path) if data_path else None, **kwargs)
    except Exception as e:  # noqa: BLE001
        logger.exception("评估失败")
        return EvalResult(success=False, message=f"评估异常: {e}")

    rd = getattr(results, "results_dict", {}) or {}
    overall = {str(k): _safe_float(v) for k, v in rd.items()}
    overall["fitness"] = _safe_float(getattr(results, "fitness", None))

    names = getattr(results, "names", {}) or {}
    maps = getattr(results, "maps", None)
    class_map: dict[str, float] = {}
    size = int(getattr(maps, "size", 0) or 0)
    if names and size:
        for idx, cname in names.items():
            if int(idx) < size:
                class_map[str(cname)] = _safe_float(maps[idx])

    save_dir_raw = getattr(results, "save_dir", None)
    save_dir = Path(save_dir_raw) if save_dir_raw else Path(project) / name

    metrics = {"overall": overall, "class_map": class_map}
    logger.info("评估完成 | mAP50=%.4f", overall.get("metrics/mAP50(B)", math.nan))
    (log or (lambda m: None))(f"评估完成 | 目录={save_dir}")

    return EvalResult(success=True, save_dir=save_dir, metrics=metrics,
                      message="评估完成")
