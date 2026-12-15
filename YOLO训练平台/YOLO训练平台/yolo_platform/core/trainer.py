# -*- coding: utf-8 -*-
"""训练服务: 封装 ultralytics YOLO 训练, 提供进度回调、指标抽取与权重归档。"""
from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from . import paths
from .config_models import TrainConfig

LogFn = Callable[[str], None]
EpochCb = Callable[[int, int, dict[str, float]], None]


@dataclass
class TrainResult:
    success: bool
    save_dir: Optional[Path] = None
    best_weight: Optional[Path] = None
    metrics: dict[str, Any] = field(default_factory=dict)
    message: str = ""


def _safe_float(value: Any, default: float = math.nan) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _resolve_model(model_ref: str) -> str:
    p = Path(model_ref)
    if p.exists():
        return str(p)
    # 工程 weights 目录下查找
    candidate = paths.WEIGHTS_DIR / model_ref
    if candidate.exists():
        return str(candidate)
    return model_ref  # 交给 ultralytics 自动下载官方权重


def _extract_metrics(results: Any) -> dict[str, Any]:
    """从 ultralytics 训练返回对象中抽取关键指标(防御式取值)。"""
    overall: dict[str, float] = {}
    rd = getattr(results, "results_dict", None) or getattr(results, "metrics", None) or {}
    if isinstance(rd, dict):
        for k, v in rd.items():
            overall[str(k)] = _safe_float(v)
    overall["fitness"] = _safe_float(getattr(results, "fitness", None))

    speed_raw = getattr(results, "speed", {}) or {}
    speed = {k: _safe_float(speed_raw.get(k))
             for k in ("preprocess", "inference", "loss", "postprocess")}

    names = getattr(results, "names", {}) or {}
    maps = getattr(results, "maps", None)
    class_map: dict[str, float] = {}
    size = int(getattr(maps, "size", 0) or 0)
    if names and size:
        for idx, cname in names.items():
            if int(idx) < size:
                class_map[str(cname)] = _safe_float(maps[idx])

    return {"overall": overall, "speed_ms": speed, "class_map": class_map}


def train_model(
    cfg: TrainConfig,
    data_yaml: str | Path,
    *,
    log: Optional[LogFn] = None,
    epoch_cb: Optional[EpochCb] = None,
    cancel_event: Optional[threading.Event] = None,
) -> TrainResult:
    """启动一次训练。

    Args:
        cfg: 训练配置。
        data_yaml: 数据集 data.yaml 路径。
        log: 日志回调。
        epoch_cb: 每轮结束回调 ``(epoch, total_epochs, metrics)``。
        cancel_event: 取消事件; 置位后在下一轮回调处中断训练。
    """
    from ultralytics import YOLO  # 延迟导入重依赖

    logger = logging.getLogger("platform.train")
    data_path = paths.resolve_data_yaml(data_yaml)
    if not data_path.exists():
        return TrainResult(success=False, message=f"数据集配置不存在: {data_path}")

    model_arg = _resolve_model(cfg.model)
    project = cfg.project or str(paths.RUNS_DIR / "train")
    name = cfg.name or "exp"

    logger.info("训练开始 | 模型=%s | 数据=%s", model_arg, data_path)
    (log or (lambda m: None))(f"训练开始 | 模型={model_arg} | 数据={data_path}")

    model = YOLO(model_arg)
    kwargs = cfg.to_kwargs()
    kwargs.pop("data", None)
    kwargs.update(project=project, name=name, exist_ok=cfg.exist_ok)

    # 注册轮次回调: 上报进度 + 响应取消
    def _on_epoch_end(trainer: Any) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise KeyboardInterrupt("训练被用户取消")
        epoch = int(getattr(trainer, "epoch", 0)) + 1
        total = int(getattr(trainer, "epochs", cfg.epochs) or cfg.epochs)
        metrics: dict[str, float] = {}
        trainer_metrics = getattr(trainer, "metrics", None)
        if trainer_metrics is not None:
            vv = getattr(trainer_metrics, "results_dict", None)
            if isinstance(vv, dict):
                metrics = {str(k): _safe_float(v) for k, v in vv.items()}
        if epoch_cb is not None:
            epoch_cb(epoch, total, metrics)

    try:
        model.add_callback("on_train_epoch_end", _on_epoch_end)
    except Exception:
        pass

    try:
        results = model.train(data=str(data_path), **kwargs)
    except KeyboardInterrupt:
        return TrainResult(success=False, message="训练被用户取消",
                           save_dir=Path(project) / name)
    except Exception as e:  # noqa: BLE001
        logger.exception("训练失败")
        return TrainResult(success=False, message=f"训练异常: {e}")

    metrics = _extract_metrics(results)
    save_dir_raw = getattr(results, "save_dir", None)
    save_dir = Path(save_dir_raw) if save_dir_raw else Path(project) / name

    best_weight: Optional[Path] = None
    weights_dir = save_dir / "weights"
    if weights_dir.exists():
        candidate = weights_dir / "best.pt"
        best_weight = candidate if candidate.exists() else None

    overall = metrics.get("overall", {})
    logger.info("训练完成 | mAP50=%.4f", overall.get("metrics/mAP50(B)", math.nan))
    (log or (lambda m: None))(
        f"训练完成 | 目录={save_dir} | best={best_weight}")

    return TrainResult(
        success=True, save_dir=save_dir, best_weight=best_weight,
        metrics=metrics, message="训练完成",
    )
