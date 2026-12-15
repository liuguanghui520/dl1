# -*- coding: utf-8 -*-
"""推理服务: 加载 YOLO 模型, 对图片 / 图片目录 / 视频 / 摄像头 / 流逐帧检测。

- 逐帧调用 ``model()``, 用结果自带的 ``plot()`` 绘制标注框;
- 通过回调把标注帧、进度、统计信息交给上层(Qt 界面);
- 支持程序化取消(逐帧检查取消事件)。
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from . import paths
from .config_models import InferConfig

LogFn = Callable[[str], None]
FrameCb = Callable[[Any], None]
ProgressCb = Callable[[int, int], None]

VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm")


@dataclass
class InferResult:
    success: bool
    output_dir: Optional[Path] = None
    stats: dict[str, Any] = field(default_factory=dict)
    message: str = ""


def _classify_source(source: str) -> str:
    s = source.strip()
    if s.isdigit():
        return "camera"
    p = Path(s)
    if p.is_dir():
        return "images"
    if p.exists():
        if p.suffix.lower() in VIDEO_EXT:
            return "video"
        return "image"
    return "stream"  # URL / RTSP / 其它可被 ultralytics 识别的源


def _count_images(source_dir: Path) -> int:
    return sum(1 for p in source_dir.rglob("*")
               if p.suffix.lower() in paths.IMAGE_EXTENSIONS)


def run_inference(
    cfg: InferConfig,
    weights: str | Path,
    *,
    log: Optional[LogFn] = None,
    frame_cb: Optional[FrameCb] = None,
    progress_cb: Optional[ProgressCb] = None,
    cancel_event: Optional[threading.Event] = None,
) -> InferResult:
    """执行一次推理。"""
    from ultralytics import YOLO

    logger = logging.getLogger("platform.infer")
    source = (cfg.source or "").strip()
    if not source:
        return InferResult(success=False, message="未指定推理输入源")

    weights = Path(weights)
    if not weights.exists():
        candidate = paths.WEIGHTS_DIR / str(weights)
        weights = candidate if candidate.exists() else Path(str(weights))

    source_type = _classify_source(source)
    project = cfg.project or str(paths.RUNS_DIR / "infer")
    name = cfg.name or "predict"

    logger.info("推理开始 | 权重=%s | 源=%s (%s)", weights, source, source_type)
    (log or (lambda m: None))(f"推理开始 | 源={source} | 类型={source_type}")

    model = YOLO(str(weights))
    names: dict[int, str] = dict(model.names or {})

    predict_kwargs = cfg.to_predict_kwargs()
    predict_kwargs.update(
        stream=True,
        save=cfg.save,
        project=project,
        name=name,
        exist_ok=cfg.exist_ok,
        verbose=cfg.verbose,
    )

    total = -1
    if source_type == "images":
        total = _count_images(Path(source))

    stats = {"frames": 0, "detections": 0, "per_class": {},
             "infer_time_sec": 0.0, "avg_fps": 0.0, "current_fps": 0.0}
    per_class: dict[str, int] = {}

    t_start = time.perf_counter()
    last_t = t_start
    interrupted = False

    try:
        results = model(source, **predict_kwargs)
        for result in results:
            if cancel_event is not None and cancel_event.is_set():
                interrupted = True
                break

            boxes = result.boxes
            n = 0 if boxes is None else len(boxes)
            stats["detections"] += n
            if n:
                cls_ids = boxes.cls.int().cpu().tolist()
                for cid in cls_ids:
                    cname = names.get(cid, str(cid))
                    per_class[cname] = per_class.get(cname, 0) + 1

            annotated = result.plot()
            stats["frames"] += 1

            now = time.perf_counter()
            stats["current_fps"] = 1.0 / max(now - last_t, 1e-6)
            last_t = now

            if frame_cb is not None:
                frame_cb(annotated)
            if progress_cb is not None:
                progress_cb(stats["frames"], total)
    except Exception as e:  # noqa: BLE001
        logger.exception("推理失败")
        return InferResult(success=False, message=f"推理异常: {e}", stats=stats)

    elapsed = time.perf_counter() - t_start
    stats["infer_time_sec"] = round(elapsed, 4)
    stats["avg_fps"] = round(stats["frames"] / elapsed, 2) if elapsed > 0 else 0.0
    stats["per_class"] = dict(per_class)

    # 定位实际输出目录: 优先取 predictor 真实 save_dir(目录重名时 ultralytics
    # 会自动追加 -2 等后缀), 其次取生成器对象属性, 最后回退到 project/name。
    output_dir: Optional[Path] = None
    predictor = getattr(model, "predictor", None)
    save_dir_raw = getattr(predictor, "save_dir", None) if predictor else None
    if not save_dir_raw:
        save_dir_raw = getattr(results, "save_dir", None)
    if save_dir_raw:
        output_dir = Path(save_dir_raw)
    else:
        output_dir = Path(project) / name

    if interrupted:
        (log or (lambda m: None))("推理被用户提前结束")
    logger.info("推理结束 | 帧=%d | 检测=%d | FPS=%.1f",
                stats["frames"], stats["detections"], stats["avg_fps"])
    (log or (lambda m: None))(
        f"推理结束 | 帧={stats['frames']} | 检测={stats['detections']} | "
        f"平均FPS={stats['avg_fps']} | 输出={output_dir}")

    return InferResult(success=True, output_dir=output_dir, stats=stats,
                       message="推理完成" if not interrupted else "推理被提前结束")
