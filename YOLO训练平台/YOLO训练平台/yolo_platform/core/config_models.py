# -*- coding: utf-8 -*-
"""训练 / 评估 / 推理配置数据模型。

采用普通 dataclass 实现, 默认值与常用 ultralytics 参数对齐;
``to_kwargs()`` 负责剔除 ``None`` 字段, 得到可直接传给 ``YOLO.train / val / predict`` 的字典。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional


def _clean(kwargs: dict[str, Any]) -> dict[str, Any]:
    """剔除 None 值与框架内部字段。"""
    framework_only = {"verbose", "model", "data", "source", "name", "project"}
    return {k: v for k, v in kwargs.items() if v is not None and k not in framework_only}


@dataclass
class TrainConfig:
    """训练配置。"""

    model: str = "yolo11n.pt"
    data: Optional[str] = None
    name: Optional[str] = None
    project: Optional[str] = None
    exist_ok: bool = False

    epochs: int = 100
    imgsz: int = 640
    batch: Any = 16
    workers: int = 8
    cache: Any = False
    device: Optional[Any] = None
    amp: bool = True
    seed: int = 0
    verbose: bool = True
    plots: bool = True
    val: bool = True
    save: bool = True
    save_period: int = -1

    patience: int = 100
    optimizer: str = "auto"
    lr0: float = 0.01
    lrf: float = 0.01
    momentum: float = 0.937
    weight_decay: float = 0.0005
    cos_lr: bool = False
    warmup_epochs: float = 3.0

    close_mosaic: int = 10
    multi_scale: bool = False
    fraction: float = 1.0
    freeze: Optional[Any] = None
    single_cls: bool = False

    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    degrees: float = 0.0
    translate: float = 0.1
    scale: float = 0.5
    shear: float = 0.0
    flipud: float = 0.0
    fliplr: float = 0.5
    mosaic: float = 1.0
    mixup: float = 0.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TrainConfig":
        valid = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in (d or {}).items() if k in valid})

    def to_kwargs(self) -> dict[str, Any]:
        return _clean(asdict(self))


@dataclass
class ValConfig:
    """评估(验证)配置。"""

    model: Optional[str] = None
    data: Optional[str] = None
    split: str = "val"
    conf: float = 0.001
    iou: float = 0.6
    imgsz: int = 640
    batch: Any = 16
    device: Optional[Any] = None
    workers: int = 8
    half: bool = True
    plots: bool = True
    max_det: int = 300
    save_json: bool = True
    project: Optional[str] = None
    name: Optional[str] = None
    exist_ok: bool = False
    verbose: bool = True

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ValConfig":
        valid = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in (d or {}).items() if k in valid})

    def to_kwargs(self) -> dict[str, Any]:
        return _clean(asdict(self))


@dataclass
class InferConfig:
    """推理配置。"""

    model: Optional[str] = None
    source: Optional[str] = None
    conf: float = 0.25
    iou: float = 0.7
    imgsz: int = 640
    max_det: int = 300
    device: Optional[Any] = None
    classes: Optional[list[int]] = None
    agnostic_nms: bool = False
    augment: bool = False
    save: bool = True
    project: Optional[str] = None
    name: Optional[str] = None
    exist_ok: bool = False
    verbose: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "InferConfig":
        valid = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in (d or {}).items() if k in valid})

    def to_predict_kwargs(self) -> dict[str, Any]:
        """逐帧 predict 允许的参数白名单。"""
        keep = ("conf", "iou", "imgsz", "max_det", "classes",
                "agnostic_nms", "augment", "device")
        return {k: v for k, v in asdict(self).items() if k in keep and v is not None}
