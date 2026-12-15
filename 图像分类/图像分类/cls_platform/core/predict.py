# -*- coding: utf-8 -*-
"""单图推理: 加载模型对一张图片做 Top-K 类别预测。"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from . import paths
from .evaluator import load_model

LogFn = Callable[[str], None]


def predict_image(model: torch.nn.Module, image: Image.Image,
                  device: torch.device, topk: int = 3) -> list[dict]:
    """对单张 PIL 图做前向, 返回 Top-K 预测 ``[{class_name, class_idx, prob}]``。"""
    tf = transforms.Compose([
        transforms.Resize((paths.IMAGE_SIZE, paths.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(paths.MEAN, paths.STD),
    ])
    x = tf(image).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        prob = F.softmax(model(x), dim=1).cpu().numpy()[0]
    order = np.argsort(prob)[::-1][:topk]
    return [{"class_name": paths.CLASSES[int(i)], "class_idx": int(i),
             "prob": float(prob[i])} for i in order]


@dataclass
class PredictResult:
    success: bool
    predictions: list[dict] = field(default_factory=list)
    image: Optional[np.ndarray] = None
    message: str = ""


def run_predict(
    *,
    model_name: str = "smallcnn",
    weight_path: Optional[str | Path] = None,
    image_path: Optional[str | Path] = None,
    image: Optional[Image.Image] = None,
    topk: int = 3,
    device: Optional[torch.device] = None,
    cb: Optional[dict[str, Any]] = None,
) -> PredictResult:
    """对单张图片推理。优先使用传入的 ``image``, 否则从 ``image_path`` 读取。"""
    cb = cb or {}
    log: LogFn = cb.get("log", lambda m: None)
    device = device or torch.device("cpu")

    weight_path = Path(weight_path) if weight_path else paths.model_path(model_name)
    if not weight_path.exists():
        return PredictResult(success=False,
                             message=f"权重不存在: {weight_path}(请先训练)")

    try:
        if image is None:
            if not image_path:
                return PredictResult(success=False, message="未提供图片")
            image = Image.open(image_path).convert("RGB")

        model = load_model(model_name, weight_path, device)
        preds = predict_image(model, image, device, topk=topk)
        arr = np.asarray(image.resize((paths.IMAGE_SIZE, paths.IMAGE_SIZE)),
                         dtype=np.float32) / 255.0
        for p in preds:
            log(f"  {p['class_name']:10s} {p['prob']:.3f}")
        return PredictResult(success=True, predictions=preds, image=arr,
                             message="预测完成")
    except Exception as e:  # noqa: BLE001
        return PredictResult(success=False, message=f"预测失败: {e}")
