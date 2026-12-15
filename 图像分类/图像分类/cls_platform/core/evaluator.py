# -*- coding: utf-8 -*-
"""模型评估: 前向预测、混淆矩阵、每类召回率与易混淆类别对。"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Subset

from . import dataset, paths
from .models import build_model

LogFn = Callable[[str], None]


def load_model(model_name: str, weight_path: str | Path,
               device: torch.device) -> nn.Module:
    """构建模型并加载权重。"""
    model = build_model(model_name, paths.NUM_CLASSES).to(device)
    state = torch.load(weight_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def collect_predictions(model: nn.Module, loader, device: torch.device
                        ) -> tuple[np.ndarray, np.ndarray]:
    """遍历 DataLoader, 返回 ``(y_true, y_pred)`` 两个一维 ndarray。"""
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device)
        pred = model(x).argmax(1).cpu().numpy()
        ps.append(pred)
        ys.append(np.asarray(y))
    return np.concatenate(ys), np.concatenate(ps)


def analyze(y_true: np.ndarray, y_pred: np.ndarray,
            classes: Optional[list[str]] = None) -> dict:
    """计算准确率、混淆矩阵、每类召回率与 Top 易混淆类别对。"""
    classes = classes or paths.CLASSES
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    acc = float((y_true == y_pred).mean())
    per_class_recall = [
        float(cm[i, i] / cm[i].sum()) if cm[i].sum() > 0 else 0.0
        for i in range(len(classes))
    ]
    pairs: list[tuple[int, str, str, int]] = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j:
                pairs.append((int(cm[i, j]), classes[i], classes[j], int(cm[i, j])))
    pairs.sort(key=lambda t: t[3], reverse=True)
    return {"acc": acc, "confusion": cm, "per_class_recall": per_class_recall,
            "top_pairs": pairs}


@dataclass
class EvalResult:
    """评估结果。"""
    success: bool
    model_name: str = ""
    acc: float = 0.0
    per_class_recall: list[float] = field(default_factory=list)
    confusion: Optional[np.ndarray] = None
    top_pairs: list[tuple[int, str, str, int]] = field(default_factory=list)
    report: str = ""
    message: str = ""


def run_evaluate(
    *,
    model_name: str = "smallcnn",
    weight_path: Optional[str | Path] = None,
    test_size: Optional[int] = 1000,
    seed: int = 1,
    device: Optional[torch.device] = None,
    cb: Optional[dict[str, Any]] = None,
    cancel: Optional[threading.Event] = None,
) -> EvalResult:
    """加载权重并在测试子集上评估。

    Args:
        model_name: 模型名(需与训练时一致)。
        weight_path: 权重路径; 缺省取 ``outputs/models/<name>.pt``。
        test_size: 测试子集规模。
        seed: 子集抽样种子。
        cb: ``{"log": fn}`` 回调。
    """
    cb = cb or {}
    log: LogFn = cb.get("log", lambda m: None)
    device = device or torch.device("cpu")

    weight_path = Path(weight_path) if weight_path else paths.model_path(model_name)
    if not weight_path.exists():
        return EvalResult(success=False, model_name=model_name,
                          message=f"权重不存在: {weight_path}(请先训练)")

    try:
        test_tf = dataset.build_transform(train=False, use_augment=False)
        test_ds = dataset.load_cifar10(train=False, transform=test_tf)
        te_idx = dataset.subset_indices(len(test_ds), test_size, seed=seed)
        test_sub = Subset(test_ds, te_idx.tolist())
        test_loader = DataLoader(test_sub, batch_size=256, shuffle=False)

        model = load_model(model_name, weight_path, device)
        y_true, y_pred = collect_predictions(model, test_loader, device)
        stats = analyze(y_true, y_pred)

        lines = [f"测试准确率: {stats['acc']:.4f}", "每一类召回率:"]
        for c, r in zip(paths.CLASSES, stats["per_class_recall"]):
            lines.append(f"  {c:10s} {r:.3f}")
        report = "\n".join(lines)
        log(report)

        return EvalResult(
            success=True, model_name=model_name, acc=stats["acc"],
            per_class_recall=stats["per_class_recall"],
            confusion=stats["confusion"], top_pairs=stats["top_pairs"],
            report=report, message="评估完成")
    except Exception as e:  # noqa: BLE001
        return EvalResult(success=False, model_name=model_name, message=f"评估失败: {e}")
