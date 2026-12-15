# -*- coding: utf-8 -*-
"""模型训练与评估循环。

业务函数签名约定(供 GUI Worker / 命令行脚本复用)::

    def train_model(cb: dict[str, Callable], cancel: threading.Event, **kw) -> TrainResult

``cb`` 含 ``log``、``progress`` 回调; ``cancel`` 为取消事件。
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import dataset, paths
from .models import build_model, count_parameters

LogFn = Callable[[str], None]
ProgressFn = Callable[[int, int], None]


def get_device(force_cpu: bool = True) -> torch.device:
    """选择计算设备; 默认 CPU(教学环境无 GPU)。"""
    if not force_cpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _noop(_msg: str) -> None:
    return None


def train_one_epoch(model: nn.Module, loader: DataLoader, opt: torch.optim.Optimizer,
                    loss_fn: nn.Module, device: torch.device,
                    cb: dict[str, Any], cancel: threading.Event) -> dict:
    """训练一个 epoch, 返回 ``{loss, acc}``。"""
    model.train()
    running = 0.0
    correct = total = 0
    for batch_idx, (x, y) in enumerate(loader):
        if cancel.is_set():
            break
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        opt.step()
        running += loss.item() * y.numel()
        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
        if "progress" in cb:
            cb["progress"](batch_idx + 1, len(loader))
    return {"loss": running / max(total, 1), "acc": correct / max(total, 1)}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module,
             device: torch.device) -> dict:
    """在验证 / 测试集上评估, 返回 ``{loss, acc}``。"""
    model.eval()
    running = 0.0
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = loss_fn(out, y)
        running += loss.item() * y.numel()
        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
    return {"loss": running / max(total, 1), "acc": correct / max(total, 1)}


@dataclass
class TrainResult:
    """训练结果。"""
    success: bool
    model_name: str = ""
    history: list[dict] = field(default_factory=list)
    best_acc: float = 0.0
    model_path: Optional[Path] = None
    num_params: int = 0
    message: str = ""


def train_model(
    *,
    model_name: str = "smallcnn",
    epochs: int = 3,
    batch_size: int = 64,
    lr: float = 1e-3,
    train_size: Optional[int] = 6000,
    test_size: Optional[int] = 1000,
    use_augment: bool = False,
    seed: int = 0,
    save_model: bool = True,
    force_cpu: bool = True,
    cb: Optional[dict[str, Any]] = None,
    cancel: Optional[threading.Event] = None,
) -> TrainResult:
    """训练指定模型并记录学习曲线。

    Args:
        model_name: ``smallcnn`` / ``resnet18``。
        epochs: 训练轮数。
        batch_size: 训练批大小。
        lr: 学习率(Adam)。
        train_size / test_size: 子集规模(``None`` 表示用全量)。
        use_augment: 训练集是否启用数据增强。
        seed: 子集抽样随机种子。
        save_model: 是否把权重保存到 ``outputs/models/``。
        force_cpu: 强制使用 CPU。
        cb: ``{"log": fn, "progress": fn}`` 回调。
        cancel: 取消事件, 在 epoch 边界检查。
    """
    cb = cb or {}
    log: LogFn = cb.get("log", _noop)
    cancel = cancel or threading.Event()
    paths.ensure_dirs()

    try:
        device = get_device(force_cpu)
        log(f"设备: {device} | 模型: {model_name} | 增强: {use_augment}")

        train_tf = dataset.build_transform(train=True, use_augment=use_augment)
        test_tf = dataset.build_transform(train=False, use_augment=False)
        train_ds = dataset.load_cifar10(train=True, transform=train_tf)
        test_ds = dataset.load_cifar10(train=False, transform=test_tf)
        train_loader, test_loader, _, _ = dataset.build_loaders(
            train_ds, test_ds, train_size=train_size, test_size=test_size,
            batch_size=batch_size, seed=seed)
        log(f"训练子集 {len(train_loader.dataset)} 张, 测试子集 "
            f"{len(test_loader.dataset)} 张, batch={batch_size}")

        model = build_model(model_name, paths.NUM_CLASSES).to(device)
        n_params = count_parameters(model)
        log(f"可训练参数: {n_params:,}")

        opt = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()

        history: list[dict] = []
        best_acc = 0.0
        t0 = time.time()
        for epoch in range(1, epochs + 1):
            if cancel.is_set():
                log("已被用户取消。")
                break
            tr = train_one_epoch(model, train_loader, opt, loss_fn, device, cb, cancel)
            te = evaluate(model, test_loader, loss_fn, device)
            history.append({
                "epoch": epoch,
                "train_acc": tr["acc"], "train_loss": tr["loss"],
                "test_acc": te["acc"], "test_loss": te["loss"],
            })
            best_acc = max(best_acc, te["acc"])
            log(f"epoch {epoch}/{epochs}: 训练 acc {tr['acc']:.3f} loss {tr['loss']:.3f} | "
                f"测试 acc {te['acc']:.3f} loss {te['loss']:.3f}")

        elapsed = time.time() - t0
        model_path: Optional[Path] = None
        if save_model and history:
            model_path = paths.model_path(model_name)
            torch.save(model.state_dict(), model_path)
            log(f"权重已保存: {model_path}")

        log(f"训练结束, 最佳测试准确率 {best_acc:.4f}, 耗时 {elapsed:.1f}s")
        return TrainResult(
            success=True, model_name=model_name, history=history,
            best_acc=best_acc, model_path=model_path, num_params=n_params,
            message=f"最佳测试准确率 {best_acc:.4f}")
    except Exception as e:  # noqa: BLE001
        return TrainResult(success=False, model_name=model_name, message=f"训练失败: {e}")
