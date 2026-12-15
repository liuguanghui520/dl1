# -*- coding: utf-8 -*-
"""网络结构: 小型 CNN(SmallCNN) 与 ResNet18(自实现 BasicBlock 残差块)。

- ``SmallCNN``: 对应示例脚本的两层卷积小网络, CPU 上可快速训练;
- ``ResNet18``: 按课件残差结构实现, BasicBlock 主分支两层 3×3 卷积 + shortcut 捷径分支,
  输入输出特征图 shape 不一致时用 1×1 卷积对齐(虚线残差结构)。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from . import paths


class SmallCNN(nn.Module):
    """两层卷积块 + 全连接分类头的小型 CNN(教学基线模型)。"""

    def __init__(self, num_classes: int = paths.NUM_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 128), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class BasicBlock(nn.Module):
    """ResNet18/34 使用的两层 3×3 残差块(Expansion=1)。"""

    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

        # shortcut 捷径分支: 维度 / 尺寸不一致时用 1×1 卷积对齐(虚线残差)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)   # 主分支 + 捷径分支后再激活
        return self.relu(out)


class ResNet18(nn.Module):
    """面向 32×32 CIFAR 的 ResNet18( stem 不下采样, 避免特征图过早缩小)。"""

    def __init__(self, num_classes: int = paths.NUM_CLASSES) -> None:
        super().__init__()
        self.in_planes = 64
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)

    def _make_layer(self, planes: int, blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (blocks - 1)
        layers: list[nn.Module] = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x).flatten(1)
        return self.fc(x)


def build_model(name: str, num_classes: int = paths.NUM_CLASSES) -> nn.Module:
    """按名称构建模型: ``smallcnn`` / ``resnet18``。"""
    key = name.lower()
    if key in ("smallcnn", "small_cnn", "cnn"):
        return SmallCNN(num_classes)
    if key == "resnet18":
        return ResNet18(num_classes)
    raise ValueError(f"未知模型: {name} (可选: smallcnn / resnet18)")


def count_parameters(model: nn.Module) -> int:
    """统计可训练参数数量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
