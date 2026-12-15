# -*- coding: utf-8 -*-
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
import torchvision.transforms as T
from torchvision.datasets import CIFAR10

from cls_platform.core.paths import DATA_DIR as DATA, OUTPUTS_DIR as OUT

os.makedirs(OUT, exist_ok=True)

train = CIFAR10(DATA, train=True, download=False)
pil_img = train[7][0]          # 注意：是 PIL Image，不是 ndarray
print("=" * 56)
print("数据增强：在不改变语义的前提下制造更多训练样本")
print("transform 的输入必须是 PIL 图像或 Tensor，直接用 ndarray 会报错")

ops = [
    ("原图", None),
    ("水平翻转", T.RandomHorizontalFlip(p=1.0)),
    ("裁剪+翻转", T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(p=1.0)])),
    ("颜色抖动", T.ColorJitter(0.4, 0.4, 0.4)),
    ("旋转 15 度", T.RandomRotation(15)),
]

fig, axes = plt.subplots(1, len(ops) + 1, figsize=(11, 2.4))
axes[0].imshow(pil_img)
axes[0].set_title("原图", fontsize=9)
axes[0].axis("off")

for ax, (name, tf) in zip(axes[1:], ops[1:]):
    ax.imshow(tf(pil_img))
    ax.set_title(name, fontsize=9)
    ax.axis("off")

# 随机擦除作用在 Tensor 上
t = T.Compose([T.ToTensor(), T.RandomErasing(p=1.0, scale=(0.08, 0.15))])(pil_img)
axes[-1].imshow(t.permute(1, 2, 0).numpy())
axes[-1].set_title("随机擦除", fontsize=9)
axes[-1].axis("off")

fig.tight_layout()
fig.savefig(os.path.join(OUT, "数据增强.png"), dpi=140)
print("已保存 outputs/数据增强.png")
print("注意：翻转会改变左右语义（如“左转”变“右转”），方向敏感任务要慎用。")
