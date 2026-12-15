# -*- coding: utf-8 -*-
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10

from cls_platform.core.paths import DATA_DIR as DATA, OUTPUTS_DIR as OUT

os.makedirs(OUT, exist_ok=True)
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

train = CIFAR10(DATA, train=True, download=False)
test = CIFAR10(DATA, train=False, download=False)
print("=" * 56)
print(f"训练集 {len(train)} 张，测试集 {len(test)} 张，共 {len(CLASSES)} 类")
print("每张图 32×32×3，类别：", CLASSES)

labels = np.array(train.targets)
counts = np.bincount(labels, minlength=10)
print("\n各类别样本数：", dict(zip(CLASSES, counts.tolist())))

fig = plt.figure(figsize=(10, 4))
ax1 = fig.add_subplot(1, 2, 1)
ax1.bar(range(10), counts)
ax1.set_xticks(range(10))
ax1.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8)
ax1.set_title("类别分布：每类各 5000 张")
ax1.set_ylabel("样本数")

for i in range(10):
    ax = fig.add_subplot(3, 8, 16 + i) if i < 8 else None
    if i < 8:
        ax.imshow(np.array(train[i * 500][0]))
        ax.set_title(CLASSES[train[i * 500][1]][:5], fontsize=6)
        ax.axis("off")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "数据分布.png"), dpi=140)

# 单独的样本网格
grid = np.zeros((32 * 2, 32 * 5, 3), np.uint8)
for i in range(10):
    im = np.array(train[i * 500][0])
    r, c = divmod(i, 5)
    grid[r * 32:(r + 1) * 32, c * 32:(c + 1) * 32] = im
from PIL import Image
Image.fromarray(grid).resize((320, 128), Image.NEAREST).save(os.path.join(OUT, "样本网格.png"))
print("\n已保存 outputs/数据分布.png、outputs/样本网格.png")
