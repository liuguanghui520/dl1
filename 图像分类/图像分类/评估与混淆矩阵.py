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
from sklearn.metrics import confusion_matrix

from torchvision import transforms


class SmallCNN(nn.Module):
    def __init__(self, n=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(32 * 8 * 8, 128), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(128, n))

    def forward(self, x):
        return self.classifier(self.features(x))


model_path = os.path.join(OUT, "small_cnn.pt")
if not os.path.exists(model_path):
    raise SystemExit("请先运行 训练小型CNN.py 生成 small_cnn.pt")

tf = transforms.Compose([transforms.ToTensor(),
                         transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
test_ds = CIFAR10(DATA, train=False, download=False, transform=tf)
idx = np.random.RandomState(1).choice(len(test_ds), 1000, replace=False)
loader = DataLoader(Subset(test_ds, idx), batch_size=256)

net = SmallCNN()
net.load_state_dict(torch.load(model_path))
net.eval()

ys, ps = [], []
with torch.no_grad():
    for x, y in loader:
        ps.append(net(x).argmax(1).numpy())
        ys.append(y.numpy())
y_true, y_pred = np.concatenate(ys), np.concatenate(ps)
acc = (y_true == y_pred).mean()
print("=" * 56)
print(f"测试准确率：{acc:.4f}")

cm = confusion_matrix(y_true, y_pred)
print("\n每一类的召回率：")
for i, c in enumerate(CLASSES):
    print(f"  {c:10s} {cm[i, i] / cm[i].sum():.3f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
im = ax[0].imshow(cm, cmap="Blues")
ax[0].set_xticks(range(10))
ax[0].set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=7)
ax[0].set_yticks(range(10))
ax[0].set_yticklabels(CLASSES, fontsize=7)
ax[0].set_title(f"混淆矩阵（acc={acc:.3f}）")
fig.colorbar(im, ax=ax[0], fraction=0.046)

ax[1].axis("off")
ax[1].set_title("易混淆的类别对")
pairs = []
for i in range(10):
    for j in range(10):
        if i != j:
            pairs.append((cm[i, j], CLASSES[i], CLASSES[j]))
pairs.sort(reverse=True)
for k, (n, a, b) in enumerate(pairs[:5], 1):
    ax[1].text(0.05, 0.85 - k * 0.15, f"{k}. {a} 被认成 {b}：{n} 次", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "混淆矩阵.png"), dpi=140)
print("\n已保存 outputs/混淆矩阵.png")
