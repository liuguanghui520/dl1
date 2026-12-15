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


import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False


class SmallCNN(nn.Module):
    def __init__(self, n=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(32 * 8 * 8, 128), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(128, n))

    def forward(self, x):
        return self.classifier(self.features(x))


tf = transforms.Compose([transforms.ToTensor(),
                         transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
train_ds = CIFAR10(DATA, train=True, download=False, transform=tf)
test_ds = CIFAR10(DATA, train=False, download=False, transform=tf)

# 用子集控制 CPU 训练时间
train_idx = np.random.RandomState(0).choice(len(train_ds), 6000, replace=False)
test_idx = np.random.RandomState(1).choice(len(test_ds), 1000, replace=False)
train_loader = DataLoader(Subset(train_ds, train_idx), batch_size=64, shuffle=True)
test_loader = DataLoader(Subset(test_ds, test_idx), batch_size=256)

net = SmallCNN()
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

train_acc, test_acc = [], []
t0 = time.time()
for epoch in range(3):
    net.train()
    correct = total = 0
    for x, y in train_loader:
        opt.zero_grad()
        out = net(x)
        loss = loss_fn(out, y)
        loss.backward()
        opt.step()
        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
    train_acc.append(correct / total)

    net.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in test_loader:
            out = net(x)
            correct += (out.argmax(1) == y).sum().item()
            total += y.numel()
    test_acc.append(correct / total)
    print(f"epoch {epoch + 1}: 训练准确率 {train_acc[-1]:.3f}，测试准确率 {test_acc[-1]:.3f}")

print(f"总耗时 {time.time() - t0:.1f}s（CPU，6000 张训练子集）")
torch.save(net.state_dict(), os.path.join(OUT, "small_cnn.pt"))

plt.figure(figsize=(5, 3))
plt.plot(range(1, 4), train_acc, "o-", label="train")
plt.plot(range(1, 4), test_acc, "s-", label="test")
plt.xlabel("epoch")
plt.ylabel("accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.title("小型 CNN 在 CIFAR-10 子集上的学习曲线")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "训练曲线.png"), dpi=140)
print("已保存 outputs/训练曲线.png、outputs/small_cnn.pt")
