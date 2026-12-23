"""第三题。在仓库根目录运行 python -m assignments.HW01.code.train_activations。

按提示在本地输入两位种子。复跑用 --output 指定新的 CSV 路径。
"""

import argparse
import csv
import platform
import sys
from copy import deepcopy
from getpass import getpass
from pathlib import Path
from time import perf_counter

import torch
import torchvision
from torch import nn

HW_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = HW_DIR / 'results' / '03-loss.csv'
EPOCHS = 12
BATCH_SIZE = 128
LEARNING_RATE = 0.001


def read_seed():
    # 交互时隐藏输入，管道中只读一行，不在命令行或日志中留下种子。
    try:
        value = getpass('请输入两位种子（不回显）: ') if sys.stdin.isatty() else input()
    except EOFError:
        raise SystemExit('未提供种子。') from None
    if len(value) != 2 or not value.isascii() or not value.isdigit():
        raise SystemExit('种子须为两位数字。')
    return int(value)


def load_training_data():
    train = torchvision.datasets.MNIST(HW_DIR / 'data', train=True, download=False)
    if train.data.shape != (60000, 28, 28) or train.targets.shape != (60000,):
        raise ValueError('MNIST 训练集形状异常。')
    images = train.data.flatten(1).to(torch.float32).div_(255)
    return images, train.targets


def make_models(seed):
    torch.manual_seed(seed)
    sigmoid = nn.Sequential(
        nn.Linear(784, 128, dtype=torch.float32),
        nn.Sigmoid(),
        nn.Linear(128, 10, dtype=torch.float32),
    )
    relu = deepcopy(sigmoid)
    relu[1] = nn.ReLU()
    for left, right in zip(sigmoid.parameters(), relu.parameters(), strict=True):
        if not torch.equal(left, right) or left.data_ptr() == right.data_ptr():
            raise RuntimeError('两组参数必须初值相同、存储独立。')
    return sigmoid, relu


def train_epoch(images, labels, models, optimizers, generator):
    order = torch.randperm(len(images), generator=generator)
    totals = [0.0, 0.0]
    count = 0
    for indices in order.split(BATCH_SIZE):
        # 每批只取一次数据，两组依次用相同的输入和标签更新。
        x, y = images[indices], labels[indices]
        for i, (model, optimizer) in enumerate(zip(models, optimizers, strict=True)):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x), y)
            totals[i] += loss.item() * len(y)  # 更新前的批均值按实际样本数加权
            loss.backward()
            optimizer.step()
        count += len(y)
    return totals[0] / count, totals[1] / count, count


def main():
    parser = argparse.ArgumentParser(description='MNIST 隐藏层激活函数对照')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT, help='新的 CSV 路径')
    output = parser.parse_args().output.resolve()
    if output.exists():
        parser.error('文件已存在，请用 --output 指定新路径。')
    root = HW_DIR.parents[1]
    display = output.relative_to(root).as_posix() if output.is_relative_to(root) else output.name

    seed = read_seed()
    torch.set_num_threads(4)
    models = make_models(seed)
    # 生成排列的随机数流独立于模型初始化，跨轮连续使用。
    generator = torch.Generator().manual_seed(seed)
    optimizers = [torch.optim.Adam(m.parameters(), lr=LEARNING_RATE) for m in models]
    images, labels = load_training_data()

    print(f'Python {platform.python_version()} | torch {torch.__version__} | '
          f'torchvision {torchvision.__version__}')
    print(f'CPU | threads={torch.get_num_threads()} | float32 | seed set locally')
    print(f'MNIST offline | train={len(images)} | test unused | flatten, pixels / 255')
    print('784 -> 128 -> 10, bias=True | Sigmoid vs ReLU | cross entropy on logits')
    print(f'Adam lr={LEARNING_RATE} | batch={BATCH_SIZE} | keep last | epochs={EPOCHS}')
    print('Equal independent initial parameters verified | shared batch order')
    print('epoch    sigmoid_loss    relu_loss    samples', flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['epoch', 'sigmoid', 'relu'])
        start = perf_counter()
        for epoch in range(1, EPOCHS + 1):
            sigmoid, relu, count = train_epoch(images, labels, models, optimizers, generator)
            writer.writerow([epoch, sigmoid, relu])
            stream.flush()
            print(f'{epoch:5d}    {sigmoid:12.8f}   {relu:10.8f}    {count:7d}', flush=True)
        elapsed = perf_counter() - start
    print(f'Training time (both models) = {elapsed:.2f} s | CSV = {display}')


if __name__ == '__main__':
    main()
