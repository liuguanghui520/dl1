"""从仓库根目录运行 python -m assignments.HW01.code.plot_loss 重绘实测曲线。"""

import csv
from math import isfinite
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / 'results'
EPOCHS = range(1, 13)
THRESHOLD = 0.20


def read_losses(stream):
    """核对原始 CSV 的列名、轮次与损失值，拒绝不完整的训练记录。"""
    rows = csv.reader(stream)
    if next(rows, None) != ['epoch', 'sigmoid', 'relu']:
        raise ValueError('需要 epoch,sigmoid,relu 三列')
    sigmoid, relu = [], []
    for epoch, left, right in rows:
        if int(epoch) != len(sigmoid) + 1:
            raise ValueError('轮次必须从 1 连续递增')
        a, b = float(left), float(right)
        if not all(isfinite(x) and x >= 0 for x in (a, b)):
            raise ValueError('训练损失必须是有限非负数')
        sigmoid.append(a)
        relu.append(b)
    if len(sigmoid) != len(EPOCHS):
        raise ValueError('需要完整的 12 轮记录')
    return sigmoid, relu


def first_hit(losses):
    return next((i for i, loss in enumerate(losses, 1) if loss <= THRESHOLD), None)


def plot_loss(sigmoid, relu, output):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.family': 'Microsoft YaHei', 'font.size': 11})
    fig, ax = plt.subplots(figsize=(7.2, 4.05), layout='constrained')
    fig.suptitle('MNIST 隐藏层激活函数与训练损失', fontsize=14, weight='bold', color='#1D2939')
    ax.set(xlabel='训练轮次（epoch）', ylabel='训练损失（交叉熵）', xticks=EPOCHS)
    ax.set_xlim(0.65, 12.35)
    ax.set_ylim(0, max(max(sigmoid), max(relu), THRESHOLD) * 1.07)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#9AA5B1')
    ax.tick_params(length=0, pad=6, colors='#344054')
    ax.grid(color='#E1E6EC', linewidth=0.6)
    ax.set_axisbelow(True)

    for name, losses, color, marker in [
        ('sigmoid', sigmoid, '#1361A6', 'o'),
        ('ReLU', relu, '#CB5700', 's'),
    ]:
        hit = first_hit(losses)
        status = f'第 {hit} 轮首次达标' if hit else '未达标'
        ax.plot(EPOCHS, losses, color=color, marker=marker, markersize=5,
                linewidth=2, label=f'{name} · {status}')
        if hit:
            # 外框标出首次达标的实测点。
            ax.plot(hit, losses[hit - 1], marker=marker, markersize=10,
                    markerfacecolor='none', markeredgewidth=1.4, color=color, zorder=3)

    ax.axhline(THRESHOLD, color='#697481', linestyle='--', linewidth=1.3,
               zorder=1.8, label=f'阈值 {THRESHOLD:.2f}')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncols=3,
              frameon=False, fontsize=10, columnspacing=1.4, handletextpad=0.6)
    fig.savefig(output, dpi=300, facecolor='white')
    plt.close(fig)


def main():
    with (RESULTS / '03-loss.csv').open(encoding='utf-8-sig', newline='') as stream:
        sigmoid, relu = read_losses(stream)
    plot_loss(sigmoid, relu, RESULTS / '03-loss.png')
    a, b = first_hit(sigmoid), first_hit(relu)
    print(f'首次达标轮次    sigmoid {a or "未达标"}    ReLU {b or "未达标"}')
    if a and b:
        print(f'轮次差（sigmoid − ReLU）为 {a - b} 轮')
    print(f'第 12 轮训练损失差（sigmoid − ReLU）为 {sigmoid[-1] - relu[-1]:.8f}')


if __name__ == '__main__':
    main()
