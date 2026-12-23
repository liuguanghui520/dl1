"""Compare matched SmallCNN runs and draw the single-image prediction from saved results."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

RESULTS = Path(__file__).resolve().parents[1] / "results"
NAMES = ("飞机", "汽车", "鸟", "猫", "鹿", "狗", "蛙", "马", "船", "卡车")


def load(case):
    return json.loads((RESULTS / case / "run.json").read_text("utf8"))


def matched_rows(a, b):
    for field in ("initial_sha256", "train_sha256", "test_sha256", "order_sha256",
                  "seed", "threads", "device", "torch", "torchvision"):
        if a[field] != b[field]:
            raise ValueError(f"两组 {field} 不一致")
    if (a["config"]["use_augment"] or b["config"] != dict(a["config"], use_augment=True)
            or len(a["history"]) != a["config"]["epochs"] or a["exit_code"] or b["exit_code"]):
        raise ValueError("训练参数或退出状态不符合对照要求")
    for n, (left, right) in enumerate(zip(a["history"], b["history"], strict=True), start=1):
        if left["epoch"] != n or right["epoch"] != n:
            raise ValueError("轮次不一致")
        yield [n, *[round(group[key] * 100, 4) for group in (left, right)
                     for key in ("train_acc", "test_acc")],
               round(100 * (right["test_acc"] - left["test_acc"]), 4)]


def compare():
    a, b = load("E03"), load("E90-1")
    rows = list(matched_rows(a, b))
    out = RESULTS / "E90-1"
    with (out / "comparison.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["epoch", "base_train_pct", "base_test_pct", "aug_train_pct",
                    "aug_test_pct", "test_difference_pp"])
        w.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.65), sharey=True, layout="constrained")
    x = [row[0] for row in rows]
    for i, (ax, title) in enumerate(zip(axes, ("训练准确率", "测试准确率"))):
        for j, (name, color) in enumerate((("无增强", "#1c537e"), ("有增强", "#b3451b"))):
            y = [row[1 + 2 * j + i] for row in rows]
            ax.plot(x, y, marker=["o", "s"][j], ms=7, color=color, label=name, lw=2.2)
            for xx, yy in zip(x, y):
                ax.annotate(f"{yy:.1f}%", (xx, yy), xytext=(0, [9, -17][j]),
                            textcoords="offset points", ha="center", fontsize=12, color=color)
        ax.set(xticks=x, xlabel="训练轮次", xlim=(0.75, 3.25), ylim=(18, 53))
        ax.set_title(title, fontsize=15)
        ax.set_yticks(list(range(20, 51, 10)), labels=[f"{n}%" for n in range(20, 51, 10)])
        ax.grid(axis="y", alpha=0.24)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper left", frameon=False, fontsize=11)
    fig.savefig(out / "comparison.png", dpi=170)
    plt.close(fig)


def prediction():
    run, out = load("E06"), RESULTS / "E06"
    labels = ("airplane", "automobile", "bird", "cat", "deer",
              "dog", "frog", "horse", "ship", "truck")
    log = (RESULTS.parent / "evidence/E06.txt").read_text("utf8")
    label = next(row.split("真实类别: ")[1] for row in log.splitlines() if "真实类别: " in row)
    truth = NAMES[labels.index(label)]
    y = np.arange(3)
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 2.55), width_ratios=(1, 2.5),
                                      layout="constrained")
    left.imshow(Image.open(out / "sample.png"), interpolation="nearest")
    left.set_axis_off()
    left.set_title(f"测试集 #{run['command'][-1]}   真值为{truth}", fontsize=14)
    values = [r["prob"] * 100 for r in run["scores"]]
    names = [NAMES[r["class_idx"]] + "  " + r["class_name"] for r in run["scores"]]
    right.barh(y, values, height=.52, color=["#1c537e", "#417899", "#6897b1"])
    right.set_yticks(y, names, fontsize=13)
    right.invert_yaxis()
    right.set_xlim(0, 44)
    right.set_xticks([])
    right.spines[:].set_visible(False)
    right.tick_params(length=0)
    for i, value in enumerate(values):
        right.text(value + .7, i, f"{value:.2f}%", va="center", fontsize=13)
    fig.savefig(out / "top3.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    compare()
    prediction()
