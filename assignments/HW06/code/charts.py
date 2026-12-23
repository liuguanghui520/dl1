"""Plot only measurements saved by HW06, with the same labels as the data."""
from collections import Counter
from pathlib import Path
import csv
import os
import sys

HW = Path(__file__).resolve().parents[1]
SERIES = sys.argv[1]
ROOT = HW / "results" / SERIES
OUT = HW / "evidence" / SERIES
os.environ["MPLCONFIGDIR"] = str(HW / "private/runtime" / SERIES / "mpl")
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei"], "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#9CB4C6",
                     "text.color": "#12304A", "ytick.color": "#426079",
                     "xtick.color": "#12304A", "axes.labelcolor": "#12304A"})


def save(fig, name):
    OUT.mkdir(exist_ok=True, parents=True)
    dest = OUT / (name + ".png")
    with dest.open("xb") as img:
        fig.savefig(img, format="png", dpi=200, bbox_inches="tight")
    print(name, "saved")
    plt.close(fig)


def split():
    with (ROOT / "split/output/steps/step2_split/split_stats.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 40
    counts = Counter()
    for row in rows:
        counts[(row["chunk_size"], row["chunk_overlap"])] += int(row["块数"])
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E2EBF1")
    bars = ax.bar([f"{k} / {v}" for k,v in counts], counts.values(),
                  color=["#668ABC","#668ABC","#00746C","#668ABC"], width=.59)
    ax.bar_label(bars, padding=3)
    ax.set_ylim(0, max(counts.values()) * 1.21)
    ax.set_ylabel("总块数")
    ax.set_xlabel("块长上限 / 重叠字数")
    save(fig, "chunk_count")
    print(counts)


if __name__ == "__main__":
    split()
