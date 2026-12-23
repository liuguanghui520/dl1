"""Render current run excerpts. Input is the local log, not a library sample."""
import argparse
import csv
import json
import re
import shutil

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from capture_log import HOME, PROJECT, OUT, render, redact

LOG = HOME / "private/logs"
RESULTS = HOME / "results"
TRAIN = PROJECT / "runs/train/hw04_full"


def lines(name):
    rows = (LOG / (name+".log")).read_text(encoding="utf-8-sig").splitlines()
    return [redact(row.strip()) for row in rows if row.strip() and not re.search(r"AppData|[a-z]:\\Windows", row, re.I)]


def head(rows, starts):
    return "\n".join(row for row in rows if row.startswith(starts))


def start():
    group, check = lines("group"), lines("quality")
    render("02_grouped.png", "group.log / quality.log", "\n".join(group+[""]+check), columns=77)
    smoke = lines("smoke")
    render("03_smoke.png", "smoke.log",
           head(smoke, ("python ", "Using 30", "[epoch]", "最佳权重", "Precision", "Recall",
                        "mAP50", "[结论]", "exit=")), columns=74)


def training():
    log = lines("full")
    assert "exit=0" in log[-1]
    run = TRAIN / "results.csv"
    shutil.copyfile(run, RESULTS / "train.csv")
    with run.open(encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp))
    epochs = [int(r["epoch"]) for r in rows]
    assert epochs == list(range(1, 16))
    columns = ["train/box_loss", "train/cls_loss", "train/dfl_loss", "metrics/mAP50(B)",
               "metrics/mAP50-95(B)"]
    text = [log[0], "runs/train/hw04_full/results.csv", "epoch   box_loss  cls_loss  dfl_loss    mAP50   mAP50-95"]
    for i, row in enumerate(rows, 1):
        text.append(f"{i:>5}"+"".join(f"{row[col]:>10}" for col in columns))
    render("03_epochs.png", "full.log / results.csv", "\n".join(text), columns=71,
           subtitle="训练命令及逐轮实测列")
    files = TRAIN / "weights"
    items = ["  "+p.name+"    "+format(p.stat().st_size, ",")+" B" for p in sorted(files.glob("*.pt"))]
    assert {"best.pt","last.pt"} <= {p.name for p in files.glob("*.pt")}
    metrics = head(log, ("python ", "Using 749", "Precision", "Recall", "mAP50", "最佳权重",
                         "[结论]", "exit="))
    render("03_best.png", "full.log / weights", metrics+"\n\nruns/train/hw04_full/weights/\n" +
           "\n".join(items), columns=76, subtitle="训练摘要与权重目录实测")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.45), layout="constrained")
    for ax, names, title in [(axes[0], ["Box", "Classification", "DFL"], "Training loss"),
                             (axes[1], ["mAP50", "mAP50-95"], "Validation accuracy")]:
        for name, col, color in zip(names, columns if ax is axes[0] else columns[3:],
                                    ["#13578c", "#b4421e", "#008471"]):
            ax.plot(epochs, [float(row[col]) for row in rows], linewidth=2,
                    marker="o", ms=3.3, label=name, color=color)
        ax.set(xlabel="Epoch", title=title, xlim=(1, 15))
        ax.set_xticks(range(1, 16, 2))
        ax.grid(axis="y", alpha=.25)
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.legend(frameon=False, fontsize=9, loc="upper right" if ax is axes[0] else "lower right")
        ax.spines[["right", "top"]].set_visible(False)
    axes[1].set_ylim(0, 1)
    fig.savefig(OUT / "03_curves.png", dpi=200)
    plt.close(fig)


def evaluation():
    for part in ("val", "test"):
        data = PROJECT / ("runs/val/hw04_export_"+part)
        for file, name in [("metrics.json", "metrics_"+part+".json"), ("PR_curve.png", "04_pr_"+part+".png")]:
            shutil.copyfile(data/file, (OUT if name.endswith(".png") else RESULTS)/name)
        rows = lines("export_"+part)
        idx = next(i for i, s in enumerate(rows) if s.startswith("Class ") and "AP50-95" in s)
        render("04_"+part+".png", "evaluate_export.py / "+part, "\n".join([rows[0]]+rows[idx:]),
               columns=82)
    text = []
    for part in ("val", "test"):
        rows = lines("eval_"+part)
        text.append(rows[0])
        text.extend(rows[rows.index("== 总体指标 =="):])
        text.append("")
    render("04_lab.png", "lab4_eval.py", "\n".join(text), columns=76)


def inference():
    txt = []
    for key in ("infer25", "infer50"):
        rows = lines(key)
        txt += [rows[0], *rows[rows.index("== 推理统计 =="):], ""]
    render("05_counts.png", "lab5_infer.py", "\n".join(txt), columns=74)
    proof = lines("cli_check")
    render("05_cli.png", "hw04_cli.py", "\n".join(proof), columns=77, subtitle="命令与 JSON 字段核验")


if __name__ == "__main__":
    steps = {"start": start, "training": training, "evaluation": evaluation, "inference": inference}
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=steps)
    steps[parser.parse_args().step]()
