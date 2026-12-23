"""HW04 拓展 5：同次 YOLO 评估导出可核查的 COCO 检测记录和静态 PR 曲线。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re

import numpy as np
import yaml
from PIL import Image

PROJECT = Path(__file__).resolve().parents[3] / "YOLO训练平台" / "YOLO训练平台"
OUTPUT = PROJECT / "runs" / "val"


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


def output_dir(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", name) or Path(name).is_reserved():
        raise ValueError("请使用新的实验名，仅支持英文字母、数字、下划线和连字符")
    path = OUTPUT / name
    if path.resolve() != path or path.exists():
        raise ValueError(f"拒绝覆盖已有目录或写入重定向目录：{name}")
    return path


def read_split(data, split):
    """仅接受实验 1 的本地目录结构，不允许 YAML 触发数据下载。"""
    config = yaml.safe_load(data.read_text(encoding="utf-8"))
    if "download" in config or "path" in config:
        raise ValueError("请使用实验 1 生成的相对路径 YAML")
    for key in ("train", "val", "test"):
        if config.get(key) != f"images/{key}" or not (data.parent / config[key]).is_dir():
            raise ValueError(f"无效的本地划分：{key}")
    names = config["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    if set(names) != set(range(config["nc"])):
        raise ValueError("类别编号必须从 0 连续排列")
    images = {}
    files = sorted((data.parent / config[split]).glob("*"), key=lambda p: p.name)
    for path in files:
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            with Image.open(path) as image:
                images[path.name] = dict(id=len(images) + 1, file_name=path.name,
                                         width=image.width, height=image.height)
    if not images:
        raise ValueError("划分中没有图像")
    return names, images


def coco_row(image, cls, xyxy, score):
    x, y, xmax, ymax = xyxy
    if xmax <= x or ymax <= y:  # 映射回原图后完全落在填充区的框
        return None
    return dict(image_id=image["id"], category_id=int(cls) + 1,
                bbox=[x, y, xmax - x, ymax - y], score=score)


def audit(rows, index, expected, conf):
    images = {im["id"]: im for im in index["images"]}
    categories = {cat["id"] for cat in index["categories"]}
    if len(rows) != expected:
        raise ValueError("写入记录数与评估器检测总数不符")
    for i, row in enumerate(rows):
        image = images.get(row["image_id"])
        x, y, w, h = row["bbox"]
        if (image is None or row["category_id"] not in categories
                or not conf <= row["score"] <= 1
                or not (x >= 0 and y >= 0 and w > 0 and h > 0
                        and x + w <= image["width"] and y + h <= image["height"])):
            raise ValueError(f"第 {i + 1} 条记录的图像、类别、置信度或边框无效")


def summarize(metrics, conf):
    box = metrics.box
    if not len(box.ap_class_index):
        raise ValueError("没有可计算 AP 的标注类别")
    overall = dict(zip(("P", "R", "mAP50", "mAP50-95"), map(float, box.mean_results())))
    classes = {}
    for row, cls in enumerate(box.ap_class_index):
        values = dict(zip(("P", "R", "AP50", "AP50-95"), map(float, box.class_result(row))))
        classes[metrics.names[int(cls)]] = dict(instances=int(metrics.nt_per_class[cls]), **values)
    points = []
    for t in (0.1, 0.25, 0.5, 0.75):
        if t >= conf:
            points.append(dict(conf=t, P=float(np.interp(t, box.px, box.p_curve.mean(axis=0))),
                               R=float(np.interp(t, box.px, box.r_curve.mean(axis=0)))))
    return dict(overall=overall, per_class=classes, interpolated_macro_pr50=points)


def plot_pr(box, summary, output, split):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 4.4), layout="constrained")
    for (name, values), precision in zip(summary["per_class"].items(), box.prec_values, strict=True):
        ax.plot(box.px, precision, lw=1.7, label=f"{name}  {values['AP50']:.3f}")
    ax.plot(box.px, box.prec_values.mean(axis=0), color="#17263e", lw=2.6,
            label=f"Macro  {summary['overall']['mAP50']:.3f}")
    ax.set(title=f"RSOD / {split}    Precision vs. recall at IoU = 0.50",
           xlabel="Recall", ylabel="Interpolated precision", xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(alpha=0.22)
    ax.legend(title="Class and AP50", loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def run(args):
    for file, suffix in ((args.weights, ".pt"), (args.data, ".yaml")):
        if not file.is_file() or file.suffix.lower() != suffix:
            raise ValueError(f"需要本地 {suffix} 文件：{file.name}")
    if not (0 <= args.conf <= 1 and 0 <= args.iou <= 1 and args.imgsz > 0 and args.batch > 0):
        raise ValueError("请检查阈值、图像尺寸和批量大小")
    out = output_dir(args.name)
    data = args.data.resolve()
    names, images = read_split(data, args.split)
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", MPLBACKEND="Agg")
    from ultralytics import YOLO, __version__
    from ultralytics.models.yolo.detect import DetectionValidator

    counts = {"detections": 0, "degenerate": 0}

    class ExportValidator(DetectionValidator):
        def pred_to_json(self, predn, pbatch):
            # 此回调收到的是经过 NMS、还原到原图且已裁边的像素框。
            image = images[Path(pbatch["im_file"]).name]
            for cls, xyxy, score in zip(predn["cls"].tolist(), predn["bboxes"].tolist(),
                                        predn["conf"].tolist(), strict=True):
                row = coco_row(image, cls, xyxy, score)
                if row is None:
                    counts["degenerate"] += 1
                else:
                    self.jdict.append(row)

        def eval_json(self, stats):
            # 只导出格式，保留原生 YOLO 指标，不触发可选的 COCO 评测依赖。
            return stats

        def finalize_metrics(self):
            super().finalize_metrics()
            if self.seen != len(images) or set(map(Path, self.dataloader.dataset.im_files)) != {
                data.parent / f"images/{args.split}" / name for name in images
            }:
                raise ValueError("实际评估图像与划分清单不一致")
            if args.export_coco:
                counts["detections"] = sum(self.pred_counts)

    model = YOLO(str(args.weights.resolve()))
    if model.names != names:
        raise ValueError("权重与数据集的类别映射不一致")
    out.mkdir(parents=True, exist_ok=False)
    options = dict(split=args.split, imgsz=args.imgsz, batch=args.batch, conf=args.conf, iou=args.iou,
                   device=args.device, workers=0, half=False, max_det=300)
    metrics = model.val(validator=ExportValidator, data=str(data), **options, name=args.name,
                        project=str(OUTPUT), exist_ok=True, plots=False, save_json=args.export_coco)
    summary = summarize(metrics, args.conf)
    summary.update(ultralytics=__version__, options=options, images=len(images),
                   dataset=data.parent.name, model=f"{args.weights.parent.name}/{args.weights.name}")
    if args.export_coco:
        index = dict(images=list(images.values()),
                     categories=[dict(id=i + 1, name=names[i]) for i in sorted(names)])
        path = out / "predictions.json"
        if counts["detections"] == counts["degenerate"]:
            write_json(path, [])
        rows = json.loads(path.read_text(encoding="utf-8"))
        audit(rows, index, counts["detections"] - counts["degenerate"], args.conf)
        write_json(out / "coco_index.json", index)
        summary["coco"] = dict(**counts, exported=len(rows), audit="PASS")
    if args.plot_pr:
        plot_pr(metrics.box, summary, out / "PR_curve.png", args.split)
    write_json(out / "metrics.json", summary)
    print("Class           P       R    AP50   AP50-95")
    for name, row in [("all", summary["overall"]), *summary["per_class"].items()]:
        keys = ("mAP50", "mAP50-95") if name == "all" else ("AP50", "AP50-95")
        print(f"{name:<11} {row['P']:7.4f} {row['R']:7.4f} {row[keys[0]]:7.4f} {row[keys[1]]:8.4f}")
    for point in summary["interpolated_macro_pr50"]:
        print("IoU=0.50  conf={conf:.2f}  macro P={P:.4f}  R={R:.4f}".format(**point))
    if args.export_coco:
        print("COCO  NMS={detections}  degenerate={degenerate}  exported={exported}  audit={audit}"
              .format(**summary["coco"]))
    print(f"EVAL_OK  images={len(images)}  runs/val/{args.name}/")
    print("  ".join(sorted(p.name for p in out.iterdir())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--imgsz", default=320, type=int)
    parser.add_argument("--batch", default=16, type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--conf", default=0.001, type=float)
    parser.add_argument("--iou", default=0.6, type=float)
    parser.add_argument("--export-coco", action="store_true", help="导出并回读核验 COCO 预测与索引")
    parser.add_argument("--plot-pr", action="store_true", help="保存 IoU=0.50 的 PR 曲线 PNG")
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, OSError, KeyError, RuntimeError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
