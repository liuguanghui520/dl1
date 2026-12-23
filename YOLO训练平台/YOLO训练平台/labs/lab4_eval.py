# -*- coding: utf-8 -*-
"""实验 4: 模型评估(可单独运行)。

对应指导书: 实验 4 模型评估。

用途:
  在 val / test / train 划分上计算 Precision / Recall / mAP50 / mAP50-95 及
  分类别 AP50-95。默认使用本机已训练权重 rsod_best.pt。

前置:
  实验 1 已生成 data.yaml; 存在可用权重(默认 weights/rsod_best.pt, 或实验 3 产出的 best.pt)。

运行:
  .venv\\Scripts\\python.exe labs\\lab4_eval.py
  .venv\\Scripts\\python.exe labs\\lab4_eval.py --weights <best.pt> --split test --imgsz 320

验收:
  - 退出码 0, 打印总体指标与分类别 mAP;
  - 评估产物(预测结果/图表)保存在 runs/val/<name>/。
"""
from __future__ import annotations

import sys

import _common
from yolo_platform.core.config_models import ValConfig  # noqa: E402
from yolo_platform.core.evaluator import evaluate_model  # noqa: E402


def main() -> int:
    parser = _common.make_parser("实验 4: 模型评估")
    parser.add_argument("--weights", default=str(_common.WEIGHTS_BEST))
    parser.add_argument("--data", default=str(_common.DATA_YAML))
    parser.add_argument("--split", default="val", choices=["val", "test", "train"])
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--name", default="lab4_eval")
    args = parser.parse_args()

    weights = _common.paths.resolve_input(args.weights)
    data_path = _common.paths.resolve_data_yaml(args.data)
    _common.die_if_missing(weights, "模型权重(.pt)")
    _common.die_if_missing(data_path, "data.yaml(请先运行实验 1)")

    cfg = ValConfig(
        data=str(data_path),
        split=args.split,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        half=False,
        plots=False,
        name=args.name,
    )

    print(f"开始评估: weights={weights} | split={args.split}\n", flush=True)
    res = evaluate_model(cfg, weights=weights, log=_common.log)

    if not res.success:
        print(f"\n[评估失败] {res.message}", flush=True)
        return 1

    overall = (res.metrics or {}).get("overall", {})
    class_map = (res.metrics or {}).get("class_map", {})
    _common.print_kv("总体指标", {
        "Precision": overall.get("metrics/precision(B)"),
        "Recall": overall.get("metrics/recall(B)"),
        "mAP50": overall.get("metrics/mAP50(B)"),
        "mAP50-95": overall.get("metrics/mAP50-95(B)"),
    })
    if class_map:
        _common.print_kv("分类别 AP50-95", class_map)
    print(f"\n评估目录: {res.save_dir}")
    print("\n[结论] EVAL_OK: 评估完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
