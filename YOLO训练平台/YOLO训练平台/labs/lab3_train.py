# -*- coding: utf-8 -*-
"""实验 3: 模型训练(可单独运行, 默认 CPU 冒烟配置)。

对应指导书: 实验 3 模型训练。

用途:
  基于处理后数据集与初始权重启动一次训练; 默认采用 1 轮、小图、子集比例的
  冒烟配置, 先跑通链路。正式训练可通过命令行调大 epochs / imgsz / batch / fraction。

前置:
  实验 1 已生成 data.yaml; weights 目录有初始模型(默认 yolo11n.pt)。

运行:
  # 冒烟(默认, CPU 快速跑通)
  .venv\\Scripts\\python.exe labs\\lab3_train.py
  # 自定义: 例如 10 轮、imgsz 416、全量数据
  .venv\\Scripts\\python.exe labs\\lab3_train.py --epochs 10 --imgsz 416 --fraction 1.0 --name my_exp

验收:
  - 退出码 0, 训练目录下生成 weights/best.pt;
  - 结果中打印 Precision / Recall / mAP50 / mAP50-95 等指标。
"""
from __future__ import annotations

import sys

import _common
from yolo_platform.core.config_models import TrainConfig  # noqa: E402
from yolo_platform.core.trainer import train_model  # noqa: E402


def main() -> int:
    parser = _common.make_parser("实验 3: 模型训练")
    parser.add_argument("--data", default=str(_common.DATA_YAML))
    parser.add_argument("--model", default=str(_common.WEIGHTS_PRETRAIN))
    parser.add_argument("--name", default="lab3_train")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data_path = _common.paths.resolve_data_yaml(args.data)
    model_path = _common.paths.resolve_input(args.model)
    _common.die_if_missing(data_path, "data.yaml(请先运行实验 1)")
    if not model_path.exists():
        # 允许 ultralytics 自动下载官方模型名; 仅在本地路径不存在时提示
        print(f"[提示] 本地未找到初始模型 {model_path}, 将按官方模型名尝试加载。")

    cfg = TrainConfig(
        model=str(model_path),
        data=str(data_path),
        name=args.name,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device or None,
        fraction=args.fraction,
        seed=args.seed,
        plots=False,
        cache=False,
        verbose=True,
    )

    def epoch_cb(epoch: int, total: int, metrics: dict) -> None:
        map50 = metrics.get("metrics/mAP50(B)")
        map_text = f"  mAP50={map50:.4f}" if map50 is not None else ""
        print(f"  [epoch] {epoch}/{total}{map_text}", flush=True)

    print(f"开始训练: data={data_path} | model={model_path}\n", flush=True)
    res = train_model(cfg, data_yaml=data_path, log=_common.log, epoch_cb=epoch_cb)

    if not res.success:
        print(f"\n[训练失败] {res.message}", flush=True)
        return 1

    overall = (res.metrics or {}).get("overall", {})
    _common.print_kv("总体指标", {
        "Precision": overall.get("metrics/precision(B)"),
        "Recall": overall.get("metrics/recall(B)"),
        "mAP50": overall.get("metrics/mAP50(B)"),
        "mAP50-95": overall.get("metrics/mAP50-95(B)"),
    })
    print(f"\n训练目录: {res.save_dir}")
    print(f"最佳权重: {res.best_weight}")
    print("\n[结论] TRAIN_OK: 训练完成, 可进入实验 4 评估。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
