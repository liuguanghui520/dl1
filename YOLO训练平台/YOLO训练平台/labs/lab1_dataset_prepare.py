# -*- coding: utf-8 -*-
"""实验 1: 数据集准备(可单独运行)。

对应指导书: 实验 1 标注转换与数据集划分。

用途:
  读取原始数据集(默认本机 rsod, Pascal VOC), 完成标注格式转换为 YOLO 归一化
  txt、随机划分 train/val/test、物化拷贝并生成 ``data/processed/<name>/data.yaml``。

前置:
  实验 0 环境自检通过; 原始 rsod 目录存在。

运行:
  .venv\\Scripts\\python.exe labs\\lab1_dataset_prepare.py
  # 可选参数:
  .venv\\Scripts\\python.exe labs\\lab1_dataset_prepare.py --name rsod --train 0.8 --val 0.1 --seed 42

验收:
  - 退出码 0, 打印各划分图像数与 data.yaml 路径;
  - ``data/processed/<name>/`` 下出现 images/{train,val,test}、labels/{train,val,test} 与 data.yaml。
"""
from __future__ import annotations

import sys

import _common
from yolo_platform.core.dataset_pipeline import prepare_dataset  # noqa: E402


def main() -> int:
    parser = _common.make_parser("实验 1: 数据准备")
    parser.add_argument("--raw", default=str(_common.RAW_RSOD) if _common.RAW_RSOD else "")
    parser.add_argument("--name", default=_common.DATASET_NAME)
    parser.add_argument("--format", default="pascal_voc",
                        choices=["pascal_voc", "coco", "yolo"])
    parser.add_argument("--train", type=float, default=0.8)
    parser.add_argument("--val", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw = _common.paths.resolve_input(args.raw)
    if not raw.exists():
        print(f"[缺少原始数据集] {raw}", flush=True)
        return 2

    print(f"开始数据准备: raw={raw} | name={args.name} | format={args.format}\n", flush=True)
    try:
        result = prepare_dataset(
            raw_dir=raw,
            dataset_name=args.name,
            annotation_format=args.format,
            train_rate=args.train,
            val_rate=args.val,
            seed=args.seed,
            log=_common.log,
        )
    except Exception as e:  # noqa: BLE001
        print(f"[数据准备失败] {type(e).__name__}: {e}", flush=True)
        return 1

    _common.print_kv("划分结果", result.counts)
    print(f"\n类别: {result.classes}")
    print(f"样本总数(有标注): {result.total}")
    print(f"data.yaml: {result.yaml_path}")

    if any(v <= 0 for v in result.counts.values()):
        print("[警告] 存在空划分, 请检查比例与原始数据。")
    print("\n[结论] DATASET_OK: 数据集准备完成, 可进入实验 2 校验。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
