# -*- coding: utf-8 -*-
"""实验 2: 数据集质检(可单独运行)。

对应指导书: 实验 2 数据质检。

用途:
  对处理后数据集(data.yaml)做一致性与几何检查: 划分完整性、图-标签配对、
  标签格式、框几何、重复标注、未知类别、零样本类别、类别平衡、划分唯一性。

前置:
  实验 1 已生成 data.yaml(默认 data/processed/rsod/data.yaml)。

运行:
  .venv\\Scripts\\python.exe labs\\lab2_dataset_validate.py
  .venv\\Scripts\\python.exe labs\\lab2_dataset_validate.py --yaml <其它 data.yaml>

验收:
  - 退出码 0(无 ERROR); WARN/INFO 仅为提示;
  - 顶部打印各级别数量、各划分数量、各类别实例数, 并逐条列出问题样本。
"""
from __future__ import annotations

import sys

import _common
from yolo_platform.core.validator import validate_dataset  # noqa: E402


def main() -> int:
    parser = _common.make_parser("实验 2: 数据校验")
    parser.add_argument("--yaml", default=str(_common.DATA_YAML))
    args = parser.parse_args()

    yaml_path = _common.paths.resolve_data_yaml(args.yaml)
    _common.die_if_missing(yaml_path, "data.yaml(请先运行实验 1)")

    print(f"开始校验: {yaml_path}\n", flush=True)
    report = validate_dataset(yaml_path)

    _common.print_kv("级别统计", report.level_counts)
    _common.print_kv("划分数量", report.split_counts)
    _common.print_kv("类别实例数", report.class_counts)

    if report.issues:
        print("\n== 问题明细 ==")
        for it in report.issues:
            sample = (" | 样本: " + ", ".join(it.samples[:5])) if it.samples else ""
            print(f"  [{it.level}] {it.check}  x{it.count}  {it.message}{sample}")
    else:
        print("\n== 问题明细 ==")
        print("  无任何问题。")

    if report.ok:
        print("\n[结论] VALID_OK: 无 ERROR 级问题, 数据集可用于训练/评估。")
        return 0

    print("\n[结论] VALID_FAIL: 存在 ERROR 级问题, 请先修复数据再继续。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
