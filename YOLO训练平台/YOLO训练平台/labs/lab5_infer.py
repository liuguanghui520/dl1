# -*- coding: utf-8 -*-
"""实验 5: 模型推理(可单独运行)。

对应指导书: 实验 5 模型推理。

用途:
  加载权重对图片 / 图片目录 / 视频 / 摄像头编号 / 流地址逐帧检测, 统计帧数、
  检测数、各类别数量与平均 FPS, 保存标注结果。默认对处理后 test 目录做目录推理。

前置:
  存在可用权重(默认 weights/rsod_best.pt); 推理图片可来自实验 1 的 test 划分。

运行:
  # 默认: 对 test 目录推理
  .venv\\Scripts\\python.exe labs\\lab5_infer.py
  # 指定单张图片 / 视频 / 摄像头
  .venv\\Scripts\\python.exe labs\\lab5_infer.py --source <图片或视频路径>
  .venv\\Scripts\\python.exe labs\\lab5_infer.py --source 0 --conf 0.3

验收:
  - 退出码 0, 打印帧数 / 检测数 / 平均 FPS / 各类别检测数;
  - 标注结果保存在 runs/infer/<name>/。
"""
from __future__ import annotations

import sys

import _common
from yolo_platform.core.config_models import InferConfig  # noqa: E402
from yolo_platform.core.inferencer import run_inference  # noqa: E402


def main() -> int:
    parser = _common.make_parser("实验 5: 模型推理")
    parser.add_argument("--weights", default=str(_common.WEIGHTS_BEST))
    parser.add_argument("--source", default="")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--name", default="lab5_infer")
    parser.add_argument("--no-save", action="store_true", help="不保存结果图/视频")
    args = parser.parse_args()

    weights = _common.paths.resolve_input(args.weights)
    _common.die_if_missing(weights, "模型权重(.pt)")

    source = args.source.strip()
    if not source:
        default_dir = _common.default_source_dir()
        if default_dir is None:
            print("[缺少推理输入] 未指定 --source, 且默认 test 目录不存在。", flush=True)
            return 2
        source = str(default_dir)
    elif not source.isdigit() and "://" not in source:
        source = str(_common.paths.resolve_input(source))

    cfg = InferConfig(
        source=source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        max_det=args.max_det,
        save=not args.no_save,
        name=args.name,
    )

    frames: list[int] = []

    def frame_cb(frame) -> None:  # noqa: ANN001
        frames.append(1)

    print(f"开始推理: weights={weights} | source={source}\n", flush=True)
    res = run_inference(
        cfg, weights=weights,
        log=_common.log, frame_cb=frame_cb,
    )

    if not res.success:
        print(f"\n[推理失败] {res.message}", flush=True)
        return 1

    stats = res.stats or {}
    _common.print_kv("推理统计", {
        "帧数": stats.get("frames"),
        "检测总数": stats.get("detections"),
        "平均 FPS": stats.get("avg_fps"),
        "耗时(秒)": stats.get("infer_time_sec"),
    })
    if stats.get("per_class"):
        _common.print_kv("各类别检测数", stats["per_class"])
    print(f"\n输出目录: {res.output_dir}")
    print("\n[结论] INFER_OK: 推理完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
