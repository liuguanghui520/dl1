"""复用教学工程的校验与推理服务，标准输出只写一份 JSON。"""

import argparse
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3] / "YOLO训练平台" / "YOLO训练平台"
sys.path.insert(0, str(PROJECT))

from yolo_platform.core import InferConfig, run_inference, validate_dataset
from yolo_platform.core.inferencer import VIDEO_EXT
from yolo_platform.core.paths import IMAGE_EXTENSIONS


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def parse_args(argv):
    parser = Parser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("validate", help="校验处理后的数据集", allow_abbrev=False)
    check.add_argument("--yaml", required=True, help="本地 data.yaml 路径")

    infer = commands.add_parser("infer", help="使用本地模型逐帧推理", allow_abbrev=False)
    infer.add_argument("--weights", required=True, help="可信的本地 .pt 权重")
    infer.add_argument("--source", required=True, help="本地图片、图片目录或视频")
    infer.add_argument("--imgsz", type=int, default=320, help="推理尺寸，默认 320")
    infer.add_argument("--conf", type=float, default=0.25, help="置信度阈值，默认 0.25")
    infer.add_argument("--iou", type=float, default=0.7, help="NMS 阈值，默认 0.7")
    infer.add_argument("--max-det", type=int, default=300, help="单帧最大检测数，默认 300")
    infer.add_argument("--device", help="cpu 或 GPU 编号，省略时由框架选择")
    output = infer.add_mutually_exclusive_group()
    output.add_argument("--output-dir", default="hw04_cli", help="工程 runs/infer 下的新目录名")
    output.add_argument("--no-save", action="store_true", help="只输出统计量，不保存标注图")
    return parser.parse_args(argv)


def local_path(value):
    if not value.strip() or "://" in value or value.startswith(("//", "\\\\")):
        raise ValueError("必须提供本地路径")
    path = Path(value).resolve()
    if not path.exists():
        raise ValueError(f"找不到输入文件或目录 {value}")
    return path


def infer(args):
    if not 0 <= args.conf <= 1 or not 0 <= args.iou <= 1:
        raise ValueError("conf 和 iou 必须在 [0, 1] 内")
    if args.imgsz <= 0 or args.max_det <= 0:
        raise ValueError("imgsz 和 max-det 必须为正整数")
    weights = local_path(args.weights)
    if not weights.is_file() or weights.suffix.lower() != ".pt":
        raise ValueError("需要本地 .pt 权重文件")
    if args.source.strip().isdigit():
        raise ValueError("不支持摄像头编号")
    source = local_path(args.source)
    if not source.is_dir() and not (
        source.is_file() and source.suffix.lower() in IMAGE_EXTENSIONS + VIDEO_EXT
    ):
        raise ValueError("只接受图片、图片目录或视频")

    base = PROJECT / "runs" / "infer"
    target = (base / args.output_dir).resolve()
    if not args.no_save:
        if target.parent != base or not target.name or target.is_reserved():
            raise ValueError("输出目录应为工程 runs/infer 下的直接子目录")
        if target.exists():
            raise ValueError("输出目录已存在，请另取名称")
    cfg = InferConfig(
        source=str(source), project=str(base), name=target.name, save=not args.no_save,
        imgsz=args.imgsz, conf=args.conf, iou=args.iou, max_det=args.max_det, device=args.device,
    )
    # 在核心层延迟导入 Ultralytics 之前关闭联网检查与依赖自动安装。
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    result = run_inference(cfg, weights=weights)
    output_dir = None
    if cfg.save and result.output_dir:
        output_dir = result.output_dir.relative_to(PROJECT).as_posix()
    return {
        "ok": result.success, "message": result.message, "output_dir": output_dir,
        "stats": result.stats, "conf": cfg.conf, "iou": cfg.iou, "imgsz": cfg.imgsz,
    }


def main(argv=None):
    try:
        args = parse_args(argv)
        # 模型初始化期间的框架日志也必须与脚本消费的 JSON 分离。
        with redirect_stdout(sys.stderr):
            if args.command == "validate":
                data = local_path(args.yaml)
                if not data.is_file() or data.suffix.lower() not in (".yaml", ".yml"):
                    raise ValueError("需要本地 YAML 配置文件")
                result = validate_dataset(data).to_dict()
            else:
                result = infer(args)
        result["command"] = args.command
        code = 0 if result["ok"] else 1
    except ValueError as exc:
        result, code = {"ok": False, "error": str(exc)}, 2
    except Exception as exc:
        result, code = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 1
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
