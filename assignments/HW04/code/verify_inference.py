"""Compare both lab5 runs and CLI output, then exercise cancellation on real frames."""
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

HOME = Path(__file__).resolve().parents[1]
PROJECT = HOME.parents[1] / "YOLO训练平台" / "YOLO训练平台"
SOURCE = "data/processed/hw04_grouped/images/test"
MODEL = "runs/train/hw04_full/weights/best.pt"
CLI = "../../assignments/HW04/code/hw04_cli.py"
RESULTS = HOME / "results"
sys.path.insert(0, str(PROJECT))

from yolo_platform.core import InferConfig, run_inference


def cli(command, expected_code=0):
    args = [CLI, *command.split()]
    print("python", *args, flush=True)
    run = subprocess.run([sys.executable, "-B", "-X", "utf8", *args], cwd=PROJECT,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8")
    if run.returncode != expected_code:
        raise RuntimeError((run.stderr, run.stdout))
    return json.loads(run.stdout)


def read_lab(key):
    path = HOME / "private/logs" / ("infer"+key+".log")
    log = path.read_text(encoding="utf-8-sig")
    assert "INFER_OK" in log and "exit=0" in log
    def get(name):
        result = re.search(r"^\s*"+re.escape(name)+r"\s+([\d.]+)\s*$", log, re.M)
        return result.group(1) if result else None
    counts = {name: int(get(name) or 0) for name in ("aircraft","oiltank","overpass","playground")}
    source = {p.name for p in (PROJECT / SOURCE).glob("*.jpg")}
    output = PROJECT / "runs/infer" / ("hw04_c"+key)
    assert {p.name for p in output.glob("*.jpg")} == source
    assert sum(counts.values()) == int(get("检测总数")) and len(source) == int(get("帧数"))
    return dict(frames=len(source), detections=sum(counts.values()), per_class=counts,
                avg_fps=float(get("平均 FPS")), seconds=float(get("耗时(秒)")))


def main():
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    both = {k: read_lab(k) for k in ("25", "50")}
    baseline = both["25"]
    check = cli("validate --yaml data/processed/hw04_grouped/data.yaml")
    assert check == json.loads((RESULTS/"validate.json").read_text(encoding="utf-8-sig"))
    print("validate", check["level_counts"], check["split_counts"])
    invalid = cli("validate --yaml missing.yaml", 2)
    assert not invalid["ok"]
    print("invalid path: exit=2, ok=false")
    report = cli(f"infer --weights {MODEL} --source {SOURCE} --imgsz 416 --conf 0.25 --iou 0.7 --no-save")
    stats = report["stats"]
    assert stats["frames"] == baseline["frames"] and stats["detections"] == baseline["detections"]
    assert all(stats["per_class"].get(k, 0) == v for k, v in baseline["per_class"].items())
    print("infer matched lab5: frames =", stats["frames"], "detections =", stats["detections"])
    print(stats["per_class"])
    (RESULTS/"cli_infer.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    stop = threading.Event()
    progress, sizes = [], []

    def receive(frame):
        sizes.append(frame.shape)
        if len(sizes) == 3:
            stop.set()

    result = run_inference(
        InferConfig(source=str(PROJECT / SOURCE), conf=.25, iou=.7, imgsz=416, save=False),
        PROJECT / MODEL, frame_cb=receive, progress_cb=lambda i, n: progress.append([i, n]),
        cancel_event=stop)
    assert result.success and result.message == "推理被提前结束"
    assert result.stats["frames"] == len(sizes) == 3
    assert progress == [[n, baseline["frames"]] for n in (1, 2, 3)]
    print(result.message, "callbacks:", progress)
    both["cancel"] = dict(progress=progress, sizes=sizes, message=result.message)
    (RESULTS/"infer.json").write_text(json.dumps(both, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PASS  validate / infer / callback / cancel")


if __name__ == "__main__":
    main()
