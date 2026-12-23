"""Run one HW06 step with a fresh output folder and a dedicated offline Chroma."""
import os
import re
import runpy
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HW = Path(__file__).resolve().parents[1]
BASE = HW.parents[1]
RAG = BASE / "RAG/RAG"
STEPS = {
    "load": "step1_load", "split": "step2_split", "my_split": "step2_my_split",
    "embed": "step3_embed", "pairs": "step3_pairs", "build1": "step4_index",
    "build2": "step4_index", "update": "step4_update", "search": "step5_search",
    "rewrite": "step5_compare", "prompt": "step6_prompt", "cost": "step6_compare",
    "answer": "step7_generate", "threshold": "step7_my_threshold",
    "k3": "step8_evaluate", "k5": "step8_evaluate", "k10": "step8_evaluate",
    "hybrid": "step5_hybrid", "regression": "test_hw06_regression",
    "trace": "step5_trace",
}
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "TOKIO_WORKER_THREADS")


def child(tag, series):
    # The child inherits a short allowlist only. Never look for dotenv files.
    sys.path.insert(0, str(RAG))
    sys.path.insert(1, str(BASE))
    import dotenv
    dotenv.load_dotenv = lambda *args, **kwargs: False
    from ragcore import config
    folder = HW / "results" / series / tag
    runtime = HW / "private" / "runtime" / series
    config.CHROMA_DIR = runtime / "chroma"
    config.DATA_DIR = runtime / "data"
    config.OUTPUT_DIR = folder / "output"
    config.STEPS_OUT_DIR = config.OUTPUT_DIR / "steps"
    if tag == "build1":
        config.CHROMA_DIR.mkdir(parents=True, exist_ok=False)
    if tag == "build2":
        if not (folder.parent / "build1" / "exit-0.txt").exists():
            raise RuntimeError("Need a successful first build in this series")
        from ragcore.store import VectorStore
        current = VectorStore().list_kbs()
        expected = (folder.parent / "build1/output/steps/step4_index/kb_name.txt").read_text().strip()
        if len(current) != 1 or current[0]["name"] != expected:
            raise RuntimeError("Unexpected collection. Refusing to rebuild.")
    if tag not in ("load", "split", "my_split", "regression") and not config.model_ready():
        raise RuntimeError("Local BGE missing")
    if tag == "regression":
        path = BASE / "tests/test_hw06_regression.py"
    else:
        path = RAG / "steps" / (STEPS[tag] + ".py")
    flags = []
    if tag in ("answer", "k3", "k5", "k10"):
        flags = ["--mode", "offline", "--top-k", tag[1:] if tag.startswith("k") else "5"]
    if tag == "regression":
        flags = ["-v"]
    print("脚本", path.relative_to(BASE).as_posix(), *flags)
    print("运行条件", sys.version.split()[0], "CPU / 2 threads / offline", "批次", series)
    print("输出", folder.relative_to(BASE).as_posix())
    sys.argv = [str(path), *flags]
    runpy.run_path(str(path), run_name="__main__")


def launch(tag, series):
    if tag not in STEPS or not re.fullmatch(r"[A-Za-z0-9_-]+", series):
        raise ValueError("Use a valid task and unique run name")
    folder = HW / "results" / series / tag
    folder.mkdir(parents=True, exist_ok=False)
    runtime = HW / "private/runtime" / series
    runtime.mkdir(parents=True, exist_ok=True)
    env = {k: os.environ[k] for k in ("PATH", "SystemRoot", "TEMP", "TMP", "USERPROFILE",
           "LOCALAPPDATA", "APPDATA", "ProgramData", "SystemDrive", "COMSPEC", "WINDIR")
           if k in os.environ}
    env.update({name: "2" for name in THREADS})
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HOME=str(runtime / "hf"),
               TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="-1",
               PYTHON_DOTENV_DISABLED="1", ANONYMIZED_TELEMETRY="False",
               MPLBACKEND="Agg", MPLCONFIGDIR=str(runtime / "mpl"),
               HW06_SERIES=series, PYTHONHASHSEED="0")
    started = time.perf_counter()
    raw = runtime / (tag + ".log")
    with raw.open("xb") as log:
        cmd = [sys.executable, "-B", "-X", "utf8", "-u", __file__, tag, series, "--child"]
        rc = subprocess.run(cmd, cwd=BASE, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    transcript = raw.read_text(encoding="utf-8", errors="replace")
    for root, label in [(BASE, "."), (Path.home(), "<home>")]:
        transcript = transcript.replace(str(root), label).replace(root.as_posix(), label)
    report = (f"$ .venv/Scripts/python -B -X utf8 -u assignments/HW06/code/run_local.py {tag} {series}\n"
              f"{transcript.rstrip()}\n结束 {datetime.now().astimezone().isoformat(timespec='seconds')}  "
              f"进程耗时 {time.perf_counter()-started:.2f} s  退出码 {rc}\n")
    (folder / "console.txt").write_text(report, encoding="utf-8")
    if rc == 0:
        (folder / "exit-0.txt").write_text(STEPS[tag] + "\n", encoding="utf-8")
    print(report)
    return rc


if __name__ == "__main__":
    if len(sys.argv) == 3:
        sys.exit(launch(*sys.argv[1:]))
    if len(sys.argv) == 4 and sys.argv[-1] == "--child" and os.getenv("HW06_SERIES") == sys.argv[2]:
        child(*sys.argv[1:3])
    else:
        raise SystemExit("run_local.py TASK SERIES")
