"""Windows 作业环境准备。解压或换电脑后，在作业总目录运行 python setup_env.py。"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECTS = ("图像分类", "YOLO训练平台", "中文文本分析", "RAG")


def python311() -> list[str]:
    """使用本机已有的 Python 3.11，避免绑定打包电脑的安装目录。"""
    if sys.version_info[:2] == (3, 11):
        return [sys.executable]
    if shutil.which("uv"):
        result = subprocess.run(
            ["uv", "--no-cache", "python", "find", "--system", "--no-python-downloads", "3.11"],
            capture_output=True, encoding="utf-8",
        )
        if result.returncode == 0:
            return [result.stdout.strip()]
    if shutil.which("py"):
        # Windows 可能只有应用商店占位符，先确认它可以启动 3.11。
        try:
            result = subprocess.run(["py", "-3.11", "-V"], capture_output=True)
        except OSError:
            pass
        else:
            if result.returncode == 0:
                return ["py", "-3.11"]
    raise SystemExit("找不到 Python 3.11，请先安装，或直接用 Python 3.11 运行本脚本。")


def create_environment(project: Path) -> Path:
    env = project / ".venv"
    python = env / "Scripts" / "python.exe"
    cfg = env / "pyvenv.cfg"
    if env.exists():
        if not cfg.is_file() or env.resolve().parent != project.resolve():
            raise SystemExit(f"无法确认 {env} 是本项目的虚拟环境，请检查目录。")
        # 即使 python.exe 可以启动，移动后的 pip.exe 仍可能指向旧项目。
        lines = cfg.read_text(encoding="utf-8").splitlines()
        command = next((line for line in lines if line.startswith("command = ")), "")
        moved = command and str(env).casefold() not in command.casefold()
        if not moved and python.is_file():
            check = subprocess.run(
                [python, "-I", "-c", "import pip, sys; sys.exit(sys.version_info[:2] != (3, 11))"],
                capture_output=True,
            )
            if check.returncode == 0:
                return python

    base = python311()
    subprocess.run([*base, "-V"], check=True)
    if env.exists():
        # 保留旧环境，避免覆盖用户额外安装的包和脚本。
        backup = project / ".venv.previous"
        number = 1
        while backup.exists():
            backup = project / f".venv.previous.{number}"
            number += 1
        env.rename(backup)
        print(f"旧环境已保留在 {backup}", flush=True)
    subprocess.run([*base, "-m", "venv", env], check=True)
    return python


def main() -> None:
    qt = Path(os.environ["LOCALAPPDATA"]) / "YOLOPlatform" / "pylibs"
    for name in PROJECTS:
        project = ROOT / name
        if (project / name / "run_gui.py").is_file():
            project /= name
        if not (project / "run_gui.py").is_file():
            continue
        print(f"准备 {project}", flush=True)
        python = create_environment(project)
        pip = [python, "-X", "utf8", "-m", "pip", "--disable-pip-version-check", "install"]
        subprocess.run([*pip, "-r", project / "requirements.txt"], check=True)
        if not (qt / "PyQt5/Qt5/plugins/platforms/qwindows.dll").is_file():
            subprocess.run([*pip, "--target", qt, "PyQt5==5.15.11"], check=True)
        print(f"解释器 {python}", flush=True)


if __name__ == "__main__":
    main()
