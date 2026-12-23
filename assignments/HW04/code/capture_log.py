"""Take an offline headless Chromium screenshot of a formatted log excerpt."""
import html
import os
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata

HOME = Path(__file__).resolve().parents[1]
ROOT = HOME.parents[1]
PROJECT = ROOT / "YOLO训练平台" / "YOLO训练平台"
WORK = HOME / "private" / "capture"
OUT = HOME / "evidence"


def redact(text):
    """Strip colour codes and make repository paths portable."""
    text = re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", text)
    for path, shown in [(PROJECT, "."), (ROOT, ".")]:
        for prefix in (str(path), path.as_posix()):
            text = text.replace(prefix, shown)
    if re.search(r"[a-z]:[\\/]+users[\\/]", text, re.I):
        raise ValueError("Remove remaining personal paths before capturing")
    return text


def wrapped(text, columns):
    for line in redact(text).strip("\n\r").expandtabs(4).splitlines():
        while line:
            width = end = 0
            for c in line:
                width += 2 if unicodedata.east_asian_width(c) in ("W", "F") else 1
                if width > columns:
                    break
                end += 1
            if end >= len(line):
                break
            space = line.rfind(" ", 0, end + 1)
            if space > end // 2:
                end = space
            yield line[:end].rstrip()
            line = "  " + line[end:].lstrip()
        yield line


def browser():
    for env, suffix in [("ProgramFiles", "Google/Chrome/Application/chrome.exe"),
                        ("ProgramFiles(x86)", "Microsoft/Edge/Application/msedge.exe")]:
        path = Path(os.getenv(env, "")) / suffix
        if path.is_file():
            return str(path)
    for name in ("chromium", "google-chrome", "msedge"):
        if shutil.which(name):
            return shutil.which(name)
    raise FileNotFoundError("Chromium or Edge is required")


def render(filename, title, text, *, columns=82, subtitle="命令行日志摘录"):
    """Save a screenshot in evidence/. A pair of text strings uses two columns."""
    if Path(filename).name != filename or not filename.endswith(".png"):
        raise ValueError("Pass a PNG filename only")
    if not 25 <= columns <= 180:
        raise ValueError("Choose a width between 25 and 180 columns")
    WORK.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    target = OUT / filename
    groups = [text] if isinstance(text, str) else list(text)
    pieces = [list(wrapped(t, columns)) for t in groups]
    height = max(len(rows) for rows in pieces) * 31 + 106
    width = (columns * 12 + 14) * len(groups) + 56 + (len(groups)-1)*34
    content = ""
    for rows in pieces:
        block = []
        for row in rows:
            style = "cmd" if row.startswith(("python ", "==", "data/processed/", "Get-")) else ""
            block.append(f'<span class="{style}">{html.escape(row)}</span>')
        content += "<pre>" + "\n".join(block) + "</pre>"
    doc = WORK / (target.stem + ".html")
    doc.write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<style>
* {{ margin:0; padding:0; box-sizing:border-box }}
body {{ color:#152337; background:white; padding:0 28px }}
header {{ height:66px; display:flex; justify-content:space-between; align-items:center;
           border-bottom:2px solid #c4d3df; font:600 22px "Microsoft YaHei"; color:#124b84 }}
small {{ font:18px "Microsoft YaHei"; color:#4d6478 }}
main {{ display:flex; gap:34px; margin-top:17px }}
pre {{ font:20px/31px Consolas,"Microsoft YaHei",monospace; width:{columns*12+14}px }}
.cmd {{ color:#104c7f; font-weight:bold }}
</style><header>{html.escape(redact(title))}<small>{html.escape(redact(subtitle))}</small></header>
<main>{content}</main></html>""", encoding="utf-8")
    # Separate, disposable local profile. No network dependencies, app scripts or live user tabs.
    shot = WORK / filename
    args = [browser(), "--headless", "--disable-gpu", "--no-first-run",
            "--no-default-browser-check", "--disable-background-networking",
            "--disable-sync", "--disable-extensions", "--no-pings",
            "--host-resolver-rules=MAP * ~NOTFOUND", "--hide-scrollbars",
            "--force-device-scale-factor=2", f"--user-data-dir={WORK / 'chromium'}",
            f"--window-size={width},{height}", f"--screenshot={shot}", doc.as_uri()]
    before = shot.stat().st_mtime_ns if shot.exists() else 0
    result = subprocess.run(args, cwd=WORK, timeout=45, capture_output=True)
    if not shot.exists() or shot.stat().st_mtime_ns <= before:
        raise RuntimeError(result.stderr.decode("utf-8", "replace")[:500] or "No new screenshot")
    shutil.copyfile(shot, target)
    return target


def initial_capture():
    logs = HOME / "private" / "logs"
    lab1 = (logs / "lab1.log").read_text(encoding="utf-8-sig").splitlines()
    boxes = (logs / "boxes.log").read_text(encoding="utf-8-sig").splitlines()
    lab2 = (logs / "lab2.log").read_text(encoding="utf-8-sig").splitlines()
    command = ("python labs/lab1_dataset_prepare.py --raw data/raw/rsod --name hw04_s42 "
               "--train 0.8 --val 0.1 --seed 42 --format pascal_voc")
    excerpt = [row for row in lab1 if row.startswith(("原始图像", "原始标注", "扫描到", "随机划分",
                                                     "类别:", "样本总数", "data.yaml:", "[结论]"))]
    audit = [row.strip() for row in boxes[1:8]] + [boxes[-1]]
    text = [command, *excerpt, "exit=0", "", "python check_boxes.py --apply", *audit]
    print(render("01_prepare.png", "lab1.log / boxes.log", "\n".join(text), columns=75))
    base = PROJECT / "data/processed/hw04_s42"
    data = (base / "data.yaml").read_text(encoding="utf-8-sig")
    tree = [base.relative_to(PROJECT).as_posix()+"/", ""]
    for folder in ("images", "labels"):
        for split in ("train", "val", "test"):
            path = base / folder / split
            files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix in (".txt", ".jpg"))
            tree += [f"  {folder}/{split}/", f"    {len(files)} × {files[0].suffix}"]
        tree.append("")
    tree.append("  data.yaml")
    print(render("01_files.png", "hw04_s42 / data.yaml", ("\n".join(tree), data),
                 columns=32, subtitle="目录实测与配置原文"))
    print(render("02_validate.png", "lab2.log", "\n".join(row for row in lab2 if row.strip()),
                 columns=78))


if __name__ == "__main__":
    initial_capture()
