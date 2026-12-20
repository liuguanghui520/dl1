"""只读本地看板。进度取自作业清单，修改记录取自 Git。"""

import json
import re
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tools import progress_git

ROOT = Path(__file__).resolve().parents[1]
HOST, PORT = "127.0.0.1", 18726
NAMES = ("神经网络基础", "正反向传播", "图像分类", "目标检测", "中文文本分析", "RAG 检索增强生成")
TASK_STATES = {"未开始", "进行中", "待验收", "已验收", "部分完成", "受阻"}
PHASE_STATES = {"未启动", "待启动", "进行中", "待验收", "已完成", "受阻"}
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}


def table_rows(text):
    for line in text.splitlines():
        if line.strip().startswith("|"):
            yield [cell.strip() for cell in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def homework(text, number, expected):
    """按唯一计划编号统计，避免把回执、正文提及和部分验收算作完成。"""
    code = f"HW{number:02}"
    note = re.search(r"^\*\*最新进展\*\*[ \u3000]+(.+)$", text, re.M)
    tasks = {}
    for row in table_rows(text):
        key = row[0]
        if not key.startswith("DL26-"):
            continue
        if (not re.fullmatch(rf"DL26-H{number:02}-E\d{{2}}-T\d{{2}}", key)
                or key in tasks or len(row) < 4 or row[-1] not in TASK_STATES):
            raise ValueError(code)
        action = row[2 if number <= 2 else 1].replace(chr(96), "")
        tasks[key] = {"id": key, "action": action, "state": row[-1]}
    if not note or len(tasks) != expected or not tasks:
        raise ValueError(code)
    return {"id": code, "name": NAMES[number - 1], "note": note.group(1).strip(),
            "tasks": list(tasks.values())}


def progress(root):
    coord = root / "docs/coordination"
    plan = (coord / "PROGRESS.md").read_text(encoding="utf-8-sig")
    ledger = (coord / "TASKS.md").read_text(encoding="utf-8-sig")
    # 任务登记的范围表列出每份计划总数。编辑未完成时拒绝展示缩水后的分母。
    sizes = {}
    for row in table_rows(ledger):
        if row[0].startswith("[HW") and len(row) == 6 and row[-1].isdecimal():
            sizes.setdefault(row[0][1:5], int(row[-1]))
    due, phases = {}, []
    for row in table_rows(plan):
        date = re.fullmatch(r"(\d+) 月 (\d+) 日", row[0])
        if date and len(row) == 3:
            for code in re.findall(r"HW\d{2}", row[1]):
                due[code] = f"{date[1]}/{date[2]}"
        if re.fullmatch(r"P\d{2}", row[0]):
            if len(row) != 4 or row[-1] not in PHASE_STATES:
                raise ValueError("phase")
            phases.append({"id": row[0], "name": row[1], "state": row[-1]})
    goal = re.search(r"终稿交付目标为 \*\*(\d+) 月 (\d+) 日 (\d\d:\d\d)\*\*", plan)
    if not goal or [p["id"] for p in phases] != [f"P{i:02}" for i in range(7)]:
        raise ValueError("plan")
    items = []
    for number in range(1, len(NAMES) + 1):
        code = f"HW{number:02}"
        path = root / "assignments" / code / "STATUS.md"
        item = homework(path.read_text(encoding="utf-8-sig"), number, sizes[code])
        item["due"] = due[code]
        items.append(item)
    # 子主控可直接接单。在统一主控同步前只更新展示，预留编号和自检不算开工。
    if phases[3]["state"] == "待启动" and any(
        task["state"] != "未开始" and "-E00-" not in task["id"] and "-E99-" not in task["id"]
        for item in items if item["id"] in {"HW01", "HW02"} for task in item["tasks"]
    ):
        phases[3]["state"] = "进行中"
    counts = Counter(task["state"] for item in items for task in item["tasks"])
    return {"goal": f"{goal[1]}/{goal[2]} {goal[3]}", "phases": phases,
            "assignments": items, "counts": counts, "total": sum(counts.values())}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, mimetype, body):
        self.send_response(status)
        self.send_header("Content-Type", mimetype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        port = self.server.server_port
        if self.headers.get("Host") not in {f"{HOST}:{port}", f"localhost:{port}"}:
            return self.reply(403, "text/plain", b"Forbidden")
        if self.path in ASSETS:
            name, mime = ASSETS[self.path]
            body = (ROOT / "tools/sidebar" / name).read_bytes()
            return self.reply(200, mime, body)
        if self.path != "/api/progress":
            return self.reply(404, "text/plain", b"Not found")
        try:
            data = progress(ROOT)
        except (KeyError, ValueError, OSError):
            return self.reply(503, "application/json", b'{"error":"progress"}')
        try:
            data["git"] = progress_git.snapshot(ROOT)
        except (RuntimeError, ValueError, OSError):
            data["git"] = None
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.reply(200, "application/json", body)


def main():
    with ThreadingHTTPServer((HOST, PORT), Handler) as server:
        print(f"http://{HOST}:{PORT}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
