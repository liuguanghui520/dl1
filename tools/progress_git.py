"""本地进度看板的 Git 摘要，只返回提交主题和固定分组的文件数。"""

import os
import re
import subprocess
from collections import Counter
from pathlib import Path


def _git(root: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-c", "core.fsmonitor=false", *args],
            cwd=root, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_NO_LAZY_FETCH": "1"},
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=5, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        raise RuntimeError("无法读取本地 Git 记录") from None
    return result.stdout.decode("utf-8", errors="replace")


def _commit(sha: str, at: str, title: str) -> dict:
    prefix = re.match(r"^\[(DL26-[A-Z0-9-]+)\]\s*", title)
    label = ""
    if prefix:
        suffix = prefix[1].rsplit("-", 1)[-1]
        if re.fullmatch(r"[MPEVRT]\d{1,4}", suffix):
            label = suffix
        title = title[prefix.end():]
    # 路径、邮箱、文件名和常见个人标识可能出现在手写主题中。
    if re.search(r"[/\\@]|\.[a-z]|\d{7,}|学号|姓名|手机号|密钥|[0-9a-f]{24,}",
                 title, re.I):
        title = "更新项目内容"
    title = " ".join(title.split()) or "更新项目内容"
    return {"sha": sha, "at": at, "label": label,
            "title": title if len(title) <= 60 else title[:59] + "…"}


def _group(path: str) -> str:
    folder, _, relative = path.partition("/")
    if folder == "assignments" and re.match(r"^HW0[1-6]/", relative):
        return relative[:4]
    if folder in {"tools", "tests"}:
        return "工具与测试"
    if folder in {"图像分类", "YOLO训练平台", "中文文本分析", "RAG"}:
        return "实验工程"
    if folder == "docs" or folder.endswith(".md"):
        return "项目文档"
    return "其他"


def snapshot(root: Path) -> dict:
    """最近五次提交与本地变更。Git 不可用时由调用方显示离线状态。"""
    log = _git(root, "log", "-5", "-z", "--no-show-signature", "--encoding=UTF-8",
               "--format=%H%x00%cI%x00%s")
    fields = iter(log.removesuffix("\0").split("\0") if log else [])
    commits = [_commit(*row) for row in zip(fields, fields, fields, strict=True)]
    status = _git(root, "status", "--porcelain=v1", "-z", "--renames", "--untracked-files=all")
    records = iter(status.split("\0"))
    groups = Counter()
    for entry in records:
        if not entry:
            continue
        groups[_group(entry[3:])] += 1
        # -z 格式的重命名、复制记录先给目标，再单独给原路径。
        if set(entry[:2]) & {"R", "C"}:
            next(records, None)
    return {"commits": commits, "pending": groups.total(),
            "groups": [{"name": k, "count": v} for k, v in groups.most_common()]}
