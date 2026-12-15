# -*- coding: utf-8 -*-
"""多格式文档加载：把各种文件解析成纯文本。

RAG 的第一步永远是“把非结构化文件读成字符串”。不同格式的解析库不同，
这里用一张「扩展名 -> 解析函数」的表统一入口：

    text = load_file("samples/docs/01_RAG基础.md")

支持：txt/md/py/json/csv/log 等纯文本（自动探测编码，兼容 GBK），
      pdf（pypdf）、docx（python-docx）、xlsx（openpyxl）、
      pptx（python-pptx）、html（BeautifulSoup）。
解析失败统一抛 ``FileParseError``，调用方据此在界面上给出可读提示。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import chardet

# 扩展名 -> 中文说明（界面文件过滤器也用它）
SUPPORTED_EXTENSIONS: Dict[str, str] = {
    ".txt": "纯文本",
    ".md": "Markdown",
    ".markdown": "Markdown",
    ".csv": "CSV 表格",
    ".json": "JSON",
    ".jsonl": "JSON Lines",
    ".log": "日志",
    ".py": "Python 代码",
    ".ini": "INI 配置",
    ".pdf": "PDF 文档",
    ".docx": "Word 文档",
    ".xlsx": "Excel 工作簿",
    ".pptx": "PowerPoint 演示文稿",
    ".html": "HTML 网页",
    ".htm": "HTML 网页",
}

_UNSUPPORTED_HINTS = {
    ".doc": "旧版 Word(.doc) 暂不支持，请另存为 .docx 后再导入。",
    ".ppt": "旧版 PowerPoint(.ppt) 暂不支持，请另存为 .pptx 后再导入。",
    ".xls": "旧版 Excel(.xls) 暂不支持，请另存为 .xlsx 后再导入。",
    ".wps": "WPS 专有格式暂不支持，请另存为 .docx 后再导入。",
}


class FileParseError(Exception):
    """文件解析失败。"""


def supported_filter() -> str:
    """生成 QFileDialog 的过滤器字符串。"""
    exts = " ".join(f"*{e}" for e in SUPPORTED_EXTENSIONS)
    return f"支持的文档 ({exts});;所有文件 (*)"


# ------------------------------------------------------------------ 读纯文本
def read_text_smart(path: Path) -> str:
    """自动探测编码读取文本（utf-8 / gb18030 / gbk ...）。"""
    raw = path.read_bytes()
    if not raw:
        return ""
    guesses: List[str] = []
    detected = chardet.detect(raw[:65536]).get("encoding")
    if detected:
        guesses.append(detected)
    guesses += ["utf-8-sig", "utf-8", "gb18030", "gbk", "big5", "latin-1"]
    seen = set()
    for enc in guesses:
        if not enc or enc.lower() in seen:
            continue
        seen.add(enc.lower())
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("utf-8", errors="ignore")


def _tidy(text: str) -> str:
    lines = [line.rstrip() for line in text.splitlines()]
    return "\n".join(lines).strip()


# ------------------------------------------------------------------ 各格式解析
def load_pdf(path: Path) -> str:
    from pypdf import PdfReader

    try:
        reader = PdfReader(str(path))
    except Exception as exc:  # noqa: BLE001
        raise FileParseError(f"PDF 打开失败：{exc}") from exc

    parts = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:  # noqa: BLE001 - 单页失败不影响整体
            text = ""
        if text.strip():
            parts.append(f"[第 {i} 页]\n{text.strip()}")
    result = "\n\n".join(parts).strip()
    if not result:
        raise FileParseError("PDF 未提取到文本，可能是扫描件（图片版），需先做 OCR。")
    return result


def load_docx(path: Path) -> str:
    from docx import Document

    try:
        doc = Document(str(path))
    except Exception as exc:  # noqa: BLE001
        raise FileParseError(f"Word 打开失败：{exc}") from exc

    parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for idx, table in enumerate(doc.tables, start=1):
        rows = []
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            parts.append(f"[表格 {idx}]\n" + "\n".join(rows))
    result = "\n\n".join(parts).strip()
    if not result:
        raise FileParseError("Word 文档内容为空。")
    return result


def load_xlsx(path: Path) -> str:
    from openpyxl import load_workbook

    try:
        wb = load_workbook(str(path), read_only=True, data_only=True)
    except Exception as exc:  # noqa: BLE001
        raise FileParseError(f"Excel 打开失败：{exc}") from exc

    parts = []
    try:
        for ws in wb.worksheets:
            rows = []
            for row in ws.iter_rows(values_only=True):
                cells = ["" if v is None else str(v).strip() for v in row]
                while cells and not cells[-1]:
                    cells.pop()
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                parts.append(f"[工作表] {ws.title}\n" + "\n".join(rows))
    finally:
        wb.close()
    result = "\n\n".join(parts).strip()
    if not result:
        raise FileParseError("Excel 内容为空。")
    return result


def load_pptx(path: Path) -> str:
    from pptx import Presentation

    try:
        prs = Presentation(str(path))
    except Exception as exc:  # noqa: BLE001
        raise FileParseError(f"PPT 打开失败：{exc}") from exc

    parts = []
    for idx, slide in enumerate(prs.slides, start=1):
        texts = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False):
                t = shape.text_frame.text.strip()
                if t:
                    texts.append(t)
        if texts:
            parts.append(f"[幻灯片 {idx}]\n" + "\n".join(texts))
    result = "\n\n".join(parts).strip()
    if not result:
        raise FileParseError("PPT 内容为空。")
    return result


def load_html(path: Path) -> str:
    from bs4 import BeautifulSoup

    raw = path.read_bytes()
    enc = chardet.detect(raw[:65536]).get("encoding") or "utf-8"
    soup = BeautifulSoup(raw.decode(enc, errors="ignore"), "lxml")
    for tag in soup.find_all(["script", "style"]):
        tag.extract()
    title = soup.title.get_text(strip=True) if soup.title else ""
    text = _tidy(soup.get_text(separator="\n"))
    if title and title not in text:
        text = f"{title}\n\n{text}"
    if not text:
        raise FileParseError("HTML 未提取到正文。")
    return text


_LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".xlsx": load_xlsx,
    ".pptx": load_pptx,
    ".html": load_html,
    ".htm": load_html,
}


# ------------------------------------------------------------------ 统一入口
def load_file(path) -> str:
    """解析任意受支持文件，返回纯文本。"""
    path = Path(path)
    if not path.exists() or not path.is_file():
        raise FileParseError(f"文件不存在：{path}")
    ext = path.suffix.lower()
    if ext in _UNSUPPORTED_HINTS:
        raise FileParseError(_UNSUPPORTED_HINTS[ext])
    if ext in _LOADERS:
        return _LOADERS[ext](path)
    if ext in SUPPORTED_EXTENSIONS:
        text = _tidy(read_text_smart(path))
        if not text:
            raise FileParseError("文件内容为空。")
        return text
    raise FileParseError(
        f"不支持的文件类型：{ext or '(无扩展名)'}。"
        f"支持：{', '.join(sorted(SUPPORTED_EXTENSIONS))}")


def iter_docs(folder=None, recursive: bool = False) -> List[Path]:
    """列出目录下所有受支持的文档。"""
    folder = Path(folder) if folder else Path(__file__).resolve().parents[1] / "samples" / "docs"
    pattern = "**/*" if recursive else "*"
    files = [
        p for p in folder.glob(pattern)
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(files, key=lambda p: p.name)
