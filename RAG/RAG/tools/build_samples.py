# -*- coding: utf-8 -*-
"""生成教学用多格式语料（Word / PDF / PPT）。

为什么要有这个脚本：
  ``samples/docs`` 里的 md/txt/csv 是直接手写的文本语料，而 docx/pdf/pptx
  是二进制格式，不方便用文本编辑器维护。本脚本用 python-docx、reportlab、
  python-pptx 把同一批知识点生成成二进制文档，用来演示「多格式解析」这一环节。

运行：
    .\\.venv\\Scripts\\python.exe tools\\build_samples.py

产物：
    samples/docs/08_RAG工程实践要点.docx
    samples/docs/09_向量数据库选型.pdf
    samples/docs/10_大模型微调与部署.pptx
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DOCS = ROOT / "samples" / "docs"

# ============================================================ 08 Word
DOCX_TITLE = "RAG 工程实践要点"

DOCX_SECTIONS = [
    ("一、上线前的最小检查清单", [
        "知识库是否有明确的文档来源与更新责任人。没有责任人的知识库，三个月后必然变成垃圾场。",
        "嵌入模型是否固定并记录版本。同一知识库必须始终使用同一个嵌入模型，换模型等于换了一套坐标系。",
        "切分参数是否记录在知识库元数据里。后续排查“为什么这段没检索到”时要靠它复现。",
        "相似度阈值是否经过实测定标。阈值凭感觉设定，会导致要么大面积拒答，要么大量幻觉。",
        "是否配置了拒答话术与来源展示。用户看到“知识库未包含该内容”，比看到一个编造的答案要好得多。",
    ]),
    ("二、性能优化的四个抓手", [
        "批量嵌入：把文本按 32 条一批送入模型，比逐条编码快三到五倍，显存与内存占用也更平稳。",
        "结果缓存：对高频重复问题缓存检索结果与答案，可在会话层做，注意设置过期时间。",
        "异步与并发：文档解析和向量化是 IO 与计算混合型任务，放进后台线程，界面不卡顿。",
        "增量更新：文档以路径哈希作为身份，重复入库时先按 doc_id 删除旧分块再写入，避免重复堆积。",
    ]),
    ("三、最容易被忽略的工程坑", [
        "中文路径：部分 C 扩展在非 ASCII 路径下读写文件会静默失败，涉及 Qt 与 OpenCV 时尤其明显。",
        "编码不一致：Windows 上的历史文档大量是 GBK，读文件必须先探测编码，否则中文全变问号。",
        "文件句柄占用：长期运行的进程打开本地数据库后，删除目录会失败，需先关闭客户端。",
        "集合命名约束：Chroma 只接受 3 到 512 个 ASCII 字符作为集合名，中文库名要放到 metadata。",
        "距离与相似度：Chroma 的 cosine 返回的是距离，展示与排序前必须换算成 1 - distance。",
    ]),
    ("四、监控什么指标", [
        "检索侧：Top-1 相似度分布、Recall@K、拒答率。三者一起看，才知道是检索退化还是阈值设错。",
        "生成侧：平均答案长度、引用编号命中率、用户点踩率。",
        "系统侧：单题端到端耗时、嵌入服务耗时、向量库查询耗时。",
    ]),
]


def build_docx(path: Path) -> Path:
    from docx import Document
    from docx.shared import Pt

    doc = Document()
    doc.styles["Normal"].font.name = "宋体"
    doc.styles["Normal"].font.size = Pt(11)
    doc.add_heading(DOCX_TITLE, level=0)
    doc.add_paragraph("本文档由 tools/build_samples.py 自动生成，用于演示 Word 文档解析。")
    for title, bullets in DOCX_SECTIONS:
        doc.add_heading(title, level=1)
        for text in bullets:
            doc.add_paragraph(text, style="List Bullet")
    doc.save(str(path))
    return path


# ============================================================ 09 PDF
PDF_TITLE = "向量数据库选型对比"

PDF_PARAS = [
    ("一、选型的四个判断维度",
     "选向量数据库先看四件事：数据规模（万级、百万级还是亿级）、是否需要持久化与增量更新、"
     "部署形态（嵌入式、单机服务、分布式集群）、以及团队是否已有成熟的数据库运维能力。"
     "四个维度里任意一个判断错，后面都会返工。"),
    ("二、常见方案对比",
     "Chroma：嵌入式优先，Python 原生，几行代码即可持久化到本地目录，适合教学、原型和小规模知识库，"
     "万级向量表现良好，缺少分布式能力。"
     "FAISS：Facebook 开源的向量检索库，索引类型最丰富（IVF、PQ、HNSW 等），性能强，"
     "但只是库不是数据库，持久化、增删改、元数据过滤都要自己实现。"
     "Milvus：面向亿级向量的分布式数据库，支持多种索引与标量过滤，需要独立部署与运维，适合生产级中台。"
     "Qdrant：Rust 实现的向量数据库，单机性能好，过滤能力强，提供 Docker 一键部署，介于轻量与分布式之间。"
     "pgvector：PostgreSQL 扩展，把向量存进关系库，能直接用 SQL 做向量检索与业务表关联，"
     "适合已有 PostgreSQL 且数据量在百万级的团队。"),
    ("三、检索延迟的量级",
     "十万级向量在单机 HNSW 索引下，单次 Top-10 查询通常在毫秒级；"
     "百万级仍在十毫秒量级，但构建索引的时间与内存占用会显著上升；"
     "亿级必须依赖分片与倒排，单机方案不再适用。"),
    ("四、本实验为什么选 Chroma",
     "教学场景需要零运维、可持久化、能被 Python 直接调用，并且能直观看到“一个集合就是一份知识库”。"
     "Chroma 的 PersistentClient 满足全部要求，安装即用，同一条数据流与生产环境一致，"
     "后续替换为 Milvus 或 pgvector 时，只需替换 store 模块的实现，其余流水线不动。"),
]


def build_pdf(path: Path) -> Path:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("cn-title", parent=styles["Title"], fontName="STSong-Light",
                                 fontSize=18, leading=24)
    h_style = ParagraphStyle("cn-h", parent=styles["Heading2"], fontName="STSong-Light",
                             fontSize=13, leading=20, spaceBefore=6, spaceAfter=4)
    body_style = ParagraphStyle("cn-body", parent=styles["BodyText"], fontName="STSong-Light",
                                fontSize=10.5, leading=18, firstLineIndent=21)

    doc = SimpleDocTemplate(str(path), pagesize=A4,
                            leftMargin=22 * mm, rightMargin=22 * mm,
                            topMargin=20 * mm, bottomMargin=20 * mm)
    flow = [Paragraph(PDF_TITLE, title_style), Spacer(1, 6)]
    flow.append(Paragraph("本文档由 tools/build_samples.py 用 reportlab 生成，用于演示 PDF 解析。",
                          body_style))
    for head, body in PDF_PARAS:
        flow.append(Paragraph(head, h_style))
        flow.append(Paragraph(body, body_style))
    doc.build(flow)
    return path


# ============================================================ 10 PPTX
PPTX_SLIDES = [
    ("大模型微调与部署", ["从 LoRA 到线上服务的工程视角", "配套实验：RAG 检索增强生成"]),
    ("什么时候该微调，什么时候该 RAG", [
        "知识会频繁变化 → 用 RAG，改文档即可生效",
        "需要改变说话风格、输出格式 → 用微调",
        "私有知识且必须给出出处 → 用 RAG",
        "领域术语理解不到位、指令跟随差 → 用微调",
        "工程上常见组合：微调塑风格 + RAG 供事实",
    ]),
    ("LoRA 与 QLoRA", [
        "LoRA：冻结原权重，只在注意力层旁挂低秩矩阵 A、B，参数量降到原来的百分之一量级",
        "秩 r 常取 8 到 64，r 越大容量越强、显存越高",
        "QLoRA：把基座量化为 4bit，再训练 LoRA，7B 模型单卡 24GB 即可微调",
        "微调后可用 merge_and_unload 把 LoRA 权重合并回基座，推理无额外开销",
    ]),
    ("显存估算与量化", [
        "推理显存 ≈ 参数量 × 字节数：FP16 约 2 字节/参数，INT8 约 1，INT4 约 0.5",
        "7B 模型 FP16 约 14GB，加 KV Cache 与框架开销通常要 18GB 以上",
        "训练显存远高于推理：优化器状态、梯度、激活值都要占，LoRA 可把训练显存压到推理的一倍左右",
        "量化会带来精度损失，问答类任务通常可接受，长链推理要谨慎评估",
    ]),
    ("部署形态", [
        "Ollama：本地一键拉起，适合个人开发与教学演示",
        "vLLM：PagedAttention + 连续批处理，吞吐高，适合生产 API 服务",
        "TGI / SGLang：同类推理框架，各有调度优化侧重",
        "对外统一暴露 OpenAI 兼容的 /chat/completions 接口，业务侧无需感知后端实现",
    ]),
    ("实验建议", [
        "先用 RAG 跑通“检索 + 生成 + 引用”的完整链路",
        "再用评测集量化检索与生成质量，定位瓶颈",
        "确认瓶颈在“表达风格”而非“知识缺失”后，再考虑微调",
    ]),
]


def build_pptx(path: Path) -> Path:
    from pptx import Presentation
    from pptx.util import Pt

    prs = Presentation()
    for idx, (title, bullets) in enumerate(PPTX_SLIDES):
        layout = prs.slide_layouts[0] if idx == 0 else prs.slide_layouts[1]
        slide = prs.slides.add_slide(layout)
        slide.shapes.title.text = title
        body = slide.placeholders[1].text_frame
        body.text = bullets[0]
        for line in bullets[1:]:
            para = body.add_paragraph()
            para.text = line
            para.font.size = Pt(18)
    prs.save(str(path))
    return path


def main() -> int:
    DOCS.mkdir(parents=True, exist_ok=True)
    made = []
    for builder, name in ((build_docx, "08_RAG工程实践要点.docx"),
                          (build_pdf, "09_向量数据库选型.pdf"),
                          (build_pptx, "10_大模型微调与部署.pptx")):
        target = DOCS / name
        try:
            builder(target)
            made.append((name, target.stat().st_size))
        except Exception as exc:  # noqa: BLE001
            print(f"[失败] {name}: {exc}")
    print("=" * 60)
    for name, size in made:
        print(f"生成 {name:<32} {size / 1024:6.1f} KB")
    print("=" * 60)
    print(f"共 {len(made)} 个二进制语料，目录：{DOCS}")
    return 0 if len(made) == 3 else 1


if __name__ == "__main__":
    raise SystemExit(main())
