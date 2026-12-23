"""Fill the local M007 template. Run with --named only for the private deliverable."""
import argparse
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

from docx import Document
from docx.shared import Pt
from docx.text.paragraph import Paragraph
from docx.enum.text import WD_ALIGN_PARAGRAPH

REPORT = Path(__file__).resolve().parent
HW = REPORT.parent
TEMPLATE = REPORT / "template" / "HW05.docx"
SOURCE = TEMPLATE.read_bytes()
assert sha256(SOURCE).hexdigest() == "c5c3fdd9f7741efe89d93e080461c55bd42fefece90979c96cc34ed2fdfad016"
DOC = Document(BytesIO(SOURCE))
PARAS = list(DOC.paragraphs)
for paragraph in PARAS:
    paragraph._p.getparent().remove(paragraph._p)

SEC = [None, 2, 10, 19, 28, 37, 48]


def slot(index, text=None, page=False):
    ref = PARAS[index]
    copy = deepcopy(ref._p)
    DOC._element.body.insert_element_before(copy, "w:sectPr")
    p = Paragraph(copy, DOC._body)
    if text is not None:
        assert len(p.runs) == 1
        p.runs[0].text = text
    if page:
        p.paragraph_format.page_break_before = True
    return p


def start(i, page=True):
    slot(SEC[i], page=page)
    slot(SEC[i] + 1)


def heading(text, page=False):
    p = DOC.add_paragraph(text, "Heading 3")
    if page:
        p.paragraph_format.page_break_before = True


def pic(names, width=440, caption=None):
    p = DOC.add_paragraph(style="实验截图")
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.keep_with_next = bool(caption)
    for i, name in enumerate(names.split()):
        path = HW / "evidence" / (name + ".png")
        if not path.is_file():
            path = HW / "results" / "outputs" / "figures" / (name + ".png")
        if i:
            p.add_run("  ")
        shape = p.add_run().add_picture(str(path), width=Pt(width))
        shape._inline.docPr.set("descr", caption or name.replace("_", " "))
    if caption:
        c = DOC.add_paragraph(caption, "表格说明")
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER


def parts(i):
    text = (REPORT / "notes" / f"{i:02d}.md").read_text(encoding="utf-8").strip()
    return [s.strip().split("\n\n") for s in re.split(r"(?m)^## ", text)]


def results(i, page=False):
    slot(SEC[i] + 3, page=page)
    for s in parts(i)[0][1:]:
        slot(SEC[i] + 4, s)


def qa(i, page=False):
    slot(SEC[i] + 5, page=page)
    pairs = parts(i)[1:]
    assert len(pairs) == (2 if i == 1 else 3)
    for j, (q, a) in enumerate(pairs):
        p = slot(SEC[i] + 6 + j, q)
        p.runs[0].bold = True
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(5)
        DOC.add_paragraph(a, "Normal")


def extension(i):
    paragraphs = (REPORT / "notes" / "90.md").read_text(encoding="utf-8").split("\n# ")[i]
    for part in paragraphs.strip().split("\n\n")[1:]:
        slot((47, 58)[i], part)


def compose():
    slot(0)
    slot(1, "中文新闻标题分类与检索　　600 条语料　　5 个类别")
    start(1, False)
    pic("01_stats", 423)
    pic("01_split", 423)
    pic("label_dist length_dist", 215, "图 1　类别计数与清洗后的标题长度分布")
    results(1, True)
    DOC.add_paragraph("运行环境为 Python 3.11.18，使用单线程 CPU。实验脚本通过 lab.py 读取原始语料，将本次图表与模型写入单独目录。后文的命令截图来自运行日志窗口，完整输出另行保存。", "Normal")
    qa(1)

    start(2)
    pic("02_modes_cut", 425)
    pic("02_words", 425)
    pic("top_words", 255, "图 2　注册自定义词后的高频词前 15 名")
    results(2, True)
    DOC.add_paragraph("词典注册只影响本次分词进程。后续每个实验在新进程运行，分类训练和推理都使用默认精确模式及工程停用词表，避免只在推理时临时合词。", "Normal")
    qa(2)

    start(3)
    pic("03_keywords", 431, "图 3　同一句话的两组关键词与全语料的三个主题")
    results(3)
    qa(3, True)
    start(4, False)
    pic("04_search_hits", 440, "图 4　TF-IDF 检索前五名与降维后的向量示例")
    results(4, True)
    qa(4)

    start(5)
    heading("朴素贝叶斯与五类测试结果")
    pic("05_nb_report", 423)
    heading("线性支持向量机")
    pic("05_svm_summary", 423)
    heading("TextCNN 的五轮训练")
    pic("05_cnn_epochs", 423)

    heading("测试集混淆矩阵", True)
    pic("confusion_nb confusion_svm", 216, "图 5　左为 NB，右为 SVM。行表示真实类别，列表示预测类别。")
    DOC.add_paragraph("三种模型每类召回率相同。科技和体育均为 24/24，财经为 22/23（95.65%），娱乐为 23/24（95.83%），社会为 24/25（96.00%）。", "Normal")
    heading("训练过程")
    pic("train_curve_nb train_curve_svm", 210, "图 6　NB 与 SVM 各记录一次拟合后的训练准确率。")
    pic("train_curve_cnn", 352, "图 7　TextCNN 的训练损失（左轴）与训练准确率（右轴）")

    heading("模型复核与输出文件", True)
    pic("05_compare", 440, "图 8　重载三个模型后复算的指标与误判记录")
    pic("99_outputs_dirs", 424, "图 9　此次运行生成的三个模型与九张结果图")
    DOC.add_paragraph("三次训练都只使用 480 条训练记录。朴素贝叶斯和线性 SVM 从训练集提取单词及相邻词对的 TF-IDF，TextCNN 也只用训练集建词表。复核时按原始行号逐条比对，三个模型的测试顺序完全一致。", "Normal")
    results(5, True)
    qa(5)

    slot(46, page=True)
    pic("90_cli", 435, "图 10　从标准输入读取四条标题，按原顺序输出 JSON")
    pic("90_cli_tests_summary", 435)
    extension(0)

    start(6)
    for j in range(1, 5):
        pic(f"06_{j}", 424)
    results(6, True)
    qa(6)
    slot(57, page=True)
    pic("90_features", 440, "图 11　固定测试集与分类器后的特征对照")
    extension(1)
    DOC.add_paragraph("词表全部覆盖只说明这些词在训练中出现过。语料来自有限的模板，换成包含新实体的新闻后，覆盖率和误判分布都可能变化。", "Normal")
    props = DOC.core_properties
    props.author = props.last_modified_by = props.comments = props.keywords = ""
    props.title = PARAS[0].text
    props.subject = "深度学习技术 第 5 次作业"
    assert not any(re.search(r"\[.+?\]", p.text) for p in DOC.paragraphs)
    assert sum(p.style.name == "思考题作答" for p in DOC.paragraphs) == 17


def named_copy():
    identity = json.loads((HW.parents[1] / ".coordination-local" / "identity.json").read_text(encoding="utf-8-sig"))
    sid, name, group = (identity[k] for k in ("student_id", "name", "class_name"))
    if not re.fullmatch(r"[0-9]{8}", sid) or not all(
            v.strip() and not re.search(r'[<>:"/\\|?*\x00-\x1f]', v) for v in (name, group)):
        raise ValueError("核对身份字段")
    dest = HW / "private" / f"{sid}-{name}-{group}-第5次作业.docx"
    if dest.exists():
        raise FileExistsError("具名稿已存在，保留原件")
    doc = Document(REPORT / "HW05.docx")
    p = doc.paragraphs[1]
    p.runs[0].text = f"学号　{sid}　　　姓名　{name}　　　班级　{group}"
    dest.parent.mkdir(exist_ok=True)
    with dest.open("xb") as stream:
        doc.save(stream)
    readback = Document(dest)
    assert readback.paragraphs[1].text == p.text
    assert len(readback.inline_shapes) == len(doc.inline_shapes)
    print("具名稿已核验，身份栏及文件名一致。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--named", action="store_true")
    if parser.parse_args().named:
        named_copy()
    else:
        compose()
        DOC.save(REPORT / "HW05.docx")
        print("HW05.docx", len(DOC.inline_shapes), "images")
