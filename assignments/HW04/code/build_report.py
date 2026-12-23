"""Fill the M007 template from the verified HW04 outputs."""
import csv
import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HOME = Path(__file__).resolve().parents[1]
ROOT = HOME.parents[1]
OUT = HOME / "report"
IMG = HOME / "evidence"
RESULT = HOME / "results"
doc = Document(OUT / "template/HW04.docx")
P = doc.paragraphs


def fill(i, text):
    P[i].runs[0].text = text
    return P[i]


def insert(i, text="", style="Normal", new=False):
    p = P[i].insert_paragraph_before(text, style)
    if new:
        p.paragraph_format.page_break_before = True
    return p


def picture(i, name, width=15.6, extra=False, new=False):
    p = insert(i, style="实验截图", new=new) if extra else fill(i, "")
    p.paragraph_format.line_spacing = 1
    p.paragraph_format.space_after = Pt(4)
    p.add_run().add_picture(str(IMG / name), width=Cm(width))
    return p


def caption(i, text):
    p = insert(i, text, "实验截图")
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(6)
    p.runs[0].font.size = Pt(10.5)
    p.runs[0].font.color.rgb = RGBColor.from_string("344961")
    return p


def table(i, rows, widths):
    obj = doc.add_table(rows=0, cols=len(widths))
    obj.autofit = False
    for col, w in zip(obj.columns, widths):
        col.width = Cm(w)
    for n, values in enumerate(rows):
        row = obj.add_row()
        for j, value in enumerate(values):
            cell = row.cells[j]
            cell.width = Cm(widths[j])
            shade = OxmlElement("w:shd")
            shade.set(qn("w:fill"), "DBE7F1" if not n else ("F2F6FA" if n%2 else "FFFFFF"))
            cell._tc.get_or_add_tcPr().append(shade)
            p = cell.paragraphs[0]
            p.style = "实验截图"
            p.paragraph_format.line_spacing = 1.14
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(3)
            p.alignment = Align.LEFT if j == 0 else Align.CENTER
            r = p.add_run(str(value))
            r.font.size = Pt(11)
            r.bold = not n
            r.font.color.rgb = RGBColor.from_string("193A58" if not n else "182331")
    P[i]._p.addprevious(obj._tbl)


def load(name):
    return json.loads((RESULT / name).read_text(encoding="utf-8-sig"))


for i in (7, 10, 16, 24, 27, 33, 41, 43):
    P[i].paragraph_format.page_break_before = True
fill(1, "深度学习技术　　第 4 次作业　　RSOD 遥感目标检测")
picture(4, ROOT / "docs/coordination/p02/HW04.png")
fill(6, "在 Python 3.11.18 环境下，PyTorch、Ultralytics、OpenCV、NumPy 和 PyYAML 均可导入。RTX 4070 Laptop GPU 在 CUDA 13.2 下通过了矩阵乘法和非极大值抑制（NMS）检查。本次复用非 Qt 自检结果，图中的退出码 0 和总耗时对应整次检查。")
insert(7, "原始目录中有 936 张 JPG 图像与 936 份同名 XML 标注。给定的两份权重均存在，正式训练从 yolo11n.pt 开始，评估和推理使用本次训练选出的 best.pt。原有数据划分和 rsod_best.pt 均保留。")
insert(7, "实验数据与操作范围", "Heading 3")
table(7, [("对象", "用途", "处理方式"),
          ("data/raw/rsod", "课程原始数据", "只读"),
          ("hw04_s42", "复现随机划分", "转换并校正标注"),
          ("hw04_grouped", "训练、评估与推理", "隔离跨集同图")], [5.3, 5.1, 5.3])
insert(7, "下文的命令行截图由本次实测日志排版截取。路径中的点号表示工程根目录，训练进度取自同一轮运行保存的 results.csv。")
picture(9, "01_prepare.png", 13.5)
picture(10, "01_files.png", 12.2, extra=True)
fill(11, "用 seed=42 将 936 对文件按 8∶1∶1 随机划分，训练、验证、测试分别得到 749、94、93 张。每张图都有同名 XML，本次因缺标注排除 0 张。题面提到的 40 张无标注图像没有出现在本次原包中。类别和路径见 data/processed/hw04_s42/data.yaml。")
insert(12, "边界框校正", "Heading 3")
insert(12, "逐图检查尺寸并把每个框还原到原图后，发现 17 张图中有 21 个框越界。仅在处理副本上将四条边限制到图像范围内，所有框裁剪后仍有正面积，保留全部 7,400 个实例。另有 13 个框因六位小数舍入产生最多 0.0000005 的归一化边界偏差，按舍入容差复核。")
insert(12, "以 aircraft_104.jpg 第 22 个框为例，原图宽 1,044、高 915 像素。下边界原为 916，裁剪到 915 后，中心是 (1009, 898.5)，宽 48、高 33 像素。")
table(12, [("坐标表示", "第 1 项", "第 2 项", "第 3 项", "第 4 项"),
           ("VOC 原框", 985, 882, 1033, 916), ("裁剪后", 985, 882, 1033, 915),
           ("YOLO 归一化", "0.966475", "0.981967", "0.045977", "0.036066")],
      [3.7,3,3,3,3])
fill(13, "归一化让同一相对位置在不同分辨率下有相同的表示。将中心横坐标和框宽除以图宽，中心纵坐标和框高除以图高。像素值也能描述框，但本工程的 YOLO 标签按比例读取，直接写入像素会让位置和尺寸失真。")
fill(14, "固定种子可以在输入文件和排序相同时重现划分，便于比较模型。更换种子会改变各集的样本难度和少数类占比，少量目标的增减也可能引起 AP 波动。")
fill(15, "COCO 给左上角和宽高，中心为 (x + w/2, y + h/2)。VOC 给两角坐标，先取两端均值得到中心，再取两端之差得到宽高。两种格式最后都按图宽和图高归一化。")
picture(18, "02_validate.png", 12.7)
picture(19, "02_grouped.png", 11.5, extra=True)
P[19].paragraph_format.page_break_before=True
fill(20, "两次质检均为 0 条 ERROR、1 条 WARN、0 条 INFO。唯一警告 class_balance 涉及四类，飞机 5,374 个，油罐 1,698 个，立交桥 178 个，操场 150 个。最大与最小类相差 35.8 倍，超过检查器的 10 倍阈值。")
insert(21, "原脚本按文件名检查重复。进一步按文件内容计算 SHA-256，发现 936 张图片仅有 872 种不同内容，其中 21 组同图分散在不同划分。将同组图片放回同一划分，同时交换同类、目标数接近的单张图片。复查确认跨集同图为 0。组内重复仍保留，个别同图的标注数不同。")
insert(21, "例如 aircraft_428.jpg 原在训练集，文件内容相同的 aircraft_684.jpg 原在测试集。将后者和训练集中的 aircraft_1009.jpg 对调后，前两张同图都在训练集。所有交换只发生在处理副本中，未改动原始图片和 XML。")
insert(21, "分组后的样本与实例数", "Heading 3")
table(21, [("划分","图片","飞机","油罐","立交桥","操场"), ("训练",749,4355,1436,137,117),
           ("验证",94,432,169,22,18), ("测试",93,587,93,19,15)], [2.7,2.6,2.6,2.6,2.6,2.6])
fill(22, "无法正确解释标签或破坏评估独立性的问题应阻断训练，例如列数错误、未知类号和跨集重复。类别失衡这类仍可读取、但会影响结果的问题可先告警，再结合明细决定是否调整数据。")
fill(23, "类别失衡会使训练更新偏向常见目标，少数类的召回率也更容易受少量漏检影响。宏平均 mAP 给予每类同样权重，不能只看总检测数。可补充少数类场景、采用分层或重采样，并逐类检查 AP 和召回率。")

picture(26, "03_smoke.png", 14.3)
picture(27, "03_epochs.png", 15.3, extra=True)
caption(27, "上图为 CPU 试跑，下图为 GPU 正式训练。每行对应一轮，损失取自训练集，mAP 取自验证集。")
picture(27, "03_best.png", 13.9, extra=True, new=True)
P[27].paragraph_format.page_break_before = False
picture(27, "03_curves.png", 15.7, extra=True)
fill(28, "CPU 试跑取 4% 训练数据（30 张），图像尺寸 320，批量 4，一轮命令耗时 51.93 秒。小样本可尽早发现路径、标签或权重保存问题。正式训练换用 GPU，输入尺寸 416，批量 12，种子 42，使用全量训练集和 AdamW。15 轮累计 359.01 秒，平均 23.93 秒一轮，含初始化和最终复验共 384.08 秒。")
insert(29, "从第 1 轮到第 15 轮，框回归损失由 1.806 降至 1.126，分类损失由 2.542 降至 0.585。验证集 mAP50 从 0.549 升到 0.925，第 11 轮达到 0.934 后有波动。训练结束单独复验 best.pt 得到 P=0.8651、R=0.9216、mAP50=0.9215、mAP50-95=0.6104，和逐轮记录分开列示。")
P[29].paragraph_format.page_break_before = True
fill(30, "mAP50-95 对定位更严格。mAP50 在交并比（IoU）达到 0.50 时即可匹配，再按类别平均 AP。mAP50-95 从 0.50 到 0.95 每隔 0.05 计算一次并取平均。一个 IoU 为 0.64 的框能通过前三个阈值，在其余七个阈值下都不能匹配。")
fill(31, "patience 控制验证指标连续多少轮未改善后停止训练，可以减少无效计算和继续过拟合的风险。fraction 限制读取的训练集比例，适合快速验证流程。本次 CPU 试跑只用了 30 张，其结果不用于选最终模型。")
fill(32, "只要前一轮已写完检查点，后续中断就可能留下 last.pt。它记录最近一次完成保存的状态，best.pt 对应表现最好的检查点。首轮保存前中断或保存时写入失败，都不能保证有可恢复的文件。")

insert(33, "权重与评估口径", "Heading 3")
insert(33, "本次 best.pt 与 last.pt 的 SHA-256 摘要相同，符合最后一轮验证 mAP50-95 最高的记录。训练器的终末复验和独立评估使用不同的批量设置，下文统一使用批量 16 的独立评估结果。")
insert(33, "两种 mAP 的逐轮变化", "Heading 3")
rows = list(csv.DictReader((RESULT/"train.csv").open(encoding="utf-8-sig")))
table(33, [("轮次", "精确率 P", "召回率 R", "mAP50", "mAP50-95")] +
      [(row["epoch"], *[f"{float(row['metrics/'+k+'(B)']):.4f}" for k in ("precision","recall","mAP50","mAP50-95")])
       for row in (rows[0], rows[4], rows[9], rows[10],rows[-1])], [2.1,3.4,3.4,3.4,3.4])
insert(33, "第 11 轮比第 15 轮的 mAP50 高约 0.009，但 mAP50-95 低约 0.022。若只比较较宽松的 IoU 阈值，会忽略后几轮定位精度的改善。")
picture(35, "04_lab.png", 12.5)
fill(37, "先在 94 张验证图像上复验，再固定权重、尺寸 416、批量 16、conf=0.001 和 NMS IoU=0.6，对 93 张测试图像评估。两次均使用 YOLO 原生检测指标。原脚本将 maps 标为 mAP50，经核对后已改为逐类 AP50-95。")
table(38,[("划分","P","R","mAP50","mAP50-95"),
          ("验证","0.8927","0.9264","0.9243","0.6043"),
          ("测试","0.8978","0.8994","0.9245","0.6562")],[2.7,3,3,3.3,3.7])
insert(38, "逐类表现与实例数", "Heading 3", new=True)
val, test = load("metrics_val.json"), load("metrics_test.json")
classes = ["aircraft","oiltank","overpass","playground"]
table(38,[("类别","训练框","测试框","验证 AP50-95","测试 AP50","测试 AP50-95")]+[
    (name, n, test["per_class"][name]["instances"],
     f"{val['per_class'][name]['AP50-95']:.4f}", f"{test['per_class'][name]['AP50']:.4f}",
     f"{test['per_class'][name]['AP50-95']:.4f}") for name,n in zip(classes,[4355,1436,137,117])],
     [2.6,1.8,1.8,3.3,2.8,3.4])
insert(38, "按 AP50-95 衡量，立交桥在验证集和测试集上均最低。实验 2 共统计到 178 个立交桥实例，其中 137 个用于训练，只有 19 个进入测试集。标注覆盖有限，匝道和道路的边界也较难精确框定。测试 AP 从 IoU=0.50 时的 0.8560 降至多阈值平均的 0.4280，说明高重叠要求尤其影响这一类。")
insert(38, "样本数不能单独解释差距。操场只有 117 个训练实例，测试 AP50-95 却达到 0.8307。若只看测试 AP50，飞机以 0.8471 最低。飞机目标数量多，但部分目标密集且很小，缩放后容易漏检。")
picture(38, "05_aircraft_291_25.jpg", 10.1, extra=True)
caption(38, "aircraft_291.jpg 含 77 个真值框，右侧密集的小目标未被完整检出。")
insert(38, "该图在 COCO 索引中编号为 21。文件名按升序从 1 编号，类别号为 YOLO 类号加 1。其中一个飞机框的类别号为 1，左上角为 (182.30, 21.12)，宽 62.80、高 52.11 像素，置信度 0.8359。")
fill(39, "评估时使用低 conf 可以保留更多低分候选，使精确率和召回率曲线覆盖更高召回区间。若预先丢掉这些框，后面降低阈值也无法找回它们，AP 可能被低估。")
fill(40, "先用验证集选择权重和模型设置，再锁定配置，用测试集报告最终表现。若根据测试成绩反复选模型，就会把测试信息带进决策，导致对新数据的表现估计偏乐观。")
picture(42, "04_test.png", 13.4, extra=True)
picture(42, "04_pr_test.png", 14.4, extra=True)
fill(42, "用 --export-coco 和 --plot-pr 同步保存 predictions.json 和 PR 曲线。验证集和测试集分别剔除 2 个、1 个零面积框，导出 4,686 和 4,802 条。图像 ID、类别号、像素框、分数及条数均通过回读检查。")
insert(43, "在 IoU=0.50 下，将导出分数阈值从 0.25 提至 0.50，立交桥的正确检出从 15 个降至 11 个，精确率从 0.7895 提至 0.9167，召回率从 0.7895 降至 0.5789。图中绿色曲线在高召回区间下降明显，追求找全目标需要接受更多误报。")
insert(43, "以上按评估批次的输出计数，NMS IoU 为 0.6。实验 5 逐帧推理取 0.7，候选数会有差异。")
picture(45, "05_counts.png", 13.0)
fill(47, "固定 best.pt、416 像素和 NMS IoU=0.7，两次各保存 93 张标注图。提高 conf 后，低分候选被过滤，检测框少了 114 个（16.0%）。FPS 含绘框和保存耗时，单次差异不足以说明提速。")
table(48, [("conf","飞机","油罐","立交桥","操场","总数","平均 FPS"),
           ("0.25",571,104,22,16,713,"10.42"),("0.50",474,98,12,15,599,"11.03")],
      [2,2,2,2.3,2,2.2,3.2])

insert(48, "同一输入下的检测框变化", "Heading 3", new=True)
for stem, label in [("aircraft_291", "图一　飞机场右上方的 0.49 分检测框在高阈值下被滤除。"),
                    ("overpass_16", "图二　立交桥的两个候选得分分别为 0.30 和 0.28，提高阈值后均被滤除。")]:
    pp=insert(48, style="实验截图")
    pp.paragraph_format.line_spacing=1
    for k in ("25","50"):
        if k == "50":
            pp.add_run("  ")
        pp.add_run().add_picture(str(IMG/f"05_{stem}_{k}.jpg"), width=Cm(7.58))
    caption(48,label)
insert(48,"两行均为左图 conf=0.25、右图 conf=0.50。立交桥图有 1 个真值框，右图没有任何检测框，产生了漏检。左图虽有 2 个候选，也不能将它们算作 2 个正确目标。")
fill(49, "stream=True 按帧返回结果，当前帧绘制、统计后即可释放，无需保存整段视频的全部结果。长视频和持续输入因此能控制内存占用，也能在逐帧回调间响应停止信号。")
fill(50, "conf 先按分数筛去低置信度候选。随后 NMS 保留高分框，并按 IoU 阈值抑制重叠过大的同类候选。提高 conf 可能漏掉低分真目标，降低 NMS 的 IoU 阈值则可能误删相邻目标。")
P[51].paragraph_format.page_break_before=True
picture(52, "05_cli.png", 15.6, extra=True)
fill(52, "统一入口 hw04_cli.py 调用已有的质检与推理服务。validate 接收 --yaml，infer 接收 --weights、--source、--imgsz、--conf 和 --iou。需要保存标注帧时可用 --output-dir 指定 runs/infer 下的新子目录。")
doc.add_paragraph("参数传递与回归验证", "Heading 3")
doc.add_paragraph("最初测试发现，推理配置遍历键值对时没有分别取出键和值，导致传给模型的参数字典为空。修复后，自动化测试可直接检查模型收到的阈值和图像尺寸，两次对照也出现了预期的检测数差异。")
doc.add_paragraph("验证程序读取标准输出中的 JSON。validate 的数量与警告和实验 2 一致，缺失路径返回退出码 2。infer 使用 --no-save 复核实验 5，在 0.25 阈值下同样得到 93 帧和 713 个框，各类计数全部匹配。")
doc.add_paragraph("单独测试停止功能时，在收到第 3 帧后设置取消信号。进度回调停在 3/93，程序返回提前结束。图片目录已实测，单图、视频和摄像头只核对了来源识别逻辑，未调用摄像头。")
doc.core_properties.author=""
doc.core_properties.last_modified_by=""
doc.core_properties.title="YOLO 目标检测训练平台"
doc.core_properties.comments=""
assert not any("[" in p.text or "]" in p.text for p in doc.paragraphs)
assert len([p for p in doc.paragraphs if p.style.name == "思考题作答"]) == 12
path = OUT / "HW04-目标检测实验报告.docx"
doc.save(path)
print("Public document:", len(doc.inline_shapes), "images,",len(doc.tables),"tables.")


def personal_copy():
    ident = json.loads((ROOT / ".coordination-local/identity.json").read_text(encoding="utf-8-sig"))
    sid, name, group = [ident[k] for k in ("student_id","name","class_name")]
    assert isinstance(sid, str) and sid.isdigit() and len(sid)==8
    assert all(s.strip() and not set('<>:"/\\|?*').intersection(s) for s in (name, group))
    row = f"学号　{sid}　　　姓名　{name}　　　班级　{group}"
    fill(1, row)
    target = HOME / "private" / f"{sid}-{name}-{group}-第4次作业.docx"
    target.parent.mkdir(exist_ok=True)
    doc.save(target)
    saved = Document(target)
    assert saved.paragraphs[1].text == row
    assert target.name.split("-")[:2] == [sid,name] and target.name.endswith(group+"-第4次作业.docx")
    assert len(saved.inline_shapes)==len(doc.inline_shapes)
    print("Private ID row and name check: PASS")


if __name__ == "__main__":
    try:
        personal_copy()
    except Exception:
        raise SystemExit("Private copy could not be verified.")
