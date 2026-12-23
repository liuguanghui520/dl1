"""Fill the original HW06 template in memory. All output paths are create-only."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED
from io import BytesIO
from datetime import datetime
import json
import re
import sys

from lxml import etree
from docx import Document
from docx.shared import Cm
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

HW = Path(__file__).resolve().parents[1]
BASE = HW.parents[1]
SOURCE = HW / 'report/template/HW06.docx'
RUN = HW / 'results/R01'
EVIDENCE = HW / 'evidence/R01'
REFERENCE = 'ed5e98bf3db008da5531e38854843295b587d7a5ebeeb447dd4f5d92719b7cb5'
assert sha256(SOURCE.read_bytes()).hexdigest() == REFERENCE
doc = Document(SOURCE)
p = doc.paragraphs
tables = doc.tables
assert len(p) == 102 and len(tables) == 5


def fill(par, value):
    if par.runs:
        par.runs[0].text = value
        for r in par.runs[1:]:
            r.text = ''
    else:
        par.add_run(value)


def cell(i, row, col, value):
    fill(tables[i].cell(row, col).paragraphs[0], value)


def add_pic(par, name, width):
    path = EVIDENCE / (name + '.png') if isinstance(name, str) else name
    fill(par, '')
    par.paragraph_format.line_spacing = 1.0
    shape = par.runs[0].add_picture(str(path), width=Cm(width))
    shape._inline.docPr.set('descr', path.name)


def before(n, name, width=15.6):
    add_pic(p[n].insert_paragraph_before(style='实验截图'), name, width)


def paragraph(n, text, style='Normal'):
    return p[n].insert_paragraph_before(text, style=style)


def newpage(n):
    p[n].paragraph_format.page_break_before = True


for i in (10, 18, 27, 29, 38, 41, 46, 55, 64, 68, 75, 80, 85, 89, 96):
    newpage(i)

values = {
    1: '深度学习技术　　第 6 次作业　　离线实验报告',
    6: '本地 BGE 对中文探针输出 512 维单位向量，隔离库写入与回查命中同一 ID。将临时副本的 config.json 改名后，后端切换到 hash，恢复配置后重新选回 bge。两者维度相同，但 hash 只统计字符片段，降级分数不能代表语义检索能力。',
    8: '文档与问题应使用同一版分词器和权重。即使新模型维度不变，坐标含义也可能改变。固定本地版本便于复现，升级后需重建索引并重新校准阈值。',
    9: 'ENV_WARN 表示尚可降级演示，缺模型时脚本仍会输出降级版 ENV_OK。ENV_FAIL 表示缺必要依赖或库目录不可写。这里复用非 Qt 自检，通过依据是实际编码、库读写和退出码 0。',
    14: '六种格式共 10 份，全部解析成功，合计 12,856 字。PDF 只有一页，提取的 822 字带页码，行末可见版面换行。PPTX 有六张幻灯片，818 字按幻灯片编号及文本框顺序组织。前 300 字预览已能区分两种来源标记。',
    16: '扫描 PDF 的图像没有可直接提取的文字层。应逐页做 OCR，保留页码，对置信度低的片段和表格人工核对。普通文本先探测编码，再尝试候选编码，最后抽查中文与符号。',
    17: 'Excel 每行代表一条记录，用竖线保留字段边界，便于按文本入库。合并单元格和二维位置可能丢失，需保留表头与原表。本次样本为 CSV，预览中仍是逗号分隔。',
    22: '块长同为 200 字时，加入 60 字重叠使块数从 81 增到 108。500/80 的第一对块共享前块尾部 80 字。零重叠可能让操作条件与结论分处两块。其余各组同时改变了两项参数。',
    24: '中文多按字估算，英文多用 token。不同分词器拆分方式不同，300–600 字只作起点，实际应核对编码长度和截断率。',
    25: '硬切会截断术语或割裂前提。样例第二块从“xcel”开始，单看开头已经丢了 Excel 的首字母。应优先保留段落和句界。',
    26: '滑窗步长等于块长减重叠。重叠达到块长时无法前进，接近块长时则产生大量重复计算。',
    28: 'step2_my_split.py 先按段落、句子及滑窗产生单元，再合并并保留尾部。四组共 40 次文档对照，250 块文本和 210 对重叠位置均一致，9 项边界测试通过。',
    33: '同义改写得 0.7298，主题相关 0.6343，部分相关 0.4722，无关句对为 0.3524、0.2457。用 0.8 作门槛会漏掉这对同义句。',
    35: 'L2 归一化把非零向量长度变为 1，降低长度对打分的影响。此时余弦公式的分母为 1，内积直接等于余弦相似度。',
    36: '同一对改写在 hash 下只有 0.02068，比 BGE 低 0.70909。换词后共享的连续二字、三字片段减少，字面匹配难以保留原意。',
    37: '“苹果手机”与“苹果很甜”得 0.72431，高于它与“苹果手机如何充电”的 0.64676。短句中的共同词会干扰消歧，可补足语境再查。',
    42: '两轮都用 BGE、500/80 和同一批语料，均为 10 篇、35 块，耗时分别为 6.83 和 6.37 秒，库目录均占 804.0 KB。内部集合名使用 ASCII 以满足存储接口的命名约束，中文显示名保存在元数据中，方便使用者识别。',
    44: '会改变。工程以小写绝对路径的摘要生成 doc_id，模拟改名得到不同 ID。保留旧记录再入库会重复召回，可用持久文档 ID 追踪改名，并另存内容摘要和版本。',
    45: '每批 32 条可限制序列化体积与内存峰值，代价是增加调用次数。脚本逐文档分批，本次单篇最多只有 5 块，没有触发第二批，无法用这两次耗时证明 32 最优。',
    50: 'q03 补充“检索失败”和“切分不合理”后从第 2 升至第 1。q17 加入知识卡片与 Chunk 后从第 4 升至第 1，含来源提示。q01、q10 仍为第 2。改写结果不计入基准。',
    52: '生成器能读多块。首选准确率只看第一项，Recall@K 衡量前 K 块能否找到标注来源。K 从 1 增至 5，多命中 4 题，非标注来源从 4 块增到 51 块。这些块中也可能有相关证据。',
    53: 'MRR 为 (13 + 3/2 + 1/4) / 17 ≈ 0.868。第二升到第一时，倒数名次由 0.5 变为 1，Recall@3 保持不变。只展示少量结果时应更关注 MRR。',
    54: 'q03 首条是提示词工程，第二条才是 RAG 基本原理。只给第一条容易把检索失败归结为提示词问题，前三条能补回切分相关证据。',
    59: '两题按图中顺序，严格版为 2,680 和 2,048 字，约 4,020 和 3,072 token。简明版为 2,538 和 1,906 字，要点对照版为 2,566 和 1,934 字。system 固定角色和约束，同模板可缓存。user 携带每次变化的问题和候选原文。总长含拼接标头，token 取字符数乘 1.5 后向下取整。',
    61: '编号把答案中的论断关联到原文和块号，方便回查和纠错。仅有编号不能证明引文支持具体论断，仍要逐句核对。',
    62: '截到 700 字可能去掉句末的限制条件或例外。本库最长 500 字，未触发截断。更长资料可在句末截取，并保留必要的上下句。',
    63: 'K 从 5 增到 10，两题各模板分别多出 1,987 和 2,410 字。严格版增至 4,667 和 4,458 字。额外上下文增加推理成本，也会挤占回答空间。',
    68: '远域 5 题最高分为 0.265–0.389，全部拒答。GIL 得 0.543，系统却摘录 RAG 和多头注意力，未解释 GIL。应补充同领域负例，并在作答前检查关键实体和定义是否有证据。LLM 未测，表中仅评价离线结果。',
    70: '先判分数能在证据不足时直接停止，避免浪费生成开销。生成后的自查仍受模型自身偏差影响，可能放过原来的错误。GIL 案例也表明，仅用相似度不能保证可答。',
    71: '上限取决于候选块和句子排序。离线生成按二字片段重合度及检索分选取最多四句，标题容易占位，跨句推理和归纳能力有限。',
    72: '0.20 会放过全部远域题。提高到 0.60 可挡住 GIL，却误拒 5 道正题。当前选 0.42，后续应按误答与误拒成本，在另留的同域和远域样本上定标。',
    74: 'step7_my_threshold.py 逐个检查候选，只要有一项达到阈值即接受，空命中拒答。固定每题前五块，三档共 69 个判定均与参考一致。等号、略低于阈值、乱序与空命中四项测试均通过。',
    81: '表中召回率按每次实际返回范围内的前五块计算。K=3 时只看见三块，排在第四的 q17 无法计入，MRR 也相应降低。三组 Recall@1、Recall@3 都为 0.765、0.941，拒答率均为零。问答耗时采用脚本统计，不包含前一次单独检索的模型加载时间。',
    83: '覆盖率只计参考词是否出现。正确的同义改写可能被漏记，含关键词的错误否定句也可能计分。K=5 时 q05、q07、q11 虽首条命中文档，覆盖率仍为零，需进一步区分块内是否有答案和抽取器是否选中证据。',
    84: '把答案拆成可核验的陈述，按引用号定位原块。先比对原句，再由两人独立核对主体、条件和否定范围，标为支持、矛盾或证据不足，复审分歧。报告支持陈述占比与矛盾数，拒答另计。这样无需评判模型。',
    88: '从建库记录、检索日志和评测报告核对同一集合。以原题库 17 个 ID 为准，比较题文、标注、首条来源、分数与首个正确名次。未命中贡献零，按 17 题复算 Recall@1、Recall@3、Recall@5 和 MRR，与两份报告的最大绝对误差为 0.00035294，符合三位小数舍入。',
    91: '固定同一库 35 块、17 题和前五名口径。BM25 提取中文二元组和小写字母数字串，k1=1.5、b=0.75。RRF 对两路各前 10 块按文档 ID 与块号合并，每路贡献 1/(60+名次)。融合分不套用余弦阈值。',
    95: 'RRF 改善 2 题、退步 3 题、持平 12 题。q17 的同一块排第 4 和第 6，合并后排第 1。q03 的两路最佳证据分别是第 3 和第 2 块，各自只获一路支持，融合后排第 8 和第 6，均掉出前五。',
    98: '两项独立实现位于 RAG/RAG/steps/ 下的 step2_my_split.py 与 step7_my_threshold.py。混合检索使用 ragcore/hybrid.py 和 steps/step5_hybrid.py。离线回归入口为 tests/test_hw06_regression.py，完整命令见附件 README.md。',
    100: '下图列出 results/R01/ 中的代表文件，完整清单共 34 项。每项子目录保留 console.txt，图中行号对应实测日志。截图来自离线日志视图，路径已脱敏。',
    101: 'answers.md、eval_report.md 和 metrics.png 仅有离线实测。两项外部对照未运行，未生成 LLM 答案、指标图或质量差异结论。',
}
for idx, value in values.items():
    fill(p[idx], value)

for idx, name, width in [
    (4, BASE / 'docs/coordination/p02/HW06.png', 14.8),
    (12, 'load', 15.6), (20, 'split_short', 14.2), (31, 'matrix', 12.8),
    (40, 'build1', 13.4), (48, 'search', 15.5), (57, 'source', 15.2),
    (66, 'answer', 14.4), (77, 'k5', 14.6), (87, 'regression', 15.7),
    (93, RUN / 'hybrid/output/steps/step5_hybrid/comparison.png', 14.2),
]:
    add_pic(p[idx], name, width)
before(21, 'chunk_count', 10.6)
before(28, 'my_split', 15.6)
paragraph(29, '切分边界如何核对', 'Heading 3')
paragraph(29, '我先比较每个文档的块数和逐块文本，再从指定重叠量向下寻找相邻两块首尾相同的最长片段。以第一篇文档为例，首块有 494 字，其中从位置 414 到末尾的 80 字与下一块开头一致。对照表保留两套区间，起点从 0 算，终点不计入。')
paragraph(29, '首对验证通过，不代表所有相邻块都保留了指定字数。500/80 组的 25 对相邻块中，23 对首尾完全匹配 80 字。200/60 组有 98 对，其中 74 对匹配 60 字，另有 17 对未找到逐字匹配的重叠。')
paragraph(29, '边界测试', 'Heading 3')
paragraph(29, '测试覆盖空白输入、段内单换行、最小块长、句末标点、重叠传递、拼接超限、长句滑窗、过大重叠与首尾位置。当前缀和下一单元合起来仍超限时，先输出装满的一块，再保留余串，这类边界可能没有完整重叠。')
before(32, 'pairs_short', 11.1)
before(41, 'build2', 13.4)
paragraph(42, '重建与重复写入的区别', 'Heading 3')
before(42, 'update', 15.3)
paragraph(43, '两次重建使用不同集合，只能说明流程可复现。为检验增量覆盖，我在第二个集合里再次写入首篇的 5 块。写入时间改变，库内仍为 10 篇 35 块，逐块 ID、文本和其他文档记录均未改变。')
paragraph(43, '系统先按同一 doc_id 清理旧块，再写入本轮分块。如果文件变短，旧尾块也会被清理。实验始终使用隔离目录，未在原库重建。')
paragraph(60, '模板长度与估算 token 数', 'Heading 3')
paragraph(60, '简明版两题约为 3,807 和 2,859 token，要点对照版约为 3,849 和 2,901 token。严格版在两题中都最长，比简明版多 142 字，主要用于明确资料边界与引用规则。')
before(67, 'ref_short', 14.2)
paragraph(69, '两题共摘取 8 句，都能在原文定位，但每句都附上所有入选句的来源并集。显存题的 KV Cache 句只在来源 1 出现，却也标了来源 2。逐句保留真实块号可消除这类多余引用。首题用时 22.02 秒，含模型首次加载，第二题为 0.03 秒。')
before(74, 'threshold', 15.5)
paragraph(82, 'K 从 3 增到 5，只有 q04 的覆盖率从 0.6667 升至 1。K 从 5 增到 10，只有 q01 由 0.6667 升至 1。候选增加改变了选句，未再多召回正确文档。多出的 85 块中有 75 块不属于标注来源，实际使用优先考虑 K=5。')
before(82, 'rewrite', 13.8)
paragraph(89, '反例与范围', 'Heading 2')
paragraph(89, '反转逐题明细的顺序后，按 ID 对齐的结果保持一致。删除同一题、复制题号、单侧改名次以及同步改两表的名次和命中字段，测试都能检出。最后一种错误由前三来源独立识别。反例只操作内存副本。')
paragraph(89, '测试验证已有产物之间的一致性，不能判断标注来源本身是否准确，也不能替代证据核对。连同独立切分、阈值与混合检索的边界测试，合计通过 24 项。')
paragraph(96, '含字母且无数字的 5 题 MRR 从 0.900 升至 1.000，纯中文组从 0.875 降至 0.800。整体 MRR 下降，保留默认向量模式。样本中缺少独立的错误码与产品型号组，不能外推这些场景。')
before(101, 'files', 15.6)

for row, data in enumerate([
    ['显存', '抽取到 KV Cache 随序列增长的说明。', '未测', '命中主因，混入训练显存，来源多标。'],
    ['向量库', '摘出 HNSW 标题和语义示例。', '未测', '命中术语，缺少加速原理，来源多标。']
], 1):
    for j, value in enumerate(data):
        cell(0, row, j, value)
cell(0, 0, 3, '离线质量观察')
add_pic(tables[1].cell(1,0).paragraphs[0], RUN / 'k5/output/steps/step8_evaluate/metrics.png', 7.1)
cell(1,1,1,'未测。无实测图表。')
for i, val in enumerate(['0.765','0.941','1.000','0.868','0.520','0.000','0.03'],1):
    cell(2,i,1,val)
    cell(2,i,2,'未测')
for i, row in enumerate([['0.941','0.853','0.500'], ['1.000','0.868','0.520'],
                         ['1.000','0.868','0.539']],1):
    for j, val in enumerate(row+['0.000','0.03'],1):
        cell(3,i,j,val)
for i, row in enumerate([['0.765','0.765','0.765'],['0.941','0.824','0.941'],
                         ['1.000','0.941','0.941'],['0.868','0.821','0.853']],1):
    for j, val in enumerate(row,1):
        cell(4,i,j,val)
for table in tables:
    for row in table.rows:
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))

def archive(dest):
    """Keep the template's untouched package parts intact, including header and footer."""
    editable = {'word/document.xml','word/_rels/document.xml.rels','[Content_Types].xml'}
    buf = BytesIO()
    doc.save(buf)
    with ZipFile(SOURCE) as original, ZipFile(buf) as filled, ZipFile(dest, 'x', ZIP_DEFLATED) as out:
        for name in original.namelist():
            raw = filled.read(name) if name in editable else original.read(name)
            if name == 'word/settings.xml':
                tree = etree.fromstring(raw)
                flag = tree.find(qn('w:updateFields'))
                if flag is None:
                    flag = etree.SubElement(tree, qn('w:updateFields'))
                flag.set(qn('w:val'), 'true')
                raw = etree.tostring(tree,encoding='UTF-8',xml_declaration=True,standalone=True)
            if name == 'docProps/core.xml':
                tree = etree.fromstring(raw)
                for tag in ('creator','lastModifiedBy'):
                    for part in tree.xpath(f"//*[local-name()='{tag}']"):
                        part.text = ''
                raw = etree.tostring(tree,encoding='UTF-8',xml_declaration=True,standalone=True)
            out.writestr(name,raw)
        for name in filled.namelist():
            if name.startswith('word/media/'):
                out.writestr(name,filled.read(name))


def main():
    mode = sys.argv[1]
    if mode == 'private':
        person = json.loads((BASE/'.coordination-local/identity.json').read_text(encoding='utf-8-sig'))
        sid, name, cl = (person[k] for k in ('student_id','name','class_name'))
        assert re.fullmatch('[0-9]{8}',sid) and all(s and not re.search(r'[<>:"/\\|?*\n]',s) for s in (name,cl))
        fill(p[1], f'学号　{sid}　　　姓名　{name}　　　班级　{cl}')
        dest = HW / 'private' / f'{sid}-{name}-{cl}-第6次作业.docx'
    else:
        assert mode == 'HW06' or re.fullmatch(r'draft[0-9]+',mode)
        dest = HW / 'report' / (mode + '.docx') if mode == 'HW06' else HW / 'private/qa' / (mode+'.docx')
    if dest.exists():
        raise RuntimeError('Destination already exists')
    archive(dest)
    result = Document(dest)
    assert len(result.inline_shapes) == 21
    assert len([r for r in result.paragraphs if r.style.name=='思考题作答']) == 23
    assert result.paragraphs[1].text == p[1].text
    print(mode, 'OK', len(result.inline_shapes), 'figures')


if __name__ == '__main__':
    main()
