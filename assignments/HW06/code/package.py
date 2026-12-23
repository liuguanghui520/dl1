"""Build an offline attachment set. Explicit allowlist, no identity or runtime files."""
import csv
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED

HW = Path(__file__).resolve().parents[1]
ROOT = HW.parents[1]
RAG = ROOT / 'RAG/RAG'
OUT = HW / 'results/R01'


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify():
    lines = (OUT / 'directory/console.txt').read_text(encoding='utf-8').splitlines()[3:-1]
    assert len(lines) == 34
    for row in lines:
        size, relative = row.split()
        assert (OUT / relative).stat().st_size == int(size)
    for k, coverage in [(3, .500), (5, .520), (10, .539)]:
        base = OUT / f'k{k}/output/steps/step8_evaluate'
        rows = csv_rows(base / 'eval_details.csv')
        assert len({row['id'] for row in rows}) == len(rows) == 17
        assert all(row['mode'] == 'offline' for row in rows)
        assert round(sum(float(row['coverage']) for row in rows)/17, 3) == coverage
        assert (base / 'metrics.png').read_bytes().startswith(b'\x89PNG')
    rows = csv_rows(OUT / 'threshold/output/steps/step7_my_threshold/decisions.csv')
    assert len(rows) == 69 and all(r['accept'] == r['reference'] for r in rows)
    rows = csv_rows(OUT / 'hybrid/output/steps/step5_hybrid/ranks.csv')
    assert len(rows) == 17
    for key, target in zip(('vector', 'bm25', 'rrf'), (.868, .821, .853)):
        ranks = [int(r[key]) for r in rows]
        assert round(sum(1 / n for n in ranks if n) / len(ranks), 3) == target
    print('Verified 34 files, three evaluation runs, thresholds and fusion.')


def files():
    yield HW / 'README.md'
    yield HW / 'evidence/env_report.md'
    yield ROOT / 'docs/coordination/p02/HW06.png'
    yield RAG / 'samples/qa.jsonl'
    yield RAG / 'samples/qa_out_of_scope.jsonl'
    for name in ('step2_my_split','step3_pairs','step4_update','step5_compare',
                 'step5_hybrid','step5_trace','step6_compare','step7_my_threshold'):
        yield RAG / 'steps' / (name + '.py')
    for name in ('hybrid', 'retriever'):
        yield RAG / 'ragcore' / (name+'.py')
    for name in ('run_local.py','inventory.py','charts.py','capture.cjs'):
        yield HW / 'code' / name
    for name in ('threshold', 'regression', 'hybrid', 'split'):
        yield ROOT / 'tests' / ('test_hw06_' + name + '.py')
    for folder in (HW/'evidence/R01', OUT):
        for file in sorted(folder.rglob('*')):
            if file.is_file() and file.suffix in {'.md','.csv','.txt','.json','.png'}:
                yield file


def main():
    verify()
    bundle = HW / 'private/HW06-attachments.zip'
    data = {}
    for file in files():
        path = file.resolve().relative_to(ROOT)
        assert not file.is_symlink() and 'private' not in path.parts and not file.name.startswith('.')
        payload = file.read_bytes()
        if file.suffix != '.png':
            text = payload.decode('utf-8-sig')
            assert not re.search(r'(?i)[a-z]:[\\/]users[\\/]|sk-[a-z0-9]{20,}', text)
            if file == HW / 'README.md':
                text = text.replace('[公开报告](report/HW06.docx)和[按任务编号归档的核验说明](tasks/)。',
                                    'Word 报告另附。无需重建知识库即可在本包根目录执行 24 项测试。')
                text = text.split('报告生成使用 M007')[0].rstrip() + '\n'
                payload = text.encode('utf-8')
            if file == HW / 'evidence/env_report.md':
                text = re.sub(r'\[([^\]]+)\]\((?!\.\./\.\./\.\./docs/coordination/p02/HW06.png)[^)]+\)',r'\1',text)
                text = text.replace('后续还需完成 Step 0 思考题、正式建库与检索评测，双模式证据尚未取得。',
                                    '后续离线结果见附件，双模式证据未测。')
                payload = text.encode('utf-8')
        data[path.as_posix()] = payload
    with ZipFile(bundle,'x',ZIP_DEFLATED) as z:
        for name, payload in data.items():
            z.writestr(name, payload)
    with ZipFile(bundle) as z:
        assert z.testzip() is None
        assert all(z.read(name)==payload for name,payload in data.items())
        dest = HW / 'private/qa/bundle_check'
        dest.mkdir(exist_ok=False)
        z.extractall(dest)
    print(len(data), 'files, archive verified')


if __name__ == '__main__':
    main()
