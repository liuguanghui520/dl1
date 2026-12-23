"""Capture a live directory listing and verify each retained offline result."""
import sys
from pathlib import Path

hw = Path(__file__).resolve().parents[1]
root = hw / "results" / sys.argv[1]
targets = {
    "load": "load_report.csv preview.txt", "split": "split_stats.csv chunk_examples.txt",
    "my_split": "split_compare.csv", "embed": "embed_report.md", "pairs": "pairs.csv",
    "build1": "index_report.md", "build2": "index_report.md", "update": "reinsert.json",
    "search": "search_report.md search_results.csv", "rewrite": "paraphrases.csv candidates.csv",
    "prompt": "prompt_samples.txt", "cost": "contexts.txt costs.csv", "answer": "answers.md",
    "threshold": "decisions.csv citations.csv",
    **{k:"eval_report.md eval_details.csv metrics.png" for k in ("k3", "k5", "k10")},
    "regression": "console.txt", "hybrid": "search_report.md ranks.csv comparison.png",
    "trace": "trace.csv",
}
dest = root / "directory"
lines = [f"$ .venv/Scripts/python -B -X utf8 assignments/HW06/code/inventory.py {root.name}",
         "实际目录  " + root.relative_to(hw.parents[1]).as_posix() + "/", "字节      相对路径"]
for tag, names in targets.items():
    assert (root / tag / "exit-0.txt").is_file()
    for name in names.split():
        file, = (root / tag).rglob(name)
        assert file.stat().st_size
        lines.append(f"{file.stat().st_size:>8}  {file.relative_to(root).as_posix()}")
lines.append(f"FILES_OK  共 {len(lines)-3} 份关键产物")
dest.mkdir(exist_ok=False)
(dest / "console.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(lines[-1])
