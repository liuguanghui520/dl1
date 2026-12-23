"""Analyze one headline or stream UTF-8 headlines as JSON Lines."""
import argparse
from dataclasses import asdict
import json
import sys

from lab import paths, setup


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="单句或批量中文文本分析，每条结果占一行 JSON。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=r"""从仓库根目录运行（PowerShell 7）
  .\.venv\Scripts\python.exe -B -X utf8 assignments/HW05/code/cli.py --model cnn --text "国产芯片实现突破"
  Get-Content -Encoding utf8 assignments/HW05/code/samples.txt | .\.venv\Scripts\python.exe -B -X utf8 assignments/HW05/code/cli.py --model nb

空输入或空行返回 2，缺失模型返回 1。遇错即停，已输出的行仍然有效。""",
    )
    parser.add_argument("--model", choices=paths.MODEL_NAMES, default="nb",
                        help="实验 5 保存的模型，默认 nb")
    parser.add_argument("--text", help="单条文本，省略时从标准输入逐行读取")
    args = parser.parse_args(argv)
    lines = [args.text] if args.text is not None else sys.stdin
    model = None
    for i, line in enumerate(lines, 1):
        text = line.rstrip("\r\n")
        if not text.strip():
            parser.error(f"第 {i} 行文本为空")
        if model is None:
            setup()
            path = paths.model_path(args.model)
            if not path.is_file():
                print(f"模型不存在：{path}，请先完成实验 5。", file=sys.stderr)
                return 1
            from textlab.core.analyze import analyze_text
            from textlab.core.trainer import load_model

            model = load_model(path)
        result = asdict(analyze_text(text, model))
        print(json.dumps({"model": args.model, **result}, ensure_ascii=False,
                         separators=(",", ":")), flush=True)
    if model is None:
        parser.error("标准输入为空，请提供 --text 或每行一条的文本")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
