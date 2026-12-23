"""Validate the TextLab CLI without modifying any checkpoint."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


HW = Path(__file__).resolve().parents[1] / "assignments" / "HW05"
CODE = HW / "code"
MODELS = HW / "results" / "outputs" / "models"
SAMPLES = (CODE / "samples.txt").read_text(encoding="utf-8").splitlines()


class TextLabCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.dict(os.environ))
        cls.enterClassContext(patch.object(sys, "path", [str(CODE), *sys.path]))
        previous = sys.modules.pop("lab", None)
        if previous is not None:
            cls.addClassCleanup(sys.modules.__setitem__, "lab", previous)
        else:
            cls.addClassCleanup(sys.modules.pop, "lab", None)
        spec = importlib.util.spec_from_file_location("hw05_cli", CODE / "cli.py")
        cls.cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.cli)

    def invoke(self, *args, stdin=""):
        out, err = io.StringIO(), io.StringIO()
        with patch.object(sys, "stdin", io.StringIO(stdin)), \
                redirect_stdout(out), redirect_stderr(err):
            try:
                code = self.cli.main(args)
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def test_help_includes_both_examples(self):
        code, out, err = self.invoke("--help")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("--text", out)
        self.assertIn("samples.txt", out)

    def test_empty_input_fails_before_loading_model(self):
        for args, data, reason in [
            ((), "", "标准输入为空"),
            ((), " \t\n", "第 1 行文本为空"),
            (("--text", ""), "不能读取这一行", "第 1 行文本为空"),
        ]:
            with self.subTest(args=args, data=data):
                code, out, err = self.invoke(*args, stdin=data)
                self.assertEqual((code, out), (2, ""))
                self.assertIn(reason, err)

    def test_missing_model_reports_path(self):
        missing = MODELS / "missing_hw05.pkl"
        with patch.object(self.cli.paths, "model_path", return_value=missing):
            code, out, err = self.invoke("--model", "svm", "--text", SAMPLES[0])
        self.assertEqual((code, out), (1, ""))
        self.assertIn("模型不存在", err)
        self.assertIn(missing.name, err)

    @unittest.skipUnless((MODELS / "nb.pkl").is_file(), "需先训练 NB")
    def test_blank_line_stops_after_valid_prefix(self):
        code, out, err = self.invoke(stdin=SAMPLES[0] + "\n\n" + SAMPLES[1])
        self.assertEqual(code, 2)
        self.assertIn("第 2 行文本为空", err)
        self.assertEqual(json.loads(out)["text"], SAMPLES[0])

    @unittest.skipUnless(all((MODELS / f).is_file() for f in ("nb.pkl", "svm.pkl", "cnn.pt")),
                         "需先完成实验 5 的三次训练")
    def test_batch_keeps_order_and_matches_each_single_and_core_prediction(self):
        self.cli.setup()
        from textlab.core.analyze import analyze_text
        from textlab.core.trainer import load_model

        self.assertEqual(len(SAMPLES), 4)
        for name in ("nb", "svm", "cnn"):
            with self.subTest(model=name):
                code, out, err = self.invoke("--model", name, stdin="\n".join(SAMPLES))
                self.assertEqual(code, 0, err)
                items = [json.loads(line) for line in out.splitlines()]
                self.assertEqual([row["text"] for row in items], SAMPLES)
                model = load_model(self.cli.paths.model_path(name))
                for text, row in zip(SAMPLES, items):
                    code, single, err = self.invoke("--model", name, "--text", text)
                    self.assertEqual(code, 0, err)
                    self.assertEqual(json.loads(single), row)
                    expected = asdict(analyze_text(text, model))
                    self.assertEqual(row, {"model": name, **json.loads(json.dumps(expected))})
                    self.assertEqual(len(row["top3"]), 3)
                    self.assertEqual(row["top3"][0], [row["label"], row["confidence"]])


if __name__ == "__main__":
    unittest.main()
