"""用临时小数据集测试校验，推理用替身替代模型，不访问设备和网络。"""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image

from assignments.HW04.code import hw04_cli as cli


class CliTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.yaml = self.root / "data.yaml"
        self.yaml.write_text("names: [aircraft]\n", encoding="utf-8")
        for split in ("train", "val", "test"):
            image = self.root / "images" / split / f"{split}.jpg"
            label = self.root / "labels" / split / f"{split}.txt"
            image.parent.mkdir(parents=True)
            label.parent.mkdir(parents=True)
            Image.new("RGB", (16, 16)).save(image)
            label.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
        self.weights = self.root / "sample.pt"
        self.weights.touch()
        self.source = self.root / "images" / "test"
        self.infer_args = ["infer", "--weights", str(self.weights), "--source", str(self.source)]

    def execute(self, *args):
        run = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", cli.__file__, *args],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8",
            cwd=self.root, timeout=15, check=False,
        )
        return run.returncode, json.loads(run.stdout)

    def test_script_reports_actual_splits_and_issue_details(self):
        code, report = self.execute("validate", "--yaml", self.yaml)
        self.assertEqual(code, 0)
        self.assertTrue(report["ok"])
        self.assertEqual(report["split_counts"], {"train": 1, "val": 1, "test": 1})
        self.assertEqual(report["class_counts"], {"aircraft": 3})

        label = self.root / "labels" / "test" / "test.txt"
        label.write_text("5 0.5 0.5 0.5 0.5\n", encoding="utf-8")
        code, report = self.execute("validate", "--yaml", self.yaml)
        self.assertEqual(code, 1)
        self.assertFalse(report["ok"])
        self.assertEqual(report["level_counts"]["ERROR"], 1)
        self.assertEqual(report["issues"][0]["check"], "unknown_class")

    def test_script_reports_nonzero_status_and_json_for_invalid_paths(self):
        for command in (["validate", "--yaml", "missing.yaml"],
                        ["infer", "--weights", "missing.pt", "--source", self.source],
                        ["infer", "--weights", self.weights, "--source", "absent.jpg"]):
            with self.subTest(command=command):
                code, result = self.execute(*command)
                self.assertEqual(code, 2)
                self.assertFalse(result["ok"])
                self.assertIn("error", result)

    def test_invalid_inputs_fail_before_model_initialization(self):
        for flag, value in [("--source", "0"), ("--source", "https://invalid.test/"),
                            ("--source", str(self.yaml)), ("--imgsz", "0"),
                            ("--conf", "nan"), ("--iou", "1.1"),
                            ("--output-dir", "../../data/raw/rsod")]:
            with self.subTest(flag=flag, value=value), patch.object(cli, "run_inference") as run:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    status = cli.main([*self.infer_args, flag, value])
                self.assertEqual(status, 2)
                self.assertFalse(json.loads(buf.getvalue())["ok"])
                run.assert_not_called()

    def test_existing_output_is_protected_and_no_save_reports_no_path(self):
        reserved = self.root / "runs" / "infer" / "hw04_cli"
        reserved.mkdir(parents=True)
        with patch.object(cli, "PROJECT", self.root), patch.object(cli, "run_inference") as run, \
                patch.dict(os.environ):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(self.infer_args), 2)
            run.assert_not_called()
            run.return_value = SimpleNamespace(
                success=False, message="推理异常", stats={"frames": 0}, output_dir=reserved
            )
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli.main([*self.infer_args, "--no-save"]), 1)
            self.assertFalse(run.call_args.args[0].save)
            self.assertIsNone(json.loads(out.getvalue())["output_dir"])

    def test_model_stream_uses_options_and_stdout_only_contains_json(self):
        model = MagicMock()
        model.names = {0: "aircraft"}
        model.predictor = None
        boxes = MagicMock()
        boxes.__len__.return_value = 2
        boxes.cls.int.return_value.cpu.return_value.tolist.return_value = [0, 0]

        def predict(source, **options):
            print("model log")
            return iter([SimpleNamespace(boxes=boxes, plot=lambda: None)])

        model.side_effect = predict
        fake = SimpleNamespace(YOLO=MagicMock(return_value=model))
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(sys.modules, ultralytics=fake), patch.dict(os.environ), \
                patch.object(cli, "PROJECT", self.root), redirect_stdout(out), redirect_stderr(err):
            status = cli.main([*self.infer_args, "--output-dir", "attempt1", "--conf", "0.5",
                               "--iou", "0.65", "--imgsz", "416", "--device", "cpu"])
        self.assertEqual(status, 0)
        self.assertIn("model log", err.getvalue())
        report = json.loads(out.getvalue())
        self.assertEqual(report["output_dir"], "runs/infer/attempt1")
        self.assertEqual(report["stats"]["frames"], 1)
        self.assertEqual(report["stats"]["detections"], 2)
        self.assertEqual(report["stats"]["per_class"], {"aircraft": 2})
        fake.YOLO.assert_called_once_with(str(self.weights))
        self.assertEqual(model.call_args.args, (str(self.source),))
        for key, value in dict(conf=0.5, iou=0.65, imgsz=416, device="cpu", save=True,
                               stream=True, name="attempt1", exist_ok=False).items():
            self.assertIn(key, model.call_args.kwargs)
            self.assertEqual(model.call_args.kwargs[key], value)


if __name__ == "__main__":
    unittest.main()
