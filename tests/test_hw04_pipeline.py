"""Regression coverage for grouped splits, clipped VOC boxes and the lab4 summary."""
import io
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from assignments.HW04.code.check_boxes import clip, encode
from assignments.HW04.code.group_split import regroup

ENGINE = Path(__file__).resolve().parents[1] / "YOLO训练平台" / "YOLO训练平台"
sys.path.insert(0, str(ENGINE))
from yolo_platform.core import evaluator


class DataTests(unittest.TestCase):
    def test_clip_keeps_visible_pixels_and_rejects_empty_boxes(self):
        self.assertEqual(clip((985, 882, 1033, 916), 1044, 915), (985, 882, 1033, 915))
        self.assertEqual(encode(clip((-5, 2, 10, 30), 20, 10), 20, 10), (.25, .6, .5, .8))
        with self.assertRaises(ValueError):
            clip((-2, 0, -1, 3), 6, 8)

    def test_equal_hashes_share_one_split_without_changing_sizes(self):
        rows = [dict(image=f"aircraft_{i}.jpg", sha256=key, split=part, objects=count)
                for i, (key, part, count) in enumerate([
                    ("A", "train", 5), ("B", "train", 8), ("C", "train", 6),
                    ("A", "val", 5), ("D", "test", 2)])]
        assignment, moves = regroup(rows)
        self.assertEqual(assignment["aircraft_0.jpg"], assignment["aircraft_3.jpg"])
        self.assertEqual(assignment["aircraft_2.jpg"], "val")
        self.assertEqual(len(moves), 1)
        self.assertEqual(regroup(list(reversed(rows))), (assignment, moves))


class EvalTests(unittest.TestCase):
    def test_class_map_label_matches_ultralytics_multi_iou_maps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry = SimpleNamespace(
                WEIGHTS_BEST=root, DATA_YAML=root, paths=SimpleNamespace(
                    resolve_input=Path, resolve_data_yaml=Path),
                make_parser=lambda desc: __import__("argparse").ArgumentParser(description=desc),
                die_if_missing=lambda *_: None, log=print,
                print_kv=lambda label, values: print(label, values),
            )
            result = SimpleNamespace(
                success=True, save_dir=root, metrics={"class_map": {"aircraft": 0.42}})
            output = io.StringIO()
            with patch.dict(sys.modules, {"_common": entry}), \
                    patch.object(sys, "argv", ["lab4_eval.py"]), \
                    patch.object(evaluator, "evaluate_model", return_value=result), \
                    redirect_stdout(output), self.assertRaises(SystemExit) as exit_status:
                runpy.run_path(str(ENGINE / "labs/lab4_eval.py"), run_name="__main__")
            self.assertEqual(exit_status.exception.code, 0)
            self.assertIn("分类别 AP50-95", output.getvalue())


if __name__ == "__main__":
    unittest.main()
