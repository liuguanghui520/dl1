"""HW04 COCO 导出和指标衔接的离线测试，不依赖模型或视频设备。"""
from types import SimpleNamespace
import unittest

import numpy as np

from assignments.HW04.code import evaluate_export as export


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.image = dict(id=42, file_name="aircraft_1.jpg", width=800, height=500)
        self.index = dict(images=[self.image], categories=[dict(id=1, name="aircraft")])
        self.row = export.coco_row(self.image, 0, [10, 20, 200, 50], 0.25)

    def test_converts_corners_to_absolute_coco_width_height_and_one_based_ids(self):
        self.assertEqual(self.row, dict(image_id=42, category_id=1, bbox=[10, 20, 190, 30], score=0.25))
        export.audit([self.row], self.index, 1, 0.25)

    def test_omits_empty_padding_boxes(self):
        self.assertIsNone(export.coco_row(self.image, 0, [12, 0, 42, 0], 0.4))
        export.audit([], self.index, 0, 0.1)

    def test_rejects_bad_ids_scores_boxes_and_counts(self):
        for changes in (dict(image_id=0), dict(category_id=0), dict(score=float("nan")),
                        dict(score=0.1), dict(score=1.1), dict(bbox=[0, 1, 800, 500]),
                        dict(bbox=[-1, 3, 10, 10]), dict(bbox=[10, 20, 0, 50])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                export.audit([self.row | changes], self.index, 1, 0.25)
        with self.assertRaises(ValueError):
            export.audit([self.row], self.index, 2, 0.25)

    def test_metrics_keep_iou_ranges_distinct_and_do_not_fill_missing_classes(self):
        box = SimpleNamespace(ap_class_index=[2], px=[0.0, 1.0],
                              p_curve=np.array([[0.2, 1.0]]), r_curve=np.array([[1.0, 0.0]]),
                              class_result=lambda i: (0.8, 0.6, 0.72, 0.4),
                              mean_results=lambda: (0.8, 0.6, 0.72, 0.4))
        metrics = SimpleNamespace(box=box, names={0: "aircraft", 2: "overpass"}, nt_per_class=[0, 0, 30])
        summary = export.summarize(metrics, 0.25)
        self.assertEqual(summary["overall"]["mAP50"], 0.72)
        self.assertEqual(summary["per_class"], {"overpass": {
            "P": 0.8, "R": 0.6, "AP50": 0.72, "AP50-95": 0.4, "instances": 30}})
        point = summary["interpolated_macro_pr50"][0]
        self.assertEqual(point["conf"], 0.25)
        self.assertAlmostEqual(point["P"], 0.4)
        self.assertAlmostEqual(point["R"], 0.75)

    def test_rejects_output_redirection(self):
        for name in ("..", "../other", "x/y", "x:y", "", "x.txt", "C:\\runs", "CON"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                export.output_dir(name)


if __name__ == "__main__":
    unittest.main()
