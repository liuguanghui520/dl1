"""非 Qt 检查的数值和退出码约定，不需下载模型或数据。"""

import io
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, patch

import numpy as np

from tools import check_p02 as check


class CheckTests(unittest.TestCase):
    def test_accepts_only_finite_unit_bge_vector(self):
        vector = np.eye(1, 512)
        check.check_embedding(vector)
        for bad in (vector.T, vector[:, :-1], vector * 0.5,
                    np.full_like(vector, np.nan), np.full_like(vector, np.inf)):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                check.check_embedding(bad)

    def test_rejects_partial_course_rsod_archive(self):
        partial = {"images": 935, "xml": 935, "matched": 935, "unlabeled": 0}
        with (patch.object(check.inputs, "check_rsod", return_value=partial),
              patch.object(check.inputs, "check_yolo_assets",
                           return_value={"yolo11n": True, "rsod_best": True}),
              patch.object(check, "show"), patch.dict(sys.modules, {"yolo_platform.core": MagicMock()}),
              self.assertRaisesRegex(ValueError, "936")):
            check.hw04()

    def run_hw02(self, *, dependency_failure=False, qt_loaded=False):
        output = io.StringIO()
        with (patch.object(sys, "argv", ["check_p02", "--hw", "HW02", "--require-cuda"]),
              patch.object(sys, "version_info", (3, 11, 0)),
              patch.object(check, "configure"),
              patch.object(check, "device_check") as device,
              patch.object(check, "dependencies") as dependencies,
              patch.dict(sys.modules, {"PySide6": None} if qt_loaded else {}),
              redirect_stdout(output)):
            if dependency_failure:
                dependencies.side_effect = ImportError("missing dependency")
            code = check.main()
            device.assert_called_once_with(True)
            dependencies.assert_called_once_with("HW02")
        return code, output.getvalue()

    def test_selected_job_passes_without_original_env_marker(self):
        code, log = self.run_hw02()
        self.assertEqual(code, 0)
        self.assertIn("PASS HW02", log)
        self.assertIn("P02_PASS (non-Qt)", log)
        self.assertNotIn("ENV_OK", log)

    def test_import_failure_returns_nonzero_and_does_not_claim_success(self):
        code, log = self.run_hw02(dependency_failure=True)
        self.assertEqual(code, 1)
        self.assertIn("FAIL HW02", log)
        self.assertNotIn("P02_PASS", log)

    def test_rejects_loaded_qt_bindings(self):
        code, log = self.run_hw02(qt_loaded=True)
        self.assertEqual(code, 1)
        self.assertIn("P02_FAIL Qt", log)
