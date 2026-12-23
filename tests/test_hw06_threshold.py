import unittest
import importlib.util
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "RAG/RAG/steps/step7_my_threshold.py"
spec = importlib.util.spec_from_file_location("threshold", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class ThresholdTests(unittest.TestCase):
    def test_empty_hits_refused_even_at_zero(self):
        self.assertFalse(mod.accepts([], 0))

    def test_exact_match_accepted(self):
        self.assertTrue(mod.accepts([0.42], 0.42))

    def test_unsorted_candidates(self):
        self.assertTrue(mod.accepts([0.2, 0.60, 0.3], 0.42))

    def test_below_rejected_before_rounding(self):
        self.assertFalse(mod.accepts([0.4199, 0.3], 0.42))
