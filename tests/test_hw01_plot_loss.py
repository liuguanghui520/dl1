from io import StringIO
import unittest

from assignments.HW01.code.plot_loss import first_hit, read_losses


class PlotLossTests(unittest.TestCase):
    def test_first_hit_counts_from_one_and_ignores_later_crossings(self):
        self.assertEqual(first_hit([0.29, 0.19, 0.23, 0.11]), 2)

    def test_exact_threshold_counts_without_rounding_previous_value(self):
        self.assertEqual(first_hit([0.200000001, 0.20]), 2)
        self.assertEqual(first_hit([0.20]), 1)

    def test_unreached_threshold_has_no_epoch(self):
        self.assertIsNone(first_hit([0.32, 0.21]))

    def test_reads_both_series_in_original_order(self):
        rows = [f'{i},0.24,0.18\n' for i in range(1, 13)]
        data = StringIO('epoch,sigmoid,relu\n' + ''.join(rows))
        self.assertEqual(read_losses(data), ([0.24] * 12, [0.18] * 12))

    def test_rejects_incomplete_duplicate_or_invalid_rows(self):
        rows = ''.join(f'{i},0.5,0.4\n' for i in range(1, 12))
        for last in ('', '11,0.4,0.3', '12,nan,0.3', '12,0.4,-0.1'):
            with self.subTest(last=last), self.assertRaises(ValueError):
                read_losses(StringIO('epoch,sigmoid,relu\n' + rows + last))


if __name__ == '__main__':
    unittest.main()
