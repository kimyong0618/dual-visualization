import csv
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from eval_region_peak_debug import write_results_csv


class EvalRegionPeakOutputTests(unittest.TestCase):
    def test_write_results_csv_uses_combo_filename_and_drops_gep_train_net(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "region_peak.csv")
            rows = [{"net": "PANYU_SMALL", "rule": "ccrp", "gep_train_net": "unused", "completed": 7}]

            write_results_csv(rows, out_path, "PANYU_SMALL", "2peak")

            expected_path = os.path.join(tmpdir, "region_peak_PANYU_SMALL_2peak.csv")
            self.assertTrue(os.path.exists(expected_path))

            with open(expected_path, "r", newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                written_rows = list(reader)

            self.assertEqual(len(written_rows), 1)
            self.assertNotIn("gep_train_net", written_rows[0])
            self.assertEqual(written_rows[0]["net"], "PANYU_SMALL")


if __name__ == "__main__":
    unittest.main()
