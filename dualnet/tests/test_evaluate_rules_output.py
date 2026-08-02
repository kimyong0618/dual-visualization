import csv
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from evaluate_rules import CSV_FIELDS, write_results_csv


class EvaluateRulesOutputTests(unittest.TestCase):
    def test_write_results_csv_uses_run_specific_filename_and_drops_gep_train_net(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "results.csv")
            rows = [{"net": "PANYU_SMALL", "rule": "ccrp", "gep_train_net": "unused", "completed": 10}]

            write_results_csv(rows, out_path, "PANYU_SMALL", "2peak")

            expected_path = os.path.join(tmpdir, "results_PANYU_SMALL_2peak.csv")
            self.assertTrue(os.path.exists(expected_path))

            with open(expected_path, "r", newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                written_rows = list(reader)

            self.assertEqual(len(written_rows), 1)
            self.assertNotIn("gep_train_net", written_rows[0])
            self.assertEqual(written_rows[0]["net"], "PANYU_SMALL")
            self.assertIn("completed", written_rows[0])
            self.assertIn("completed", CSV_FIELDS)


if __name__ == "__main__":
    unittest.main()
