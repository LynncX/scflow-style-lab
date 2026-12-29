"""Compare the budget CLI against exhaustive shuffles of tiny synthetic batches."""
import csv
import itertools
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tempfile
import unittest


class BudgetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.csv = self.folder / "analysis.csv"
        self.rows = []
        for p, s, split, chosen, scores in [
                ("01", "Art_Nouveau", "holdout", 1, (.9, .2, .3, .4)),
                ("01", "Cubism", "holdout", 1, (.6, .3, .9, .1)),
                ("03", "Cubism", "holdout", 3, (.3, .4, .9, .1)),
                ("26", "Art_Nouveau", "calibration", 4, (.2, .5, .2, .2))]:
            for arm, k in [("joint", chosen), ("fixed1", 1), ("fixed2", 2), ("fixed3", 3), ("fixed4", 4)]:
                x = scores[k - 1]
                self.rows.append(dict(arm=arm, photo=p, style=s, split=split, steps=k,
                                      sha256=f"{p}-{s}-{k}", f1=x, ssim=x / 2, dino=x - .2,
                                      lpips=1 - x, hit8=int(x > .5), target_cos=x + .05))
        for arm in ("plain", "old_adaptive"):
            self.rows.append(dict(self.rows[0], arm=arm, f1=0))

    def invoke(self, ok=True, use_file=False):
        with self.csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.rows[0].keys())
            writer.writeheader()
            writer.writerows(reversed(self.rows))
        cmd = [sys.executable, "-B", "-X", "utf8", str(Path(__file__).with_name("budget.py")),
               str(self.csv if use_file else self.folder)]
        result = subprocess.run(cmd, capture_output=True, encoding="utf-8", timeout=10)
        if not ok:
            self.assertNotEqual(result.returncode, 0)
            return result.stderr
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads((self.folder / "budget.json").read_text(encoding="utf-8"))["splits"]

    def test_exact_means_match_every_permutation_for_all_six_metrics(self):
        splits = self.invoke()
        self.assertEqual(splits["holdout"]["step_counts"], {"1": 2, "2": 0, "3": 1, "4": 0})
        self.assertEqual(splits["holdout"]["photos"], 2)
        self.assertEqual(splits["holdout"]["total_steps"], 5)
        self.assertEqual(splits["all"]["total_steps"], 9)
        self.assertEqual(splits["all"]["steps"], 2.25)
        self.assertEqual(splits["all"]["n"], 4)
        self.assertGreater((self.folder / "budget.md").stat().st_size, 100)
        for split, choices in (("all", (1, 1, 3, 4)), ("holdout", (1, 1, 3))):
            for key in ("f1", "ssim", "dino", "lpips", "hit8", "target_cos"):
                scores = splits[split]["metrics"][key]
                fixed = [[r[key] for r in self.rows if r["arm"] == f"fixed{k}"][:len(choices)]
                         for k in range(1, 5)]
                for k in range(1, 5):
                    self.assertAlmostEqual(scores[f"fixed{k}"], mean(fixed[k - 1]))
                def assignment(steps):
                    return mean(fixed[k - 1][i] for i, k in enumerate(steps))
                expected = mean(assignment(seq) for seq in itertools.permutations(choices))
                self.assertAlmostEqual(scores["random"], expected)
                self.assertAlmostEqual(scores["joint"], assignment(choices))
                self.assertAlmostEqual(scores["delta"], assignment(choices) - expected)

    def test_partial_metrics_do_not_change_budget_or_impute_zeros(self):
        self.rows[1]["dino"] = ""
        self.rows[2]["lpips"] = ""  # No pair uses step 2 in this batch.
        self.rows[0]["target_cos"] = ""
        scores = self.invoke(use_file=True)["holdout"]["metrics"]
        self.assertIsNone(scores["dino"]["fixed1"])
        self.assertIsNone(scores["dino"]["random"])
        self.assertIsNone(scores["dino"]["delta"])
        self.assertAlmostEqual(scores["dino"]["joint"], .6)
        self.assertIsNone(scores["lpips"]["fixed2"])
        self.assertAlmostEqual(scores["lpips"]["random"], 1 - 1.9 / 3)
        self.assertIsNone(scores["target_cos"]["joint"])
        self.assertIsNone(scores["target_cos"]["delta"])

    def test_rejects_missing_pair_in_one_fixed_arm(self):
        del self.rows[3]
        self.assertIn("fixed3", self.invoke(ok=False))

    def test_rejects_duplicate_pair_in_joint(self):
        self.rows.append(self.rows[0])
        self.assertIn("重复", self.invoke(ok=False))

    def test_rejects_fixed_step_in_wrong_arm(self):
        self.rows[1]["steps"] = 2
        self.assertIn("fixed1", self.invoke(ok=False))

    def test_rejects_split_leakage_between_styles_of_same_photo(self):
        for row in self.rows:
            if row["photo"] == "01" and row["style"] == "Cubism":
                row["split"] = "calibration"
        self.assertIn("01", self.invoke(ok=False))

    def test_rejects_stale_selected_fixed_output(self):
        self.rows[1]["sha256"] = "stale"
        self.assertIn("SHA", self.invoke(ok=False))

    def test_rejects_nonfinite_value(self):
        self.rows[0]["ssim"] = "NaN"
        self.assertIn("ssim", self.invoke(ok=False))


if __name__ == "__main__":
    unittest.main()
