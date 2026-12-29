"""Synthetic campus batches for the offline evaluation CLI."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw


class AnalyzeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.workspace = Path(temp.name)
        self.batch = self.workspace / "模拟实验"
        (self.batch / "images").mkdir(parents=True)
        self.campus = self.workspace / "SCFlow-结题-校园实验" / "generation"
        (self.campus / "inputs").mkdir(parents=True)
        self.history = self.workspace / "SCFlow-自适应验证-20261215"
        for photo in ("01", "26"):
            self.picture().save(self.campus / "inputs" / f"campus_{photo}.jpg")

    @staticmethod
    def picture(value=80):
        return Image.new("RGB", (512, 512), (value,) * 3)

    def record(self, photo="26", arm="joint", steps=2, value=80, shard=0, style="Art_Nouveau", **extra):
        sid = f"{photo}_{style}_{arm}"
        path = self.batch / "images" / f"{sid}.png"
        im = self.picture(value)
        if arm == "plain":
            ImageDraw.Draw(im).rectangle((50, 50, 400, 400), fill="white")
        im.save(path)
        row = dict(sid=sid, photo=photo, style=style, arm=arm, steps=steps,
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **extra)
        with (self.batch / f"rows{shard}.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(row), file=f)
        return sid

    def old(self):
        table = self.history / "结果表" / "校园逐对.csv"
        table.parent.mkdir(parents=True)
        table.write_text(
            "photo,style,selected,dinov2_vits14_cosine_shared,lpips_alex_shared,style_top1_correct_shared\n"
            "campus_01,Art_Nouveau,1,0.5,0.4,0\ncampus_26,Art_Nouveau,4,0.2,0.7,1\n",
            encoding="utf-8-sig")
        for folder, photo in ((self.history / "GPU" / "fixed1", "01"), (self.campus / "scflow", "26")):
            d = folder / "images" / "Art_Nouveau"
            d.mkdir(parents=True)
            self.picture(131).save(d / f"campus_{photo}.png")

    def analyze(self, *args, status=0):
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(Path(__file__).with_name("analyze.py")),
             str(self.batch), "--workspace", str(self.workspace), *args],
            capture_output=True, encoding="utf-8", timeout=40)
        self.assertEqual(result.returncode, status, result.stderr)
        if status:
            return result.stderr
        return json.loads((self.batch / "summary.json").read_text(encoding="utf-8"))

    def test_splits_and_historical_selection_preserve_photo_pairing(self):
        self.old()
        self.record()
        self.record(arm="plain")
        self.record(photo="01", steps=3, value=182, shard=1)
        for k in range(1, 5):
            self.record(arm=f"fixed{k}", steps=k)
        self.record(style="Cubism", steps=4)
        result = self.analyze()
        self.assertFalse(result["complete"])
        split = result["splits"]
        self.assertEqual(split["all"]["arms"]["old_adaptive"]["step_counts"],
                         {"1": 1, "2": 0, "3": 0, "4": 1})
        self.assertAlmostEqual(split["holdout"]["arms"]["joint"]["rgb_mae"], 0.4)
        self.assertEqual(split["calibration"]["arms"]["joint"]["copies"], 2)
        self.assertAlmostEqual(split["all"]["arms"]["old_adaptive"]["dino"], 0.35)
        self.assertEqual(split["all"]["paired"]["old_adaptive"]["n"], 2)
        self.assertEqual(split["all"]["paired"]["plain"]["f1"]["delta"], 1)
        self.assertEqual(split["all"]["paired"]["plain"]["f1"]["wins"], 1)
        self.assertEqual(split["all"]["paired"]["fixed2"]["ssim"]["delta"], 0)
        self.assertIsNone(split["all"]["paired"]["plain"]["ssim"]["ci95"])
        self.assertIsNone(split["holdout"]["arms"]["plain"]["f1"])
        self.assertGreater((self.batch / "report.md").stat().st_size, 100)
        with (self.batch / "analysis.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 10)
        joint = next(r for r in rows if r["sid"] == "26_Art_Nouveau_joint")
        self.assertAlmostEqual(float(joint["ssim"]), 1)
        self.assertEqual(joint["dino"], "")
        self.assertEqual(joint["split"], "calibration")

    def test_optional_metrics_use_available_pairs_and_never_impute_zeros(self):
        self.old()
        first = self.record()
        self.record(photo="01")
        (self.batch / "metrics.csv").write_text(
            f"sid,dino,lpips,hit8,target_cos\n{first},0.3,,0,0.9\n", encoding="utf-8")
        split = self.analyze()["splits"]["all"]
        self.assertEqual(split["arms"]["joint"]["dino"], 0.3)
        self.assertIsNone(split["arms"]["joint"]["lpips"])
        self.assertEqual(split["arms"]["joint"]["hit8"], 0)
        self.assertEqual(split["arms"]["joint"]["target_cos"], 0.9)
        comparison = split["paired"]["old_adaptive"]
        self.assertEqual(comparison["dino"]["n"], 1)
        self.assertAlmostEqual(comparison["dino"]["delta"], 0.1)
        self.assertIsNone(comparison["target_cos"]["delta"])
        self.assertEqual(comparison["steps"]["ci95"], [-2, 1])

    def test_empty_batch_marked_incomplete_in_strict_mode(self):
        self.assertIn("72", self.analyze("--strict", status=2))
        report = json.loads((self.batch / "summary.json").read_text(encoding="utf-8"))
        self.assertFalse(report["complete"])
        self.assertIsNone(report["splits"]["all"]["arms"]["joint"]["steps"])

    def test_rejects_duplicate_across_shards(self):
        self.record()
        self.record(shard=1)
        self.assertIn("重复", self.analyze(status=2))

    def test_rejects_wrong_hash(self):
        sid = self.record()
        self.picture(0).save(self.batch / "images" / f"{sid}.png")
        self.assertIn("SHA", self.analyze(status=2))

    def test_rejects_fixed_step_mismatch(self):
        self.record(arm="fixed4", steps=1)
        self.assertIn("fixed4", self.analyze(status=2))

    def test_rejects_unpaired_ablation_step(self):
        self.record(steps=3)
        self.record(arm="plain", steps=1)
        self.assertIn("plain", self.analyze(status=2))

    def test_rejects_non_finite_metric(self):
        sid = self.record()
        (self.batch / "metrics.csv").write_text(f"sid,dino\n{sid},nan\n", encoding="utf-8")
        self.assertIn("dino", self.analyze(status=2))

    def test_rejects_shards_from_different_runs(self):
        self.record(run_signature="same-settings")
        self.record(photo="01", run_signature="other-code", shard=1)
        self.assertIn("run_signature", self.analyze(status=2))

    def test_rejects_inconsistent_reused_decodes(self):
        self.record()
        self.record(arm="fixed2", value=81, decode_reused=True)
        self.assertIn("decode_reused", self.analyze(status=2))

    def test_rejects_wrong_nfe(self):
        self.record(steps=3, nfe=4)
        self.assertIn("nfe", self.analyze(status=2))

    def test_rejects_different_chosen_steps_for_one_pair(self):
        self.record(steps=3, chosen=3)
        self.record(arm="fixed1", steps=1, chosen=2)
        self.assertIn("chosen", self.analyze(status=2))


if __name__ == "__main__":
    unittest.main()
