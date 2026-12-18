"""Check the recorded 107 experiment offline with Python 3.10+ and the historical D/E archive."""
import csv
import hashlib
import io
import json
import math
import statistics
import zipfile
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
COMMIT = "8fd7494ab7147a24a3abbbf8fa36d8a8109c1c29"
CAMPUS = "csu30_x_8styles_ours"
EXAMPLES = {
    "main_A5_full_ours": "A5",
    "ablation_A2_sdedit_debias": "A2",
    "ablation_A3_ddim_inv": "A3",
    "ablation_A4_plus_ortho": "A4",
    "ablation_LOO_no_ortho": "LOO",
}
QUALITY = ("artfid", "style_fid", "lpips_alex", "dinov2_vits14_cosine", "style_top1_accuracy")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def close(x, y):
    assert math.isclose(float(x), float(y), rel_tol=1e-6, abs_tol=1e-7), (x, y)


def check_group(name, line, samples, summary, run, manifest, predictions):
    n = 240 if name == CAMPUS else 800
    assert len(samples) == len(run["samples"]) == len(manifest) == n == int(line["count"])
    assert run["commit"] == summary["commit"] == COMMIT
    assert not summary["pilot"] and not run["simulated"]
    assert run["config"] == summary["config"]
    assert summary["settings"]["seed"] == run["config"]["seed"] == 2025
    assert summary["settings"]["resolution"] == [512, 512]
    assert summary["settings"]["style_references_per_sample"] == int(line["refs"]) == 3
    assert summary["quality"]["independent_references"] == 648
    assert summary["cohort"] == line["cohort"]
    assert len({s["sample_id"] for s in samples}) == n
    assert Counter(s["physical_gpu"] for s in samples) == {"0": n // 2, "1": n // 2}

    confusion = Counter()
    for s, record, pair in zip(samples, run["samples"], manifest):
        sid = s["sample_id"]
        assert sid == record["sample_id"] == pair["sample_id"]
        assert record["status"] == "ok" and not record["simulated"]
        assert record["nfe"] == int(s["nfe"]) == int(line["nfe"]) == 4
        assert s["style"] == record["style"] == pair["style"]
        assert record["content_id"] == pair["content_id"] == s["content_id"]
        assert len(record["style_paths"]) == 3
        assert record["style_paths"] == pair["style_paths"]
        assert record["content_path"] == pair["content_path"]
        assert str(record["physical_gpu"]) == s["physical_gpu"]
        receipt = predictions.pop((name, sid))
        assert receipt["gpu"] == s["physical_gpu"]
        for key in ("png_sha256", "clip_0_sha256", "clip_1_sha256", "clip_mean_sha256"):
            assert len(receipt[key]) == 64 and len(bytes.fromhex(receipt[key])) == 32
        if name in EXAMPLES and sid == manifest[0]["sample_id"]:
            assert sha((ROOT / "examples" / (EXAMPLES[name] + ".png")).read_bytes()) == receipt["png_sha256"]
        close(record["total_ms"], s["total_ms"])
        close(record["peak_vram_mb"], s["peak_vram_mib"])
        for field, value in record["timing_ms"].items():
            close(value, s[field])
        labels = s["retrieved_top3"].split("|")
        assert len(set(labels)) == 3 and labels[0] == s["style_retrieved"]
        assert int(s["style_top1_correct"]) == (s["style"] == labels[0])
        assert int(s["style_top3_correct"]) == (s["style"] in labels)
        confusion[s["style"], labels[0]] += 1

    quality = summary["quality"]
    for key in (*QUALITY, "style_top3_accuracy"):
        close(line[key], quality[key])
        if key not in ("artfid", "style_fid"):
            field = key.replace("_accuracy", "_correct")
            close(line[key], statistics.mean(float(r[field]) for r in samples))
    close(quality["artfid"], (1 + quality["lpips_alex"]) * (1 + quality["style_fid"]))
    warm = [float(r["total_ms"]) for r in samples if not float(r["model_load_ms"])]
    close(line["steady_ms"], statistics.mean(warm))
    close(line["decode_ms"], statistics.mean(float(r["decode_ms"]) for r in samples))
    close(line["peak_mib"], max(float(r["peak_vram_mib"]) for r in samples))
    per_style = table(ROOT / name / "per_style.csv")
    matrix = table(ROOT / name / "confusion.csv")
    classes = {r["style"] for r in samples}
    assert len(classes) == len(per_style) == len(matrix) == 8
    assert classes == {r["style"] for r in matrix} == {r["style"] for r in per_style}
    for row in matrix:
        for label in classes:
            assert int(row[label]) == confusion[row["style"], label]
    for row in per_style:
        label = row["style"]
        group = [r for r in samples if r["style"] == label]
        assert len(group) == int(row["generated"]) == n // 8
        assert int(row["predicted_total"]) == sum(confusion[c, label] for c in classes)
        for key in ("style_top1_accuracy", "style_top3_accuracy", "lpips_alex", "dinov2_vits14_cosine"):
            field = key.replace("_accuracy", "_correct")
            close(row[key], statistics.mean(float(r[field]) for r in group))
    print(f"OK  {name}  {n} pairs")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so assertions are enabled.")
    for entry in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, path = entry.split("  ", 1)
        assert digest == sha((ROOT / path).read_bytes()), path
    originals = {(r["root"], r["path"]): r["sha256"] for r in table(ROOT / "server_sha256.csv")}
    comparison = {r["method"]: r for r in table(ROOT / "comparison.csv")}
    assert set(comparison) == {*EXAMPLES, CAMPUS, "D_1step", "E_4step"}
    with zipfile.ZipFile(ROOT.parent / "scflow-def-verified-2026-11-26.zip") as history:
        fixed = zipfile.ZipFile(io.BytesIO(history.read("scflow_fixed_1v4_benchmark.zip")))
        bench = zipfile.ZipFile(io.BytesIO(history.read("scflow_full_benchmark_metrics.zip")))
    with fixed, bench, zipfile.ZipFile(ROOT / "records.zip") as archive:
        assert archive.testzip() is None
        for label, n in (("D_1step", 1), ("E_4step", 4)):
            baseline = json.loads(fixed.read(f"fixed_{n}_image/summary.json"))
            for key in QUALITY:
                close(comparison[label][key], baseline["quality"][key])
        for filename in ("evaluate.py", "run_worker.py"):
            assert sha(fixed.read("reproduction/" + filename)) == originals["Baseline", "runs/setup/fixed4_benchmark/" + filename]
        coco = bench.read("coco_wikiart_v1/manifest.jsonl")
        refs = bench.read("wikiart_balanced_eval_v1/style_eval_manifest.jsonl")
        assert sha(coco) == originals["Data", "benchmark/coco_wikiart_v1/manifest.jsonl"]
        assert sha(refs) == originals["Data", "benchmark/wikiart_balanced_eval_v1/style_eval_manifest.jsonl"]
        assert len(refs.splitlines()) == 648
        assert archive.read("queue.log").strip().endswith(b"queue exit=0")
        assert b"ALL_OPTIMIZATION_TESTS_PASSED" in archive.read("preflight.log")
        receipts = list(csv.DictReader(io.StringIO(archive.read("predictions.csv").decode())))
        predictions = {(r["group"], r["sample_id"]): r for r in receipts}
        assert len(predictions) == len(receipts) == 4240
        data_root = json.loads(coco.splitlines()[0])["content_path"].split("/Data/benchmark/")[0]
        normalized = coco.replace(data_root.encode(), b"__DATA_ROOT__")
        campus = archive.read("csu_rebuilt_240.jsonl")
        assert sha(campus.replace(b"__DATA_ROOT__", data_root.encode())) == originals["Output", "csu_rebuilt_240.jsonl"]
        for name in (*EXAMPLES, CAMPUS):
            payload = archive.read(name + "/run.json")
            assert sha(payload.replace(b"__DATA_ROOT__", data_root.encode())) == originals["Output", name + "/run.json"]
            run = json.loads(payload)
            summary = json.loads((ROOT / name / "summary.json").read_bytes())
            digest = originals["Output", "csu_rebuilt_240.jsonl"] if name == CAMPUS else sha(coco)
            assert run["manifest_sha256"] == summary["manifest_sha256"] == digest
            assert summary["evaluator_sha256"] == originals["Baseline", "runs/setup/fixed4_benchmark/evaluate.py"]
            pairs = [json.loads(s) for s in (campus if name == CAMPUS else normalized).splitlines()]
            check_group(name, comparison[name], table(ROOT / name / "samples.csv"), summary, run, pairs, predictions)
        assert not predictions
    print("OK  4,240 samples, 16,960 recorded file digests and historical D/E metrics")


if __name__ == "__main__":
    main()
