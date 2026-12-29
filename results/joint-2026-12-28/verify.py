"""Recompute published statistics from the per-pair table, without image assets."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "joint"))
import analyze
import budget


def check_reports(root):
    csv_path = root / "analysis.csv"
    rows = analyze.read_csv(csv_path)
    expected = {(p, s, arm) for p, s in analyze.PAIRS for arm in analyze.ARMS}
    actual = {(r["photo"], r["style"], r["arm"]) for r in rows}
    if actual != expected or len(rows) != len(expected) or len({r["sid"] for r in rows}) != len(rows):
        raise ValueError("Expected one unique record per photo, style and arm")
    for row in rows:
        split = "calibration" if row["photo"] in analyze.CALIBRATION else "holdout"
        if row["split"] != split:
            raise ValueError(f"Incorrect split for {row['sid']}")
        for key in (*analyze.SCORES, "copy"):
            if not row[key] and key in analyze.OPTIONAL:
                del row[key]
            else:
                row[key] = int(row[key]) if key in ("steps", "copy") else float(row[key])
    summary = analyze.summarize(rows)
    pairs = budget.read_pairs(csv_path)
    holdout = [p for p in pairs if p["joint"]["split"] == "holdout"]
    splits = {"holdout": budget.summarize(holdout), "all": budget.summarize(pairs)}
    for name, data in [("summary.json", summary), ("budget.json", {"splits": splits})]:
        if json.loads((root / name).read_text(encoding="utf8")) != data:
            raise ValueError(f"Recomputed statistics differ from {name}")
    for name, text in [("report.md", analyze.report(summary)), ("budget.md", budget.report(splits))]:
        if (root / name).read_text(encoding="utf8") != text:
            raise ValueError(f"Recomputed report differs from {name}")
    print(f"{len(rows)} records, {len(pairs)} pairs, {len(holdout)} held out. Reports match.")


if __name__ == "__main__":
    check_reports(ROOT)
