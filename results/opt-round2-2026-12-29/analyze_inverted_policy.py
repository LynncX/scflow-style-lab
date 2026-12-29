#!/usr/bin/env python3
"""Reproduce the offline inverted adaptive-step policy (5 - s) analysis
on the 54 held-out campus pairs from results/joint-2026-12-28/analysis.csv.

Zero leakage: uses only the official holdout split (split == "holdout").
Compares original joint routing vs exact mathematical expectation of
equal-budget random step allocation vs inverted priority (5 - s).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = ROOT / "results" / "joint-2026-12-28" / "analysis.csv"
METRICS = ["f1", "ssim", "dino", "lpips", "hit8"]


def load_holdout(path: Path) -> tuple[dict[tuple[str, str], dict[str, dict]], list[tuple[str, str]]]:
    by_pair: dict[tuple[str, str], dict[str, dict]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] != "holdout":
                continue
            key = (row["photo"], row["style"])
            by_pair.setdefault(key, {})[row["arm"]] = {
                "steps": int(row["steps"]),
                **{m: float(row[m]) for m in METRICS},
            }
    keys = sorted(by_pair.keys())
    return by_pair, keys


def eval_arms(by_pair: dict, keys: list, step_map: dict[tuple[str, str], int]) -> dict[str, float]:
    n = len(keys)
    out = {"avg_steps": sum(step_map[k] for k in keys) / n}
    for m in METRICS:
        out[m] = sum(by_pair[k][f"fixed{step_map[k]}"][m] for k in keys) / n
    return out


def eval_equal_budget_random(by_pair: dict, keys: list, step_map: dict[tuple[str, str], int]) -> dict[str, float]:
    n = len(keys)
    counts = Counter(step_map.values())
    out = {"avg_steps": sum(s * c for s, c in counts.items()) / n}
    for m in METRICS:
        # Exact expectation over all uniform random permutations of step_map across holdout pairs
        out[m] = sum(
            (counts[s] / n) * (sum(by_pair[k][f"fixed{s}"][m] for k in keys) / n)
            for s in (1, 2, 3, 4)
            if counts[s]
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze inverted adaptive-step policy on 54 holdout campus pairs.")
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Path to results/joint-2026-12-28/analysis.csv")
    args = ap.parse_args()
    by_pair, keys = load_holdout(args.csv)
    assert len(keys) == 54, f"Expected 54 holdout pairs, got {len(keys)}"

    orig_steps = {k: by_pair[k]["joint"]["steps"] for k in keys}
    inv_steps = {k: 5 - orig_steps[k] for k in keys}

    summary = {
        "n_holdout_pairs": len(keys),
        "plain": {
            "avg_steps": sum(by_pair[k]["plain"]["steps"] for k in keys) / len(keys),
            **{m: sum(by_pair[k]["plain"][m] for k in keys) / len(keys) for m in METRICS},
        },
        "orig_joint": eval_arms(by_pair, keys, orig_steps),
        "orig_equal_budget_random": eval_equal_budget_random(by_pair, keys, orig_steps),
        "fixed1": eval_arms(by_pair, keys, {k: 1 for k in keys}),
        "fixed4": eval_arms(by_pair, keys, {k: 4 for k in keys}),
        "inverted_5_minus_s": eval_arms(by_pair, keys, inv_steps),
        "inverted_equal_budget_random": eval_equal_budget_random(by_pair, keys, inv_steps),
    }

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n--- Deltas: inverted_5_minus_s vs inverted_equal_budget_random ---")
    for m in METRICS:
        d = summary["inverted_5_minus_s"][m] - summary["inverted_equal_budget_random"][m]
        print(f"  {m:10s}: {d:+.5f}")


if __name__ == "__main__":
    main()
