#!/usr/bin/env python3
"""Offline stdlib verifier for results/opt-round3-2027-01-01/results_round3.json."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "results_round3.json"

JOINT24 = {"01","02","03","04","05","06","07","09","10","11","12","13","14","15","22","23","24","26","27","30","33","36","37","38"}
DEV8 = {"03","09","12","18","25","30","33","38"}
METRICS = ("edge_f1", "blur_ssim", "lpips", "clip_content", "clip_style", "style_gain", "dec_s")


def close(a: float, b: float, msg: str) -> None:
    if not math.isclose(float(a), float(b), abs_tol=1e-4):
        raise ValueError(f"{msg}: expected {b}, got {a}")


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    photos = set(data["fresh_photos"])
    assert len(photos) == 8, f"Expected 8 fresh photos, got {len(photos)}"
    assert photos.isdisjoint(JOINT24), f"Leakage with joint-2026-12-28: {photos & JOINT24}"
    assert photos.isdisjoint(DEV8), f"Leakage with 8-scene set: {photos & DEV8}"

    # Verify Experiment A summaries from per-case rows
    exp_a = data["experiment_A_single_factor"]
    expected_arms = ("S0_A5_Base", "S1_ShallowRho", "S2_HighAlpha", "S3_LinearMask", "S4_SharpMask", "S5_MaskedLatentStyle")
    assert set(exp_a.keys()) == set(expected_arms)
    for arm in expected_arms:
        cases = exp_a[arm]["cases"]
        assert len(cases) == 8, f"{arm} expected 8 cases"
        for m in METRICS:
            avg = sum(c[m] for c in cases) / len(cases)
            close(exp_a[arm]["summary"][m], avg, f"ExpA {arm}.{m}")

    # Verify Experiment B policies & exact equal-budget random expectations
    exp_b = data["experiment_B_independent_inverted"]
    per_pair = exp_b["per_pair"]
    keys = sorted(per_pair.keys())
    assert len(keys) == 16 and exp_b["n_unseen_pairs"] == 16

    for k in keys:
        assert per_pair[k]["std_K"] + per_pair[k]["inv_K"] == 5

    def check_sel(name: str, step_map: dict[str, int]) -> None:
        close(exp_b[name]["avg_steps"], sum(step_map.values()) / len(keys), f"ExpB {name}.avg_steps")
        for m in METRICS:
            val = sum(per_pair[k]["arms"][f"fixed{step_map[k]}"][m] for k in keys) / len(keys)
            close(exp_b[name][m], val, f"ExpB {name}.{m}")

    def check_rand(name: str, step_map: dict[str, int]) -> None:
        counts = Counter(step_map.values())
        n = len(keys)
        close(exp_b[name]["avg_steps"], sum(s * c for s, c in counts.items()) / n, f"ExpB {name}.avg_steps")
        for m in METRICS:
            val = sum((counts[s] / n) * (sum(per_pair[k]["arms"][f"fixed{s}"][m] for k in keys) / n) for s in (1, 2, 3, 4) if counts[s])
            close(exp_b[name][m], val, f"ExpB {name}.{m}")

    std_map = {k: per_pair[k]["std_K"] for k in keys}
    inv_map = {k: per_pair[k]["inv_K"] for k in keys}
    for s in (1, 2, 3, 4):
        check_sel(f"fixed{s}", {k: s for k in keys})
    check_sel("orig_joint", std_map)
    check_rand("orig_equal_budget_random", std_map)
    check_sel("inverted_5_minus_K", inv_map)
    check_rand("inverted_equal_budget_random", inv_map)

    print("ROUND3_VERIFY_OK: 8 fresh zero-leakage photos, 48 ExpA + 64 ExpB records verified.")


if __name__ == "__main__":
    main()
