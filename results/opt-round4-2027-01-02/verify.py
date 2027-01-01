#!/usr/bin/env python3
"""Offline stdlib-only verifier for results/opt-round4-2027-01-02/.

Verifies:
1. Strict zero-leakage separation across JOINT24, DEV8, Round-4 Dev (4 photos),
   and Round-4 Frozen Holdout (10 photos, including 6 brand-new photos).
2. Exact arithmetic recomputation of every Holdout arm's overall (20 pairs),
   Cubism (10), Drip (10), and Brand-New-6 (12 pairs) summaries from all 140 per-case rows.
3. Exact recomputation of all 7 Dev rounds (40 arms, 320 Dev images).
4. Pareto frontier dominance invariants reported in README.md.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HOLDOUT_PATH = ROOT / "results_round4_holdout.json"
DEV_PATH = ROOT / "results_round4_dev.json"

JOINT24 = {
    "01", "02", "03", "04", "05", "06", "07", "09", "10", "11", "12", "13",
    "14", "15", "22", "23", "24", "26", "27", "30", "33", "36", "37", "38",
}
DEV8 = {"03", "09", "12", "18", "25", "30", "33", "38"}
EXPECTED_DEV = {"08", "16", "19", "28"}
EXPECTED_HOLDOUT = {"17", "20", "21", "29", "31", "32", "34", "35", "39", "40"}
EXPECTED_BRAND_NEW_6 = {"17", "20", "21", "29", "35", "40"}
METRICS = ("edge_f1", "blur_ssim", "lpips", "clip_content", "clip_style", "style_gain", "dec_s")

EXPECTED_ARMS = (
    "H0_A5_Base",
    "H1_S3_LinearMask",
    "H2_Plus_DualAttn_Const",
    "H3_Plus_BellSchedule",
    "H4_Plus_FreqAnchor",
    "H5_Plus_StagedAlphaCFG",
    "H6_CG_DPFlow_Full",
)


def close(a: float, b: float, msg: str, tol: float = 1e-4) -> None:
    if not math.isclose(float(a), float(b), abs_tol=tol):
        raise ValueError(f"{msg}: expected {b}, got {a}")


def check_summary(summary: dict, rows: list[dict], prefix: str) -> None:
    for m in METRICS:
        avg = sum(float(r[m]) for r in rows) / len(rows)
        close(summary[m], avg, f"{prefix}.{m}")


def main() -> None:
    hold = json.loads(HOLDOUT_PATH.read_text(encoding="utf-8"))
    dev = json.loads(DEV_PATH.read_text(encoding="utf-8"))

    # 1. Anti-leakage checks
    dev_set = set(hold["dev_photos"])
    hold_set = set(hold["holdout_photos"])
    new6_set = set(hold["brand_new_6_photos"])
    assert dev_set == EXPECTED_DEV, f"Unexpected Dev set: {dev_set}"
    assert hold_set == EXPECTED_HOLDOUT, f"Unexpected Holdout set: {hold_set}"
    assert new6_set == EXPECTED_BRAND_NEW_6 and new6_set.issubset(hold_set)
    assert dev_set.isdisjoint(JOINT24) and dev_set.isdisjoint(DEV8)
    assert hold_set.isdisjoint(JOINT24) and hold_set.isdisjoint(DEV8)
    assert dev_set.isdisjoint(hold_set), f"Dev/Holdout leakage: {dev_set & hold_set}"
    assert set(dev["dev_photos"]) == EXPECTED_DEV

    # 2. Holdout 7-arm x 20-pair = 140-record verification
    arms = hold["arms"]
    assert tuple(arms.keys()) == EXPECTED_ARMS, f"Unexpected Holdout arms: {tuple(arms.keys())}"
    total_hold_cases = 0
    for arm in EXPECTED_ARMS:
        cases = arms[arm]["cases"]
        assert len(cases) == 20, f"{arm} expected 20 Holdout pairs, got {len(cases)}"
        total_hold_cases += len(cases)
        check_summary(arms[arm]["summary"], cases, f"Holdout.{arm}.all")
        cub = [c for c in cases if c["style"] == "cubism"]
        drp = [c for c in cases if c["style"] == "drip"]
        new6 = [c for c in cases if c["photo"] in EXPECTED_BRAND_NEW_6]
        assert len(cub) == 10 and len(drp) == 10 and len(new6) == 12
        check_summary(arms[arm]["summary_cubism"], cub, f"Holdout.{arm}.cubism")
        check_summary(arms[arm]["summary_drip"], drp, f"Holdout.{arm}.drip")
        check_summary(arms[arm]["summary_brand_new_6"], new6, f"Holdout.{arm}.brand_new_6")
    assert total_hold_cases == 140 and hold["n_generated_images"] == 140

    # 3. Verify key Pareto & single-factor claims
    s0 = arms["H0_A5_Base"]["summary"]
    s1 = arms["H1_S3_LinearMask"]["summary"]
    s2 = arms["H2_Plus_DualAttn_Const"]["summary"]
    s3 = arms["H3_Plus_BellSchedule"]["summary"]
    s4 = arms["H4_Plus_FreqAnchor"]["summary"]
    s5 = arms["H5_Plus_StagedAlphaCFG"]["summary"]
    s6 = arms["H6_CG_DPFlow_Full"]["summary"]

    # H2 beats H1 Style-Gain by >+70%, H2 Cubism beats H0 A5
    assert (s2["style_gain"] - s1["style_gain"]) / s1["style_gain"] > 0.70
    assert arms["H2_Plus_DualAttn_Const"]["summary_cubism"]["style_gain"] > arms["H0_A5_Base"]["summary_cubism"]["style_gain"]
    # H3 recovers Edge-F1 >= 0.75 while beating H1 Style-Gain by >+40%
    assert s3["edge_f1"] >= 0.75 and (s3["style_gain"] - s1["style_gain"]) / s1["style_gain"] > 0.40
    # H6 strictly dominates H1 on Edge-F1, Blur-SSIM, CLIP-Content, Style-Gain, and decode speed
    assert s6["edge_f1"] > s1["edge_f1"]
    assert s6["blur_ssim"] > s1["blur_ssim"]
    assert s6["clip_content"] > s1["clip_content"]
    assert s6["style_gain"] > s1["style_gain"]
    assert s6["dec_s"] < s1["dec_s"] < s0["dec_s"]
    # H4->H5 and H5->H6 both monotonically raise Style-Gain
    assert s5["style_gain"] > s4["style_gain"] and s6["style_gain"] > s5["style_gain"]

    # 4. Verify all 7 Dev rounds (40 arms, 320 generated images)
    rounds = dev["rounds"]
    assert len(rounds) == 7
    dev_arm_count = 0
    for r in rounds:
        assert set(r["dev_photos"]) == EXPECTED_DEV
        for arm_name, arm_obj in r["arms"].items():
            cases = arm_obj["cases"]
            assert len(cases) == 8, f"Dev {r['round']}.{arm_name} expected 8 cases"
            check_summary(arm_obj["summary"], cases, f"Dev.{r['round']}.{arm_name}")
            cub_sg = sum(c["style_gain"] for c in cases if c["style"] == "cubism") / 4.0
            drp_sg = sum(c["style_gain"] for c in cases if c["style"] == "drip") / 4.0
            close(arm_obj["summary"]["cubism_style_gain"], cub_sg, f"Dev.{r['round']}.{arm_name}.cub")
            close(arm_obj["summary"]["drip_style_gain"], drp_sg, f"Dev.{r['round']}.{arm_name}.drp")
            dev_arm_count += 1
    assert dev_arm_count == dev["n_arm_evaluations"] == 40

    print(
        f"ROUND4_VERIFY_OK: zero-leakage split verified (4 Dev / 10 Holdout incl. 6 brand-new); "
        f"140 Holdout records + {dev_arm_count * 8} Dev records (7 rounds) exact-recomputed."
    )


if __name__ == "__main__":
    main()
