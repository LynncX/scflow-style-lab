"""Reduce the verified analysis to the two populations displayed in the studio."""
import math
from statistics import fmean

METRICS=("steps","f1","ssim","dino","lpips","hit8")
ARMS=("joint","plain","fixed1","fixed2","fixed3","fixed4","old_adaptive")


def comparison(rows):
    groups={a:{} for a in ARMS}
    for r in rows:
        key=(r["photo"],r["style"])
        group=groups[r["arm"]]
        if key in group or not all(math.isfinite(float(r[m])) for m in METRICS):
            raise ValueError(f"Repeated or invalid metric for {key}")
        group[key]=r
    if not rows or any(group.keys()!=groups["joint"].keys() for group in groups.values()):
        raise ValueError("Incomplete comparison")
    means={a:{m:fmean(float(r[m]) for r in g.values()) for m in METRICS} for a,g in groups.items()}
    # Each pair gets step n with probability count(n) / N under a permutation.
    means["random"]={m:fmean(means["fixed"+str(r["steps"])][m] for r in groups["joint"].values())
                     for m in METRICS}
    return means


def offline_report(records, groups, pilot, adaptive):
    actual={r["sid"]:r for rows in groups.values() for r in rows}
    if len(records)!=504:
        raise ValueError("Expected all 504 paired evaluations")
    for r in records:
        p,s=r["photo"],r["style"]
        key="campus_"+p+"_"+s
        if r["split"]!=("calibration" if p in pilot else "holdout") or key not in groups:
            raise ValueError("Mismatched populations")
        if r["arm"]=="old_adaptive":
            if int(r["steps"])!=adaptive["cases"][key]["selected"]:
                raise ValueError("Wrong historical route")
        else:
            source=actual[p+"_"+s+"_"+r["arm"]]
            if r["sha256"]!=source["sha256"] or int(r["steps"])!=source["steps"]:
                raise ValueError("Stale analysis")
    return dict(all=comparison(records),holdout=comparison([r for r in records if r["split"]=="holdout"]))
