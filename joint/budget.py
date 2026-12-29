"""Compare joint routing with the exact expectation under shuffled step assignments."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import fmean


STEPS = (1, 2, 3, 4)
FIXED = tuple(f"fixed{k}" for k in STEPS)
ARMS = (*FIXED, "joint")
METRICS = ("f1", "ssim", "dino", "lpips", "hit8", "target_cos")
LABELS = ("边缘 F1", "模糊 SSIM", "DINOv2", "LPIPS", "八类命中率", "目标余弦")


def read_pairs(path):
    pairs, splits = defaultdict(dict), {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            arm = row["arm"]
            if arm not in ARMS:
                continue
            photo, split = row["photo"], row["split"]
            key = photo, row["style"]
            if split not in ("calibration", "holdout") or splits.setdefault(photo, split) != split:
                raise ValueError(f"照片 {photo} 的数据集划分无效或不一致")
            if arm in pairs[key]:
                raise ValueError(f"重复配对 {key} {arm}")
            k = int(row["steps"])
            if k not in STEPS or (arm in FIXED and arm != f"fixed{k}"):
                raise ValueError(f"{key} 的 {arm} 与 {k} 步不符")
            for metric in METRICS:
                value = row.get(metric)
                if value in ("", None):
                    row[metric] = None
                else:
                    number = float(value)
                    if not math.isfinite(number) or (metric == "hit8" and number not in (0, 1)):
                        raise ValueError(f"{key} {arm} 的 {metric} 无效")
                    row[metric] = number
            pairs[key][arm] = row
    for key, pair in pairs.items():
        missing = [arm for arm in ARMS if arm not in pair]
        if missing:
            raise ValueError(f"{key} 缺少 {', '.join(missing)}")
        selected = pair["joint"]
        fixed = pair["fixed" + selected["steps"]]
        if selected.get("sha256") != fixed.get("sha256"):
            raise ValueError(f"{key} 的动态结果与同一步数固定结果 SHA-256 不符")
    return list(pairs.values())


def summarize(pairs):
    n = len(pairs)
    if not n:
        raise ValueError("缺少可比较的动态与固定步数结果，请先核对 analysis.csv")
    counts = Counter(int(p["joint"]["steps"]) for p in pairs)
    total = sum(k * counts[k] for k in STEPS)
    scores = {}
    for metric in METRICS:
        result = {}
        for arm in ARMS:
            values = [p[arm][metric] for p in pairs]
            result[arm] = fmean(values) if None not in values else None
        # Each pair receives step k with marginal probability counts[k] / n.
        used = [(counts[k], result[f"fixed{k}"]) for k in STEPS if counts[k]]
        expected = None
        if all(value is not None for _, value in used):
            expected = math.fsum(count * value for count, value in used) / n
        result["random"] = expected
        actual = result["joint"]
        result["delta"] = actual - expected if None not in (actual, expected) else None
        scores[metric] = result
    return dict(n=n, photos=len({p["joint"]["photo"] for p in pairs}), total_steps=total,
                steps=total / n, step_counts={str(k): counts[k] for k in STEPS}, metrics=scores)


def report(splits):
    lines = ["# 动态积分的等预算对照", "",
             "在每个集合内，把动态方案的步数在所有照片与画派组合之间等概率打乱。"
             "每次打乱都保留四档频数和总步数。每一档固定结果的均值乘以该档频率，求和得到随机分配的精确期望。"]
    for name, label in (("holdout", "留出集"), ("all", "总体（含校准集）")):
        block = splits[name]
        counts = "、".join(str(block["step_counts"][str(k)]) for k in STEPS)
        lines += ["", f"## {label}", "",
                  f"{block['photos']} 张照片，{block['n']} 对。1 至 4 步依次为 {counts} 对。"
                  f"动态和随机方案各用 {block['total_steps']} 步，平均每对 {block['steps']:.4f} 步。", "",
                  "| 指标 | 固定 1 步 | 固定 2 步 | 固定 3 步 | 固定 4 步 | 动态 | 随机期望 | 动态减随机 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for metric, title in zip(METRICS, LABELS):
            values = block["metrics"][metric]
            cells = ["—" if values[k] is None else f"{values[k]:.6f}" for k in (*ARMS, "random", "delta")]
            lines.append("| " + " | ".join([title] + cells) + " |")
    lines += ["", "LPIPS 越低表示与原照的感知距离越小。表中差值都按动态减随机计算。"
              "某组指标缺测时均值留空，随机期望仅要求分配频数大于零的各档数据完整。",
              "这项比较描述本批样本的平均差异。它不检验统计显著性，也不估计整图推理耗时。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="实验目录或 analysis.csv")
    args = parser.parse_args()
    path = args.source / "analysis.csv" if args.source.is_dir() else args.source
    try:
        pairs = read_pairs(path)
        holdout = [p for p in pairs if p["joint"]["split"] == "holdout"]
        splits = {"holdout": summarize(holdout), "all": summarize(pairs)}
        payload = json.dumps({"splits": splits}, indent=2, ensure_ascii=False, allow_nan=False)
        path.with_name("budget.json").write_text(payload + "\n", encoding="utf-8")
        path.with_name("budget.md").write_text(report(splits), encoding="utf-8")
    except (OSError, KeyError, TypeError, ValueError) as e:
        parser.error(str(e))
    print(f"holdout {len(holdout)} / all {len(pairs)} -> {path.with_name('budget.md')}")


if __name__ == "__main__":
    main()
