"""Offline paired evaluation of campus experiments. No GPU, downloads or model inference."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re
from statistics import fmean

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.feature import canny
from skimage.metrics import structural_similarity

WORKSPACE = Path(__file__).resolve().parents[2]
PHOTOS = "01 02 03 04 05 06 07 09 10 11 12 13 14 15 22 23 24 26 27 30 33 36 37 38".split()
CALIBRATION = "02 04 26 30 36 38".split()
STYLES = ("Art_Nouveau", "Cubism", "Impressionism")
PAIRS = {(p, s) for p in PHOTOS for s in STYLES}
NEW = ("joint", "plain", "fixed1", "fixed2", "fixed3", "fixed4")
ARMS = (*NEW, "old_adaptive")
OPTIONAL = ("dino", "lpips", "hit8", "target_cos")
SCORES = ("steps", "f1", "ssim", "rgb_mae", *OPTIONAL)
FIELDS = ("sid", "photo", "style", "arm", "split", *SCORES, "copy", "precision", "recall",
          "ref_edge_n", "edge_n", "sha256", "source_sha256")
SPLITS = {"all": "全部", "calibration": "校准集", "holdout": "留出集"}


def read_csv(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_lines(path):
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                yield json.loads(line)


def metrics(row):
    values = {}
    for key in OPTIONAL:
        value = row.get(key)
        if value in ("", None):
            continue
        value = float(value)
        if not math.isfinite(value) or (key == "hit8" and value not in (0, 1)):
            raise ValueError(f"{row.get('sid')} 的 {key} 无效")
        values[key] = value
    return values


def new_records(batch):
    records = {}
    signatures, chosen, joint, reused = set(), {}, {}, {}
    for file in sorted(batch.glob("rows[0-9]*.jsonl")):
        for row in read_lines(file):
            sid, arm, steps = row["sid"], row["arm"], row["steps"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", sid) or sid in records:
                raise ValueError(f"非法或重复 sid {sid}")
            if arm not in NEW or type(steps) is not int or steps not in range(1, 5):
                raise ValueError(f"{sid} 分组或步数无效")
            if arm.startswith("fixed") and arm != f"fixed{steps}":
                raise ValueError(f"{sid} 的 {arm} 与 {steps} 步不符")
            if not re.fullmatch("[a-f0-9]{64}", row["sha256"]):
                raise ValueError(f"{sid} 缺少有效 SHA-256")
            signatures.add(row.get("run_signature"))
            if len(signatures) > 1:
                raise ValueError(f"{sid} 的 run_signature 与其他记录不符")
            if row.get("nfe", steps) != steps:
                raise ValueError(f"{sid} 的 nfe 与步数不符")
            pair = str(row["photo"]).zfill(2), row["style"]
            if "chosen" in row:
                selected = row["chosen"]
                if selected not in range(1, 5) or chosen.setdefault(pair, selected) != selected:
                    raise ValueError(f"{sid} 的 chosen 与同一配对的选步不符")
            if arm == "joint":
                joint[pair] = (steps, row["sha256"])
            if row.get("decode_reused"):
                if not arm.startswith("fixed"):
                    raise ValueError(f"{sid} 的 decode_reused 应为假")
                reused[sid] = pair, (steps, row["sha256"])
            records[sid] = dict(sid=sid, arm=arm, steps=steps, sha256=row["sha256"],
                                photo=pair[0], style=pair[1],
                                path=batch / "images" / f"{sid}.png")
    for pair, selected in chosen.items():
        if pair in joint and joint[pair][0] != selected:
            raise ValueError(f"{pair} 的 chosen 与 joint 步数不符")
    for sid, (pair, identity) in reused.items():
        if joint.get(pair) != identity:
            raise ValueError(f"{sid} 标记 decode_reused 但找不到步数和哈希相同的 joint")
    seen = set()
    for entry in read_csv(batch / "metrics.csv"):
        sid = entry["sid"]
        if sid in seen or sid not in records:
            raise ValueError(f"metrics.csv 重复或未登记的 sid {sid}")
        seen.add(sid)
        for name in ("photo", "style", "arm", "steps", "sha256"):
            if entry.get(name) and entry[name] != str(records[sid][name]):
                raise ValueError(f"metrics.csv 的 {sid} 与生成记录的 {name} 不符")
        records[sid].update(metrics(entry))
    return list(records.values())


def historical_records(workspace, campus):
    old = workspace / "SCFlow-自适应验证-20261215"
    folders = {1: old / "GPU" / "fixed1", 4: campus / "scflow"}
    digests = {(k, r["content_id"], r["style"]): r["png_sha256"]
               for k, folder in folders.items() for r in read_lines(folder / "records.jsonl")}
    for r in read_csv(old / "结果表" / "校园逐对.csv"):
        steps, photo, style = int(r["selected"]), r["photo"], r["style"]
        sid = f"{photo}_{style}_old_adaptive"
        if steps not in folders:
            raise ValueError(f"{sid} 旧自适应只允许 1 或 4 步")
        scores = metrics(dict(sid=sid, dino=r.get("dinov2_vits14_cosine_shared"),
                              lpips=r.get("lpips_alex_shared"), hit8=r.get("style_top1_correct_shared")))
        yield dict(sid=sid, arm="old_adaptive", photo=photo.removeprefix("campus_"), style=style,
                   steps=steps, sha256=digests.get((steps, photo, style)), **scores,
                   path=folders[steps] / "images" / style / f"{photo}.png")


def checked_bytes(path, expected):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected and digest != expected:
        raise ValueError(f"SHA-256 校验失败 {path}")
    return data, digest


def reference(data):
    # Match spatial_eval.py: centered 768px crop, then bilinear half-pixel resampling.
    with Image.open(BytesIO(data)) as image:
        crop = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (768, 768),
                            method=Image.Resampling.LANCZOS)
        return cv2.resize(np.asarray(crop, dtype=np.float64), (512, 512), interpolation=cv2.INTER_LINEAR)


def spatial(rgb):
    y = np.einsum("hwc,c->hw", rgb, [0.299, 0.587, 0.114]) / 255.0
    edge = canny(y, sigma=1, low_threshold=0.10, high_threshold=0.20, mode="reflect")
    return gaussian_filter(y, sigma=1.5, mode="reflect"), edge


def measure(ref, ref_maps, data):
    with Image.open(BytesIO(data)) as image:
        if (image.format, image.size, image.mode) != ("PNG", (512, 512), "RGB"):
            raise ValueError("预期 512×512 RGB PNG")
        rgb = np.asarray(image)
    y, actual = spatial(rgb)
    source, expected = ref_maps
    n, m = int(expected.sum()), int(actual.sum())
    if n and m:
        precision = float(np.mean(distance_transform_edt(~expected)[actual] <= 3))
        recall = float(np.mean(distance_transform_edt(~actual)[expected] <= 3))
    else:
        precision = recall = float(n == m)
    denom = precision + recall
    ssim = structural_similarity(source, y, data_range=1.0, win_size=11, gaussian_weights=True,
                                 sigma=1.5, use_sample_covariance=False)
    aligned = np.rint(ref)
    return dict(precision=precision, recall=recall, f1=2 * precision * recall / denom if denom else 0,
                edge_n=m, ref_edge_n=n, ssim=float(ssim), rgb_mae=float(np.abs(aligned - rgb).mean() / 255),
                copy=int(np.array_equal(aligned, rgb)))


def evaluate(batch, workspace):
    campus = workspace / "SCFlow-结题-校园实验" / "generation"
    inputs = {r["input_file"]: r["input_sha256"] for r in read_csv(campus / "campus_source_rows.csv")}
    records = new_records(batch) + list(historical_records(workspace, campus))
    groups, index, ids = defaultdict(list), {}, set()
    for row in records:
        photo, style, arm = row["photo"], row["style"], row["arm"]
        if (photo, style) not in PAIRS:
            raise ValueError(f"未知照片或画派 {photo} {style}")
        key = photo, style, arm
        if key in index or row["sid"] in ids:
            raise ValueError(f"重复记录 {key}")
        ids.add(row["sid"])
        index[key] = row["steps"]
        groups[photo].append(row)
    for p, s in PAIRS:
        if (p, s, "joint") in index and (p, s, "plain") in index:
            if index[p, s, "joint"] != index[p, s, "plain"]:
                raise ValueError(f"{p} {s} 的 joint 与 plain 步数不一致")

    def per_photo(photo):
        name = f"campus_{photo}.jpg"
        data, src_hash = checked_bytes(campus / "inputs" / name, inputs.get(name))
        ref = reference(data)
        ref_maps = spatial(ref)
        cache = {}
        for row in groups[photo]:
            data, digest = checked_bytes(row.pop("path"), row["sha256"])
            if digest not in cache:
                cache[digest] = measure(ref, ref_maps, data)
            row.update(cache[digest], sha256=digest, source_sha256=src_hash,
                       split="calibration" if photo in CALIBRATION else "holdout")
        return sorted(groups[photo], key=lambda x: (x["style"], ARMS.index(x["arm"])))

    with ThreadPoolExecutor(max_workers=4) as pool:
        return [row for group in pool.map(per_photo, sorted(groups)) for row in group]


def arm_stats(rows):
    counts = Counter(r["steps"] for r in rows)
    result = {"n": len(rows), "photos": len({r["photo"] for r in rows}),
              "step_counts": {str(k): counts[k] for k in range(1, 5)},
              "copies": sum(r["copy"] for r in rows), "metric_n": {}}
    for key in SCORES:
        values = [r[key] for r in rows if key in r]
        result["metric_n"][key] = len(values)
        result[key] = fmean(values) if values else None
    return result


def paired(joint, other):
    keys = sorted(joint.keys() & other.keys())
    result = {"n": len(keys)}
    for metric in SCORES:
        # Resample photographs, preserving all corresponding styles in both arms.
        by_photo = defaultdict(list)
        for key in keys:
            if metric in joint[key] and metric in other[key]:
                by_photo[key[0]].append(joint[key][metric] - other[key][metric])
        delta = [v for cluster in by_photo.values() for v in cluster]
        ci = None
        n = len(by_photo)
        if n >= 2:
            draw = np.random.default_rng(2025).integers(n, size=(2000, n))
            sums = np.array([sum(v) for v in by_photo.values()])
            counts = np.array([len(v) for v in by_photo.values()])
            samples = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
            ci = np.percentile(samples, [2.5, 97.5]).tolist()
        result[metric] = dict(n=len(delta), photos=n, delta=fmean(delta) if delta else None,
                              ci95=ci, wins=sum(v > 0 for v in delta), ties=delta.count(0))
    return result


def summarize(rows):
    splits = {}
    for name in SPLITS:
        by_arm = {a: {} for a in ARMS}
        for row in rows:
            if name == "all" or row["split"] == name:
                by_arm[row["arm"]][row["photo"], row["style"]] = row
        splits[name] = {
            "arms": {a: arm_stats(x.values()) for a, x in by_arm.items()},
            "paired": {a: paired(by_arm["joint"], x) for a, x in by_arm.items() if a != "joint"},
        }
    missing = {a: sorted(f"{p}_{s}" for p, s in PAIRS - by_keys(rows, a)) for a in ARMS}
    return dict(complete=not any(missing.values()), missing=missing, splits=splits,
                calibration=CALIBRATION, holdout=sorted(set(PHOTOS) - set(CALIBRATION)))


def by_keys(rows, arm):
    return {(r["photo"], r["style"]) for r in rows if r["arm"] == arm}


def fmt(x):
    return "—" if x is None else f"{x:.4f}"


def report(summary):
    status = "各组均已覆盖 72 对。" if summary["complete"] else "数据未齐，每组计划 72 对，以下仅汇总已核验的记录。"
    lines = ["# 校园联合实验", "", status + "同一照片的三种画风相关，按照片划分校准集和留出集。",
             "步数栏按 1、2、3、4 步顺序列出张数。缺测记为 —，部分指标的括号给出实测张数。"]
    for split in ("holdout", "calibration", "all"):
        block = summary["splits"][split]
        lines += ["", f"## {SPLITS[split]}", "",
                  "| 方案 | 对数 | 均步数 | 步数分布 | 边缘 F1 | 模糊 SSIM | RGB 差 | 复制数 | DINOv2 | LPIPS | 八类命中率 | 目标余弦 |",
                  "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for arm, data in block["arms"].items():
            counts = "/".join(map(str, data["step_counts"].values()))
            values = [arm, str(data["n"]), fmt(data["steps"]), counts, fmt(data["f1"]),
                      fmt(data["ssim"]), fmt(data["rgb_mae"]), str(data["copies"])]
            for key in OPTIONAL:
                n = data["metric_n"][key]
                values.append(fmt(data[key]) + (f" ({n})" if 0 < n < data["n"] else ""))
            lines.append("| " + " | ".join(values) + " |")
        lines += ["", "同一照片与画派配对，差值为 joint 减对照。方括号为按照片重采样 2,000 次的 95% 区间。", "",
                  "| 对照 | 对数 | 步数差 | F1 差 | SSIM 差 | F1 更高对数 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for arm, comp in block["paired"].items():
            values = [arm, str(comp["n"]), fmt(comp["steps"]["delta"])]
            for key in ("f1", "ssim"):
                ci = comp[key]["ci95"]
                values.append(fmt(comp[key]["delta"]) + (f" [{fmt(ci[0])}, {fmt(ci[1])}]" if ci else ""))
            lines.append("| " + " | ".join(values + [str(comp["f1"]["wins"])]) + " |")
    lines += ["", "## 解读范围", "",
              "- joint 使用动态选步和结构保护，plain 采用相同步数去掉保护。fixed1 至 fixed4 是新方案固定步数对照。旧自适应 old_adaptive 的其他设置可能不同，只做跨方案比较。",
              "- F1 和 SSIM 越高，结构越接近原照。RGB 差是对齐后各通道的平均绝对差除以 255，复制数统计逐像素完全一致的输出。像素差异无法单独证明画风正确。",
              "- 画派命中率和目标余弦衡量画风匹配，DINOv2 和 LPIPS 描述内容相似性。Flow 步数只反映积分预算，无法推算整图耗时。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="实验目录，含 rows*.jsonl 与 images/")
    parser.add_argument("--workspace", type=Path, default=WORKSPACE, help="03-项目工作区")
    parser.add_argument("--strict", action="store_true", help="缺组仍写报告，退出码为 2")
    args = parser.parse_args()
    if not args.batch.is_dir():
        parser.error(f"实验目录不存在 {args.batch}")
    try:
        rows = evaluate(args.batch, args.workspace)
        summary = summarize(rows)
        with (args.batch / "analysis.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
        (args.batch / "summary.json").write_text(text + "\n", encoding="utf-8")
        (args.batch / "report.md").write_text(report(summary), encoding="utf-8")
    except (KeyError, TypeError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print("  ".join(f"{arm} {72 - len(x)}/72" for arm, x in summary["missing"].items()))
    if args.strict and not summary["complete"]:
        parser.error("缺少完整的 72 对记录，详见 summary.json 中的 missing")


if __name__ == "__main__":
    main()
