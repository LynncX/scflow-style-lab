"""Verify the paper's published tables and paired comparisons using Python 3.9+."""
import csv
import math
from collections import Counter
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parent / "data"


def read(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, message):
    check(math.isclose(float(a), float(b), abs_tol=1e-7), message)


def paired(name, photos, styles):
    rows = read(name)
    ids = {(r["photo"], r["style"]) for r in rows}
    check(len(ids) == len(rows) == photos * styles, name + " pairs")
    counts = Counter(r["photo"] for r in rows)
    check(len(counts) == photos and set(counts.values()) == {styles}, name + " photos")
    check(len({r["style"] for r in rows}) == styles, name + " styles")
    return rows


def main():
    src = read("public")
    table = {(r["method"], r["split"]): r for r in src}
    methods = {r["method"] for r in src}
    check(len(table) == len(src) == 42 and len(methods) == 14, "public design")
    for method in methods:
        for split, n in (("dev", 160), ("hold", 640), ("all", 800)):
            r = table[method, split]
            check(int(r["n"]) == n, "split size")
            score = (1 + float(r["style_fid"])) * (1 + float(r["lpips"]))
            close(score, r["artfid"], (method, split, score))

    def art(method, split="all"):
        return float(table[method, split]["artfid"])

    external = ["adain", "stytr2", "wct2", "adaattn", "styleid", "reinhard", "mkl", "hist"]
    check(min(external, key=art) == "styleid", "external ranking")
    diffs = [round(100 * (1 - art("trial1") / art(m)), 2) for m in ("styleid", "adaattn")]
    check(diffs == [1.91, 13.67], "relative differences")
    for split, expected in (("all", [15.847, 16.156, 15.644]), ("hold", [16.406, 16.670, 16.253])):
        scores = [round(art(m, split), 3) for m in ("trial1", "styleid", "trial1_no_flow")]
        check(scores == expected, "ArtFID " + split)
        print(split, "ArtFID (fusion, StyleID, photo control)", scores)
    intervals = read("jackknife")
    check({r["split"] for r in intervals} == {"all", "hold"}, "jackknife splits")
    for row in intervals:
        split = row["split"]
        diff = art("trial1", split) - art("styleid", split)
        close(row["diff"], diff, split)
        # Two-sided t critical values at 95%, df = number of photographs - 1.
        critical = {79: 1.99045021023, 99: 1.98421695159}[int(row["photos"]) - 1]
        for k, sign in (("lower", -1), ("upper", 1)):
            close(row[k], diff + sign * critical * float(row["se"]), k)
        check(float(row["lower"]) < 0 < float(row["upper"]), "interval crosses zero")

    held = paired("heldout_lpips", 80, 8)
    for method in ("trial1", "trial1_no_flow", "trial1_no_prior"):
        close(mean(float(r[method]) for r in held), table[method, "hold"]["lpips"], method)
    check(all(float(r["trial1"]) < float(r["trial1_no_prior"]) for r in held), "LPIPS pairs")

    campus = paired("campus_structure", 24, 3)
    summaries = {r["method"]: r for r in read("campus")}
    metrics = ("f1", "ssim")
    for method in ("styleid", "trial1"):
        for k in metrics:
            close(mean(float(r[method + "_" + k]) for r in campus), summaries[method][k], k)
    for k, expected in zip(metrics, (0.8892, 0.8305)):
        check(round(mean(float(r["trial1_no_flow_" + k]) for r in campus), 4) == expected, k)

    def both(rows):
        return all(mean(float(r["trial1_" + k]) - float(r["styleid_" + k])
                        for r in rows) > 0 for k in metrics)

    pairs = sum(both([r]) for r in campus)
    photos = sum(both([r for r in campus if r["photo"] == i]) for i in {r["photo"] for r in campus})
    check((pairs, photos) == (59, 22), "campus counts")
    print("Both metrics higher vs StyleID:", pairs, "/ 72 pairs,", photos, "/ 24 photos")

    grid = read("grid")
    styles = read("grid_styles")
    check(len({(r["redraw"], r["alpha"]) for r in grid}) == len(grid) == 25, "grid size")
    check(sum(int(r["n"]) for r in styles) == sum(int(r["n"]) for r in grid) == 450, "grid n")
    close(sum(float(r["hit8"]) * int(r["n"]) for r in grid), sum(int(r["hits"]) for r in styles), "hits")
    print("OK: 42 ArtFID rows, 640 held-out LPIPS pairs, 72 campus pairs, 450 grid candidates.")


if __name__ == "__main__":
    main()
