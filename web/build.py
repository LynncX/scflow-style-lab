"""Build a portable, file:// compatible SCFlow studio from the course experiment archives."""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
COURSE = LAB.parent.parent
DEFAULT_OUT = COURSE / "02-结课成果" / "SCFlow工作台"
LAUNCHER = "启动在线推理.cmd"
UI_FILES = ("index.html", "studio.css", "app.js", "local.js", "adaptive.js", "live.js", "mark.svg",
            "serve.py", LAUNCHER)
GRID = LAB.parent / "SCFlow-结构与画风实验"
RESULTS = LAB.parent / "SCFlow-107-8fd7494" / "results"
CAMPUS = RESULTS / "csu30_x_8styles_ours"
GEN = LAB.parent / "SCFlow-结题-校园实验" / "generation"
ADAPTIVE = LAB.parent / "SCFlow-自适应验证-20261215"
JOINT = LAB.parent / "SCFlow-联合选步保真-20261228"
REPORT = LAB / "results" / "server107-2026-12-18"
PHOTOS = {"38": "银杏大道", "04": "半月湖", "02": "和平楼", "26": "天鹅湖", "30": "荷花池", "36": "红枫长椅"}
STYLES = {"Impressionism": "印象派", "Art_Nouveau": "新艺术", "Cubism": "立体主义",
          "Post_Impressionism": "后印象派", "Expressionism": "表现主义", "Realism": "现实主义",
          "Romanticism": "浪漫主义", "Baroque": "巴洛克"}
METHODS = {"D_1step": "D", "E_4step": "E", "ablation_A2_sdedit_debias": "A2", "ablation_A3_ddim_inv": "A3",
           "ablation_A4_plus_ortho": "A4", "ablation_LOO_no_ortho": "LOO", "main_A5_full_ours": "A5"}


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Image does not match the experiment record: {path}")


def local_asset(out, key, source, digest):
    # File origins cannot use fetch/canvas across local files. Load only the images
    # needed for the current selection as scripts, preserving the original bytes.
    validate(source, digest)
    mime = "jpeg" if source.suffix == ".jpg" else "png"
    data = base64.b64encode(source.read_bytes()).decode("ascii")
    (out / "media" / f"{key}.js").write_text(
        f'loadAsset("{key}","data:image/{mime};base64,{data}");\n', encoding="ascii")


def build_adaptive(out):
    protocol = read_json(ADAPTIVE / "protocol.json")
    validate(GEN / "plan.json", protocol["target_sha"])
    plan = read_json(GEN / "plan.json")
    gpu = ADAPTIVE / "GPU"
    gate = protocol["gate"]
    photos = set()
    for entry in plan["content"]:
        photo = entry["content_id"].removeprefix("campus_")
        photos.add(photo)
        if photo not in PHOTOS:
            local_asset(out, photo, GEN / entry["file"], entry["sha256"])
        else:
            validate(GEN / entry["file"], entry["sha256"])

    def quality(steps):
        return {r["sample_id"]: r["png_sha256"] for r in table(gpu / f"fixed{steps}_quality.csv")}

    images = {1: (gpu / "fixed1", quality(1)), 4: (GEN / "scflow", quality(4))}
    cases = {}
    for line in (gpu / "flow.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        key = item["sample_id"]
        steps = 4 if item["error"] > gate else 1
        if (steps != item["selected"] or steps != item["shared_nfe"]
                or not item["exact_restart"] or not item["exact_selected"]
                or item["selected_sha"] != item["four_sha" if steps == 4 else "one_sha"]):
            raise ValueError(f"Inconsistent adaptive decision for {key}")
        for n, (folder, digests) in images.items():
            src = folder / "images" / item["style"] / (item["content_id"] + ".png")
            local_asset(out, f"{key}_n{n}", src, digests[key])
        cases[key] = {"error": item["error"], "selected": steps}

    weights = read_json(GEN / "scflow/model.json")["style_weights"]
    expected = {f"campus_{p}_{s}" for p in photos for s in weights}
    if set(cases) != expected or len(cases) != 72:
        raise ValueError("Incomplete 24 × 3 adaptive study")
    results = read_json(ADAPTIVE / "结果表" / "flow.json")
    stats = {}
    for group in ("campus", "weighted"):
        row = results[group]
        stats[group] = {key: row[key] for key in ("take1", "take4", "total", "n")}
        stats[group].update({key: row["ms"][key] for key in ("fixed4", "shared")})
    if sum(c["selected"] for c in cases.values()) != stats["campus"]["total"]:
        raise ValueError("Adaptive calls do not match the GPU summary")
    settings = plan["common_controls"]
    model = dict(seed=settings["seed"], ode_method="euler", style_fusion="weighted",
                 style_temperature=settings["style_temperature"], decoder_sampler="ddim",
                 ddim_steps=settings["ddim_schedule_steps"], cfg_scale=settings["guidance"])
    return dict(gate=gate, photos=sorted(photos), cases=cases, stats=stats, weights=weights, model=model)


def build_joint(out, adaptive):
    sys.path.insert(0, str(LAB / "joint"))
    try:
        from verify import load_batch
        from offline_table import offline_report
        config, cases, groups = load_batch(JOINT)
    finally:
        sys.path.pop(0)
    if set(cases) != set(adaptive["cases"]):
        raise ValueError("Joint study and previous study cover different pairs")
    report = offline_report(table(JOINT / "analysis.csv"), groups, config["pilot"], adaptive)
    if config["weights"] != read_json(GEN / "scflow/model.json")["weights_sha256"]:
        raise ValueError("Different weights from the campus benchmark")
    mask_pack = read_json(JOINT / "masks.json")
    if mask_pack["policy"] != config["code"]["policy.py"]:
        raise ValueError("Contour algorithm differs from the recorded study")
    masks = {}
    for key, rows in groups.items():
        photo = rows[0]["photo"]
        item = mask_pack["masks"][photo]
        pixels = base64.b64decode(item["pixels"], validate=True)
        if (len(pixels) != 96*96 or abs(sum(pixels)/(96*96*255) - item["mean_mask"]) > 1e-6
                or any(item[k] != cases[key][k] for k in ("structure", "mean_mask"))):
            raise ValueError(f"Contour mismatch for {photo}")
        masks[photo] = item["pixels"]
        for row in rows:
            if row["arm"] == "joint":
                continue  # load_batch verified byte identity with the selected fixed arm.
            suffix = "plain" if row["arm"] == "plain" else "j" + str(row["steps"])
            source = JOINT / "images" / (row["sid"] + ".png")
            local_asset(out, f"{key}_{suffix}", source, row["sha256"])
    return dict(cases=cases, masks=masks, model=config["model"], pilot=config["pilot"], source=JOINT.name,
                report=report,
                cuts=config["calibration"]["cuts"], calibration=config["calibration"],
                run_signature=config["run_signature"])


def build(out):
    for folder in ("media", "campus", "samples"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    stamps = read_json(GRID / "fingerprints.json")
    refs = {}
    for entry in read_json(GEN / "reference_provenance.json")["references"]:
        style = entry["style"]
        group = refs.setdefault(style, [])
        key = f"{style}_{len(group)}"
        local_asset(out, key, GEN / entry["file"], stamps[style][len(group)])
        group.append({"key": key, "artist": entry["artist"].replace("-", " ").title(),
                      "file": entry["benchmark_relative_path"]})
    for photo in PHOTOS:
        local_asset(out, photo, GEN / "inputs" / f"campus_{photo}.jpg", stamps[photo])

    grid = {}
    for row in table(GRID / "grid_details.csv"):
        key = row["sid"]
        local_asset(out, key, GRID / "images" / f"{key}.png", row["sha256"])
        grid[key] = {k: float(row[k]) for k in ("f1", "ssim", "dino", "lpips")}
        grid[key]["steps"] = int(row["ddim_per_direction"])
    expected = {f"{p}_{s}_r{r}_a{a}" for p in PHOTOS for s in refs for r in range(3, 8) for a in range(0, 9, 2)}
    if set(grid) != expected or len(grid) != 450:
        raise ValueError("The parameter experiment does not cover 6 × 3 × 25 combinations")

    scenes = {}
    for row in table(REPORT / "campus_inputs.csv"):
        photo = row["id"]
        scenes[photo] = row["scene"]
        src = CAMPUS / "inputs" / row["file"]
        validate(src, row["sha256"])
        shutil.copyfile(src, out / "campus" / f"{photo}.jpg")
    gallery = {}
    run = read_json(CAMPUS / "run.json")
    if run["simulated"] or any(item["status"] != "ok" for item in run["samples"]):
        raise ValueError("Expected completed SCFlow campus run")
    for row in table(CAMPUS / "samples.csv"):
        key = row["sample_id"]
        shutil.copyfile(CAMPUS / "images" / f"{key}.png", out / "campus" / f"{key}.png")
        gallery[key] = {"dino": float(row["dinov2_vits14_cosine"]), "lpips": float(row["lpips_alex"])}
    if set(gallery) != {f"csu_{p}_{s.lower()}" for p in scenes for s in STYLES} or len(gallery) != 240:
        raise ValueError("Incomplete campus gallery")

    benchmark = {}
    for row in table(REPORT / "comparison.csv"):
        if row["method"] not in METHODS:
            continue
        name = METHODS[row["method"]]
        benchmark[name] = {k: float(row[k]) for k in ("artfid", "style_fid", "lpips_alex", "dinov2_vits14_cosine",
                                                       "style_top1_accuracy", "refs", "nfe", "count")}
        for style in STYLES:
            file = f"{name}_{style}.png"
            shutil.copyfile(RESULTS / "sample" / file, out / "samples" / file)
    shutil.copyfile(RESULTS / "sample" / "content.jpg", out / "samples" / "content.jpg")
    config = run["config"]
    model = {k: config[k] for k in ("seed", "num_steps", "image_size")}
    model.update({k: value for k, value in config["scflow"].items()
                  if k not in ("config", "ckpt", "unclip_ckpt", "stage_offload", "sdedit_strength", "ortho_style_alpha")})
    data = dict(photos=PHOTOS, styles=STYLES, refs=refs, grid=grid, scenes=scenes,
                gallery=gallery, benchmark=benchmark, model=model, adaptive=build_adaptive(out))
    data["joint"] = build_joint(out, data["adaptive"])
    (out / "data.js").write_text("const DATA = " + json.dumps(data, ensure_ascii=False) + ";\n", encoding="utf-8")


def package(out):
    archive = out.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as bundle:
        for path in sorted(out.rglob("*")):
            if path.is_file() and ((path.parent == out and path.name in UI_FILES)
                                   or path.suffix in {".html", ".js", ".css", ".svg", ".png", ".jpg"}):
                compressed = path.suffix in {".png", ".jpg"}
                bundle.write(path, path.relative_to(out.parent),
                             compress_type=zipfile.ZIP_STORED if compressed else zipfile.ZIP_DEFLATED)
    print(archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ui-only", action="store_true", help="Update the interface of an existing build")
    parser.add_argument("--archive", action="store_true", help="Also make a portable ZIP next to the output directory")
    args = parser.parse_args()
    out = args.out.resolve()
    if not args.ui_only:
        required = (GRID / "fingerprints.json", RESULTS / "sample" / "content.jpg", CAMPUS / "run.json",
                    GEN / "plan.json", ADAPTIVE / "protocol.json", JOINT / "analysis.csv")
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            parser.error("缺少完整构建所需的课程档案，请按 web/README.md 补齐以下文件及配套图片。\n"
                         + "\n".join(missing)
                         + "\n已有完整工作台可运行 python web/serve.py --root <解压后的目录> --open。")
        build(out)
    if not (out / "data.js").is_file():
        parser.error("--ui-only 需要含 data.js 的现有工作台。请用 --out 指向完整解压目录，或按 web/README.md 完整构建。")
    for name in UI_FILES:
        if name == LAUNCHER:
            with (out / name).open("w", encoding="ascii", newline="\r\n") as batch:
                batch.write((HERE / name).read_text(encoding="ascii"))
        else:
            shutil.copyfile(HERE / name, out / name)
    print(out / "index.html")
    if args.archive:
        package(out)


if __name__ == "__main__":
    main()
