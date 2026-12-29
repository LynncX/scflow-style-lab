"""Manifest input contract shared by the runner, preflight and evaluation."""
import math
from pathlib import Path

from backends.style_fusion import style_fusion_settings, style_reference_paths


def use_manifest_fusion(sample, cfg):
    """Separate explicit manifest weights from CLIP-derived weights."""
    options = cfg.get("scflow", {})
    if "style_fusion" in options:
        if "fusion" in options or "style_weights" in sample:
            raise ValueError("Do not mix scflow.style_fusion with scflow.fusion or style_weights")
        return False
    return "fusion" in options or "style_weights" in sample or "style_path" not in sample


def input_fields(sample, cfg):
    """Validate references and return just the fields consumed by inference."""
    single = ("content_path", "style_path")
    if cfg.get("method", cfg["backend"]) != "scflow":
        if "style_paths" in sample or "style_weights" in sample:
            raise ValueError("Multi-reference inputs are only supported by SCFlow")
        return single
    if use_manifest_fusion(sample, cfg):
        style_references(sample, cfg)
        return ("content_path", "style_paths") if "style_paths" in sample else single
    mode, _ = style_fusion_settings(cfg)
    if "style_path" not in sample:
        raise ValueError("scflow.style_fusion requires style_path")
    refs = style_reference_paths(sample, mode)
    return (*single, "style_paths") if len(refs) > 1 else single


def input_paths(sample, key):
    value = sample.get(key)
    paths = value if key == "style_paths" else [value]
    if not isinstance(paths, list) or not paths or any(
        not isinstance(path, str) or not path.strip() for path in paths
    ):
        raise ValueError(f"Invalid {key}: expected nonempty image path(s)")
    return paths


def style_references(sample, cfg):
    key = "style_paths" if "style_paths" in sample else "style_path"
    paths = input_paths(sample, key)
    mode = cfg.get("scflow", {}).get("fusion", "mean")
    if mode not in ("mean", "weighted"):
        raise ValueError("scflow.fusion must be mean or weighted")
    if key == "style_paths" and "style_path" in sample:
        raise ValueError("Use either style_path or style_paths, not both")
    if "style_weights" in sample or (mode == "weighted" and key == "style_paths"):
        if key != "style_paths":
            raise ValueError("style_weights requires style_paths")
        weights = sample.get("style_weights")
        if not isinstance(weights, list) or len(weights) != len(paths) or any(
            type(w) not in (int, float) or w < 0 or (type(w) is float and not math.isfinite(w))
            for w in weights
        ) or not max(weights):
            raise ValueError("style_weights must match style_paths and be finite, nonnegative with positive total")
        if mode == "weighted":
            scale = max(weights)
            scaled = [w / scale for w in weights]
            total = sum(scaled)
            return paths, [w / total for w in scaled]
    return paths, [1 / len(paths)] * len(paths)


def integration_options(cfg):
    steps = cfg.get("num_steps", 1)
    if type(steps) is not int or steps < 1:
        raise ValueError("num_steps must be a positive integer")
    options = cfg.get("scflow", {})
    mode = options.get("integration", "fixed")
    if mode == "fixed":
        return steps, None
    if mode != "adaptive" or steps != 1:
        raise ValueError("Use fixed integration or adaptive integration with num_steps=1")
    threshold = options.get("adaptive_threshold")
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError("adaptive integration requires a finite nonnegative scflow.adaptive_threshold")
    return steps, threshold


def resolve_sample_inputs(sample, cfg, data_root):
    """Resolve paths in place and return the files to fingerprint or preflight."""
    files = set()
    for key in input_fields(sample, cfg):
        paths = [str(data_root / path) for path in input_paths(sample, key)]
        for path in paths:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        if key == "style_paths" and len({Path(p).resolve() for p in paths}) != len(paths):
            raise ValueError(f"{sample['sample_id']}: style_paths must resolve to distinct references")
        sample[key] = paths if key == "style_paths" else paths[0]
        files.update(paths)
    return files
