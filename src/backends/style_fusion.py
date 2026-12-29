"""Select ordered reference images, fuse their CLIP embeddings, and merge dual endpoints.

Preserves the exact 2-tuple contracts of `style_fusion_settings` and `fuse_style_features`
expected by `runner.py` and `tests/test_style_fusion.py`, while adding:
- `content_aware`: centroid-cosine + content-affinity softmax weighting (suppresses outliers)
- `norm_preserve`: optional L2 norm restoration to avoid convex-combination norm shrinkage
- `pool_endpoints`: mean | slerp | p0 | p1 dual-endpoint merging
- `apply_ortho_style_residual`: norm-preserving orthogonal style residual injection
"""

import math
from pathlib import Path


DEFAULT_TEMPERATURE = 0.1
DEFAULT_CONTENT_WEIGHT = 0.5
VALID_FUSION_MODES = ("single", "mean", "weighted", "content_aware")
VALID_ENDPOINT_POOLS = ("mean", "slerp", "p0", "p1")


def style_fusion_settings(cfg):
    if cfg.get("method", cfg.get("backend", "scflow")) != "scflow":
        return "single", DEFAULT_TEMPERATURE
    options = cfg.get("scflow", {})
    mode = options.get("style_fusion", "single")
    if mode not in VALID_FUSION_MODES:
        raise ValueError("scflow.style_fusion must be single, mean, weighted or content_aware")
    temperature = options.get("style_temperature", DEFAULT_TEMPERATURE)
    if mode in ("weighted", "content_aware"):
        check_temperature(temperature)
    return mode, temperature


def check_temperature(temperature):
    if (isinstance(temperature, bool) or not isinstance(temperature, (float, int))
            or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError("Style fusion temperature must be positive and finite")


def style_reference_paths(sample, mode):
    if mode == "single":
        return [sample["style_path"]]
    paths = sample.get("style_paths")
    if mode == "content_aware" and not paths:
        return [sample["style_path"]]
    sample_id = sample["sample_id"]
    if not isinstance(paths, list) or len(paths) != 3 or not all(isinstance(p, str) and p for p in paths):
        raise ValueError(f"{sample_id}: style_paths must contain exactly three reference paths")
    if Path(paths[0]) != Path(sample["style_path"]):
        raise ValueError(f"{sample_id}: first style_paths entry must match style_path")
    if len({Path(p) for p in paths}) != 3:
        raise ValueError(f"{sample_id}: style_paths must contain three distinct references")
    return paths


def fuse_style_features(
    references,
    mode,
    temperature=DEFAULT_TEMPERATURE,
    *,
    content_feature=None,
    content_weight=DEFAULT_CONTENT_WEIGHT,
    norm_preserve=False,
):
    """Return a [1, D] raw CLIP vector and weights in input order."""
    import torch
    from torch.nn.functional import cosine_similarity

    if mode not in ("mean", "weighted", "content_aware") or references.ndim != 2 or references.size(0) < 1:
        raise ValueError("Mean, weighted, and content_aware fusion require 2D reference feature rows")
    if mode in ("mean", "weighted") and references.size(0) != 3:
        raise ValueError("Mean and weighted fusion require three reference feature rows")
    features = references.float()
    if not torch.isfinite(features).all():
        raise ValueError("Reference features must be finite")
    if features.size(0) == 1:
        return features[:1], features.new_tensor([1.0])

    center = features.mean(dim=0, keepdim=True)
    if mode == "mean":
        weights = features.new_full((features.size(0),), 1.0 / features.size(0))
    else:
        check_temperature(temperature)
        similarities = cosine_similarity(features, center, dim=1)
        if mode == "content_aware" and content_feature is not None:
            c_vec = content_feature.float().reshape(1, -1)
            similarities = similarities + float(content_weight) * cosine_similarity(features, c_vec, dim=1)
        # Subtract the maximum before scaling so sharp temperatures remain stable.
        logits = (similarities - similarities.max()).double() / temperature
        weights = torch.softmax(logits, dim=0).to(features.dtype)

    fused = (features * weights[:, None]).sum(dim=0, keepdim=True)
    if norm_preserve:
        raw_norm = torch.linalg.vector_norm(fused, dim=1, keepdim=True).clamp_min(1e-8)
        ref_norms = torch.linalg.vector_norm(features, dim=1)
        target_norm = (weights * ref_norms).sum()
        fused = fused * (target_norm / raw_norm)
    return fused, weights


def pool_endpoints(p0, p1, mode: str = "mean"):
    """Merge dual SCFlow endpoint tensors [B, 1, D] using mean | slerp | p0 | p1."""
    import torch

    if mode == "p0":
        return p0
    if mode == "p1":
        return p1
    if mode == "mean":
        return 0.5 * (p0 + p1)
    if mode == "slerp":
        a, b = p0.float(), p1.float()
        n0 = torch.linalg.vector_norm(a, dim=-1, keepdim=True).clamp_min(1e-8)
        n1 = torch.linalg.vector_norm(b, dim=-1, keepdim=True).clamp_min(1e-8)
        u0, u1 = a / n0, b / n1
        cos_theta = (u0 * u1).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
        theta = torch.acos(cos_theta)
        sin_theta = torch.sin(theta)
        avg_norm = 0.5 * (n0 + n1)
        small = theta < 1e-4
        slerp_unit = (torch.sin(0.5 * theta) / sin_theta.clamp_min(1e-8)) * (u0 + u1)
        lin_unit = 0.5 * (u0 + u1)
        lin_unit = lin_unit / torch.linalg.vector_norm(lin_unit, dim=-1, keepdim=True).clamp_min(1e-8)
        unit = torch.where(small, lin_unit, slerp_unit)
        return (unit * avg_norm).to(p0.dtype)
    raise ValueError(f"Unsupported endpoint_pool: {mode}")


def apply_ortho_style_residual(pooled, content_feature, style_feature, alpha: float = 0.0):
    """Inject a norm-preserving orthogonal style residual onto pooled CLIP endpoint [B, 1, D]."""
    if float(alpha) == 0.0:
        return pooled
    import torch

    p = pooled.float()
    c = content_feature.float().reshape_as(p)
    s = style_feature.float().reshape_as(p)
    p_norm = torch.linalg.vector_norm(p, dim=-1, keepdim=True).clamp_min(1e-8)
    u_p = p / p_norm
    u_c = c / torch.linalg.vector_norm(c, dim=-1, keepdim=True).clamp_min(1e-8)
    u_s = s / torch.linalg.vector_norm(s, dim=-1, keepdim=True).clamp_min(1e-8)
    proj = (u_s * u_c).sum(dim=-1, keepdim=True)
    s_perp = u_s - proj * u_c
    s_perp = s_perp / torch.linalg.vector_norm(s_perp, dim=-1, keepdim=True).clamp_min(1e-8)
    u_out = u_p + float(alpha) * s_perp
    u_out = u_out / torch.linalg.vector_norm(u_out, dim=-1, keepdim=True).clamp_min(1e-8)
    return (u_out * p_norm).to(pooled.dtype)
