#!/usr/bin/env python3
"""Preflight compatibility & optimization unit tests for SCFlow (A5_Full_Ours)."""

import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import runner
from backends.scflow import SCFlowBackend
from backends.style_fusion import (
    apply_ortho_style_residual,
    fuse_style_features,
    pool_endpoints,
    style_fusion_settings,
)


def main() -> None:
    for rel in (
        "src/backends/base.py",
        "src/backends/scflow.py",
        "src/backends/style_fusion.py",
        "src/runner.py",
        "third_party/scflow_pkg/scflow/trainer_module.py",
        "third_party/scflow_pkg/scflow/ldm/models/diffusion/ddim.py",
        "third_party/scflow_pkg/scflow/ldm/models/diffusion/dpm_solver/sampler.py",
        "third_party/scflow_pkg/scflow/ldm/modules/diffusionmodules/model.py",
        "third_party/scflow_pkg/scflow/ldm/modules/encoders/modules.py",
    ):
        py_compile.compile(str(ROOT / rel), doraise=True)
    print("[ok] Compiled all 9 Python modules cleanly")

    backend = SCFlowBackend(ROOT)
    base_cfg = runner.load_config(ROOT / "configs" / "baseline_scflow.yaml")
    mode, temp = style_fusion_settings(base_cfg)
    assert mode == "single" and temp == 0.1
    base_dec = backend._parse_decode_settings(base_cfg)
    assert base_dec["ode_method"] == "euler"
    assert base_dec["endpoint_pool"] == "mean"
    assert base_dec["sampler_type"] == "ddim"
    assert base_dec["use_ddim_inv"] is False
    assert base_dec["ddim_steps"] == 40
    assert base_dec["cfg_scale"] == 10.0
    assert base_dec["sdedit_strength"] == 1.0
    assert base_dec["ortho_style_alpha"] == 0.0

    for name in ("scflow_optimized.yaml", "scflow_optimized_csu30.yaml"):
        opt_cfg = runner.load_config(ROOT / "configs" / name)
        m, t = style_fusion_settings(opt_cfg)
        assert m == "content_aware" and t == 0.05
        d = backend._parse_decode_settings(opt_cfg)
        assert d["ode_method"] == "midpoint"
        assert d["endpoint_pool"] == "slerp"
        assert d["sampler_type"] == "ddim"
        assert d["use_ddim_inv"] is True
        assert d["ddim_steps"] == 25
        assert d["cfg_scale"] == 6.2
        assert d["prompt"] == ""
        assert "photograph" in d["negative_prompt"]
        assert d["sdedit_strength"] == 0.60
        assert d["ortho_style_alpha"] == 0.40

    ablation_yamls = sorted((ROOT / "configs" / "ablation").glob("*.yaml"))
    assert len(ablation_yamls) == 7
    for yp in ablation_yamls:
        c = runner.load_config(yp)
        style_fusion_settings(c)
        backend._parse_decode_settings(c)
    print("[ok] Verified baseline, optimized, and all 7 ablation YAML configs")

    import torch

    r = torch.tensor([[10.0, 0.0, 0.0], [9.8, 1.98997, 0.0], [-5.0, 8.66025, 0.0]])
    c = torch.tensor([10.0, 0.0, 0.0])
    fused, w = fuse_style_features(r, "content_aware", 0.05, content_feature=c, content_weight=0.5, norm_preserve=True)
    assert float(w[2]) < 0.01
    assert abs(float(fused.norm()) - 10.0) < 1e-3

    p0 = torch.tensor([[[18.0, 0.0, 0.0]]])
    p1 = torch.tensor([[[0.0, 18.0, 0.0]]])
    mid = pool_endpoints(p0, p1, mode="slerp")
    assert abs(float(mid.norm()) - 18.0) < 1e-3

    s = torch.tensor([[[12.0, 16.0, 0.0]]])
    out = apply_ortho_style_residual(p0, p0, s, alpha=0.40)
    assert abs(float(out.norm()) - 18.0) < 1e-3
    assert float(out[0, 0, 1]) > 0.0
    print("[ok] Verified content_aware+norm_preserve, SLERP, and orthogonal style residual math")
    print("ALL_OPTIMIZATION_TESTS_PASSED")


if __name__ == "__main__":
    main()
