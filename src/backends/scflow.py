import math
import os
import sys
import time
from pathlib import Path

from experiment_inputs import integration_options, style_references, use_manifest_fusion

from .base import Backend, BackendResult
from .style_fusion import (
    DEFAULT_CONTENT_WEIGHT,
    VALID_ENDPOINT_POOLS,
    apply_ortho_style_residual,
    fuse_style_features,
    pool_endpoints,
    style_fusion_settings,
    style_reference_paths,
)


def _parse_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value: {value!r}")


def fuse_styles(paths, weights, encode):
    if len(paths) == 1:
        return encode(paths[0])
    return sum(encode(path).float() * weight for path, weight in zip(paths, weights))


def endpoint_gap(pred):
    a, b = pred[..., :768].float(), pred[..., 768:].float()
    return (a - b).square().mean().sqrt().item()


def integrate(module, x, steps, threshold, ode_method="euler"):
    """Count all vector-field evaluations, including solver stages and any retry."""
    nfe = 0

    def count(*_):
        nonlocal nfe
        nfe += 1

    original_steps = module.val_step_num
    hook = module.model.register_forward_hook(count)
    try:
        module.val_step_num = steps
        pred = module.predict_forward(x, ode_method=ode_method)
        gap = None
        if threshold is not None:
            gap = endpoint_gap(pred)
            if not math.isfinite(gap):
                raise ValueError("Non-finite one-step SCFlow endpoint gap")
            if gap > threshold:
                module.val_step_num = 4
                pred = module.predict_forward(x, ode_method=ode_method)
        selected_steps = module.val_step_num
    finally:
        hook.remove()
        module.val_step_num = original_steps
    return pred, nfe, {
        "integration": "fixed" if threshold is None else "adaptive",
        "one_step_endpoint_rmse": gap,
        "adaptive_threshold": threshold,
        "fallback": selected_steps != steps,
        "selected_steps": selected_steps,
    }


class CLIPEncoder:
    def __init__(self, device):
        import clip

        self.device = device
        cache_root = os.environ.get("XDG_CACHE_HOME")
        download_root = str(Path(cache_root) / "clip") if cache_root else None
        self.model, self.preprocess = clip.load("ViT-L/14", device=str(device), download_root=download_root)
        self.model.eval()

    def encode_image(self, image_path):
        import torch
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        x = self.preprocess(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self.model.encode_image(x)


class SCFlowBackend(Backend):
    def __init__(self, project_root: Path):
        self.project_root = project_root.resolve()
        self.pkg_root = self.project_root / "third_party" / "scflow_pkg"
        self._loaded = None

    def _prepare_unclip_config(self) -> Path:
        config_dir = self.pkg_root / "configs"
        config_dir.mkdir(exist_ok=True)
        for name in ("v2-1-stable-unclip-l-inference.yaml", "ViT-L-14_stats.th"):
            (config_dir / name).write_bytes((self.pkg_root / name).read_bytes())
        return self.pkg_root

    def _parse_decode_settings(self, cfg: dict) -> dict:
        sc = cfg.get("scflow", {})
        ode_method = str(sc.get("ode_method", "euler")).strip().lower()
        endpoint_pool = str(sc.get("endpoint_pool", "mean")).strip().lower()
        if endpoint_pool not in VALID_ENDPOINT_POOLS:
            raise ValueError(f"scflow.endpoint_pool must be one of {VALID_ENDPOINT_POOLS}, got {endpoint_pool!r}")
        sampler_type = str(sc.get("decoder_sampler", "ddim")).strip().lower()
        if sampler_type not in ("ddim", "dpm_solver"):
            raise ValueError(f"scflow.decoder_sampler must be 'ddim' or 'dpm_solver', got {sampler_type!r}")
        ddim_steps = int(sc.get("ddim_steps", 40))
        cfg_scale = float(sc.get("cfg_scale", 10.0))
        prompt = "detailed, high-quality, 4k" if sc.get("prompt") is None else str(sc.get("prompt"))
        negative_prompt = "" if sc.get("negative_prompt") is None else str(sc.get("negative_prompt"))
        sdedit_strength = float(sc.get("sdedit_strength", 1.0))
        if not (0.0 < sdedit_strength <= 1.0):
            raise ValueError(f"scflow.sdedit_strength must be in (0, 1], got {sdedit_strength}")
        ortho_style_alpha = float(sc.get("ortho_style_alpha", 0.0))
        use_ddim_inv = _parse_bool(sc.get("use_ddim_inv"), False)
        cfg_rescale = float(sc.get("cfg_rescale", 0.0))
        cfg_schedule = str(sc.get("cfg_schedule", "constant"))
        stage_offload = _parse_bool(sc.get("stage_offload"), True)
        raw_size = cfg.get("image_size", sc.get("image_size"))
        output_size = int(raw_size) if raw_size is not None else None
        return {
            "ode_method": ode_method,
            "endpoint_pool": endpoint_pool,
            "sampler_type": sampler_type,
            "ddim_steps": ddim_steps,
            "cfg_scale": cfg_scale,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "sdedit_strength": sdedit_strength,
            "ortho_style_alpha": ortho_style_alpha,
            "use_ddim_inv": use_ddim_inv,
            "cfg_rescale": cfg_rescale,
            "cfg_schedule": cfg_schedule,
            "stage_offload": stage_offload,
            "output_size": output_size,
        }

    def infer(self, sample: dict, cfg: dict, out_dir: str) -> BackendResult:
        # The bundled Stable Diffusion modules also use absolute ldm imports.
        original_path = sys.path[:]
        sys.path[:0] = [str(self.pkg_root), str(self.pkg_root / "scflow")]
        try:
            return self._infer(sample, cfg, out_dir)
        except Exception:
            self._loaded = None
            raise
        finally:
            sys.path[:] = original_path

    def _infer(self, sample: dict, cfg: dict, out_dir: str) -> BackendResult:
        import torch
        from omegaconf import OmegaConf

        from scflow.trainer_module import TrainerModuleSCFlow

        sc = cfg["scflow"]
        manifest_fusion = use_manifest_fusion(sample, cfg)
        if manifest_fusion:
            # Explicit manifest weights and CLIP similarity weights are distinct policies.
            style_paths, weights = style_references(sample, cfg)
            fusion_mode, temperature = sc.get("fusion", "mean"), None
        else:
            fusion_mode, temperature = style_fusion_settings(cfg)
            style_paths = style_reference_paths(sample, fusion_mode)
            weights = [1.0]
        content_weight = float(sc.get("style_content_weight", DEFAULT_CONTENT_WEIGHT))
        norm_preserve = not manifest_fusion and _parse_bool(sc.get("style_norm_preserve"), False)
        decode_cfg = self._parse_decode_settings(cfg)
        ckpt = self.project_root / sc["ckpt"]
        unclip = self.project_root / sc["unclip_ckpt"]
        for label, path in [("checkpoint", ckpt), ("unclip", unclip)]:
            if not path.exists():
                raise FileNotFoundError(f"Missing {label}: {path}")

        device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available() else torch.device("cpu")
        )
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        seed = cfg.get("seed")
        if seed is not None:
            seed = int(seed)
            torch.manual_seed(seed)

        config_path = self.project_root / sc.get(
            "config", "third_party/scflow_pkg/inference.yaml"
        )
        steps, threshold = integration_options(cfg)
        save_images = bool(cfg.get("save_images", True))
        model_key = (config_path, ckpt, unclip, steps, save_images)
        model_load_ms = 0.0
        if self._loaded is None or self._loaded[0] != model_key:
            self._loaded = None
            started = time.perf_counter()
            infer_cfg = OmegaConf.load(config_path)
            config_dir = self._prepare_unclip_config()
            cwd = os.getcwd()
            os.chdir(config_dir)
            try:
                module = TrainerModuleSCFlow(
                    fm_cfg=infer_cfg.model.fm,
                    test_vis=save_images,
                    unclip_ckpt=str(unclip),
                    val_step_num=steps,
                    n_intermediates=0,
                    reverse_inference=False,
                )
                ckpt_obj = torch.load(str(ckpt), map_location="cpu", mmap=True)
                module.load_state_dict(ckpt_obj["state_dict"], strict=False)
                del ckpt_obj
            finally:
                os.chdir(cwd)
            module.eval()
            self._loaded = (model_key, module)
            model_load_ms = (time.perf_counter() - started) * 1000
        else:
            _, module = self._loaded

        module.model.to(device)

        encoder = CLIPEncoder(device)
        content_path = self.project_root / sample["content_path"]
        c = encoder.encode_image(content_path).to(device=device, dtype=module.dtype)
        reference_features = {path: encoder.encode_image(self.project_root / path) for path in style_paths}
        del encoder

        fusion_ms = 0.0
        if len(style_paths) == 1:
            s = reference_features[style_paths[0]]
        else:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            fusion_start = time.perf_counter()
            if manifest_fusion:
                s = fuse_styles(style_paths, weights, reference_features.__getitem__)
            else:
                s, reference_weights = fuse_style_features(
                    torch.cat(list(reference_features.values())),
                    fusion_mode,
                    temperature,
                    content_feature=c,
                    content_weight=content_weight,
                    norm_preserve=norm_preserve,
                )
                weights = reference_weights.tolist()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            fusion_ms = (time.perf_counter() - fusion_start) * 1000
        s = s.to(device=device, dtype=module.dtype)
        x = torch.cat([c, s], dim=-1).unsqueeze(1)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.no_grad():
            pred, nfe, provenance = integrate(module, x, steps, threshold, ode_method=decode_cfg["ode_method"])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        feature_ms = (time.perf_counter() - start) * 1000

        p0, p1 = pred[:, :, :768], pred[:, :, 768:]
        pooled = pool_endpoints(p0, p1, mode=decode_cfg["endpoint_pool"])
        pooled = apply_ortho_style_residual(
            pooled, c.unsqueeze(1), s.unsqueeze(1), alpha=decode_cfg["ortho_style_alpha"]
        )
        emb_tensor = {
            "0": p0,
            "1": p1,
            "mean": pooled,
        }
        emb = {k: v.squeeze().detach().cpu().tolist() for k, v in emb_tensor.items()}

        image_path = None
        decode_ms = 0.0
        if save_images:
            image_path = str(Path(out_dir) / f"{sample['sample_id']}.png")
            if decode_cfg["stage_offload"]:
                module.model.cpu()
            if seed is not None:
                torch.manual_seed(seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(seed)
            decode_device = device if decode_cfg["stage_offload"] else None
            if decode_device is None and device.type == "cuda":
                module.unclip_model.to(device)
            start = time.perf_counter()
            module.get_sample_to_vis(
                emb_tensor["mean"],
                path=image_path,
                device=decode_device if decode_device is not None else device,
                output_size=decode_cfg["output_size"],
                ddim_steps=decode_cfg["ddim_steps"],
                scale=decode_cfg["cfg_scale"],
                prompt=decode_cfg["prompt"],
                negative_prompt=decode_cfg["negative_prompt"],
                sampler_type=decode_cfg["sampler_type"],
                content_image_path=str(content_path) if decode_cfg["sdedit_strength"] < 1.0 else None,
                sdedit_strength=decode_cfg["sdedit_strength"],
                use_ddim_inv=decode_cfg["use_ddim_inv"],
                cfg_rescale=decode_cfg["cfg_rescale"],
                cfg_schedule=decode_cfg["cfg_schedule"],
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            decode_ms = (time.perf_counter() - start) * 1000

        peak = None
        if device.type == "cuda":
            peak = torch.cuda.max_memory_allocated() / (1024 * 1024)

        return BackendResult(
            embeddings=emb,
            image_path=image_path,
            nfe=nfe,
            timing_ms={
                "model_load_ms": model_load_ms,
                "style_fusion_ms": fusion_ms,
                "feature_ms": feature_ms,
                "decode_ms": decode_ms,
            },
            peak_vram_mb=peak,
            provenance={
                **provenance,
                "fusion": fusion_mode,
                "style_weights": weights,
                "ode_method": decode_cfg["ode_method"],
                "endpoint_pool": decode_cfg["endpoint_pool"],
                "style_fusion": {
                    "mode": fusion_mode,
                    "references": style_paths,
                    "weights": weights,
                    "temperature": temperature if fusion_mode in ("weighted", "content_aware") else None,
                    "content_weight": content_weight if fusion_mode == "content_aware" else None,
                    "norm_preserve": norm_preserve,
                },
                "decoder": {
                    "sampler_type": decode_cfg["sampler_type"],
                    "ddim_steps": decode_cfg["ddim_steps"],
                    "cfg_scale": decode_cfg["cfg_scale"],
                    "prompt": decode_cfg["prompt"],
                    "negative_prompt": decode_cfg["negative_prompt"],
                    "sdedit_strength": decode_cfg["sdedit_strength"],
                    "ortho_style_alpha": decode_cfg["ortho_style_alpha"],
                    "use_ddim_inv": decode_cfg["use_ddim_inv"],
                },
            },
        )
