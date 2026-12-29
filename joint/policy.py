"""Content- and pair-dependent cost allocation; no image labels or output quality inputs."""
import numpy as np
from PIL import Image, ImageFilter, ImageOps

PILOT = ("02", "04", "26", "30", "36", "38")
NAMES = ("structure", "distance", "gap")
WEIGHTS = (.4, .3, .3)


def structure(image):
    """Persistent contours across two scales, in the same center crop as the VAE."""
    gray = ImageOps.fit(ImageOps.exif_transpose(image).convert("L"), (768, 768),
                        method=Image.Resampling.LANCZOS)
    def gradient(radius):
        y = np.asarray(gray.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32)/255.
        return np.hypot(*np.gradient(y))

    fine = gradient(1.)
    broad = gradient(3.)
    # Geometric mean dampens foliage noise that only appears at the finer scale.
    coherence = np.sqrt(fine * broad)
    detail = float(np.log1p(coherence*32).mean())
    # Use max and mean pooling so a thin mast/rail is not lost in an 8x8 cell.
    patches = coherence.reshape(96, 8, 96, 8)
    pooled = .65 * patches.max(axis=(1,3)) + .35 * patches.mean(axis=(1,3))
    mask = np.clip((pooled-.008) / .085, 0, 1)
    smooth = Image.fromarray(np.rint(mask*255).astype("uint8")).filter(ImageFilter.GaussianBlur(.7))
    return detail, np.asarray(smooth,dtype=np.float32)/255.


def _score(raw, calibration):
    raw = np.asarray(raw, dtype=float)
    if raw.shape[-1] != 3 or not np.isfinite(raw).all():
        raise ValueError("Expected three finite difficulty signals")
    lo, hi = np.asarray(calibration["bounds"])
    norm = np.clip((raw-lo)/(hi-lo), 0., 1.)
    return norm, (norm*np.asarray(WEIGHTS)).sum(axis=-1)


def calibrate(rows):
    """Freeze scales and quantile cutoffs using only unlabeled pilot inputs."""
    rows = np.asarray(rows, dtype=float)
    if rows.ndim != 2 or rows.shape[1]!=3 or len(rows)<4:
        raise ValueError("Calibration needs at least four triples")
    bounds = np.quantile(rows,[.05,.95],axis=0)
    if not np.isfinite(bounds).all() or (bounds[1]<=bounds[0]).any():
        raise ValueError("Degenerate calibration range")
    result = {"bounds":bounds.tolist(), "weights":dict(zip(NAMES,WEIGHTS)), "count":len(rows)}
    _, scores = _score(rows, result)
    result["cuts"] = np.quantile(scores,[.25,.5,.75]).tolist()
    if min(np.diff(result["cuts"]))<=0:
        raise ValueError("Non-distinct cost cutoffs")
    return result


def allocate(row, calibration):
    values, score = _score(row, calibration)
    steps = 1 + sum(float(score)>cut for cut in calibration["cuts"])
    return dict(features=dict(zip(NAMES,values.tolist())),score=float(score),steps=steps)


def integrate(x, v0, velocity, steps):
    """Uniform Euler. Probe v0 is already available; pay only for the remaining calls."""
    if steps not in (1,2,3,4):
        raise ValueError("Flow budget must be between one and four")
    y = x+v0/steps
    for i in range(1,steps):
        y = y+velocity(i/steps,y)/steps
    return y


def direction_steps(detail):
    """Sparse scenes have fewer landmarks. Limit noise to preserve isolated subjects."""
    if not 0 <= detail <= 1:
        raise ValueError("Expected normalized structural complexity")
    return 8 + round(4*detail)


def blend_strength(detail):
    # Scarce contours need stronger local protection. Avoid freezing dense textures.
    return .44-.10*detail


def mask_at(mask, index, total, strength):
    # index counts down towards zero. Protect geometry early, leave final brush strokes free.
    return mask*(strength*(.22 + .78*index/max(1,total-1)))


def apply_anchor(latent, history, index, coefficient):
    if not 0 <= index < len(history)-1:
        raise IndexError(index)
    return latent + (history[index]-latent)*coefficient
