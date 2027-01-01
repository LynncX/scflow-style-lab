"""Exploratory extensions built on top of the frozen joint/policy.py module.

Kept separate from joint/policy.py so the frozen calibration SHA-256 hash in
joint/frozen/config0.json remains untouched and verifiable.
"""

from __future__ import annotations

import math
import numpy as np

from policy import allocate


def allocate_inverted(row, calibration):
    """Inverted step routing (5 - K) from Round-2 offline holdout analysis.

    Allocates more Flow steps to lower-difficulty (less structurally dense)
    inputs where stronger stylization incurs smaller edge-F1 trade-offs.
    """
    base = allocate(row, calibration)
    return {
        "features": base["features"],
        "score": base["score"],
        "standard_steps": base["steps"],
        "steps": 5 - base["steps"],
        "strategy": "inverted_5_minus_k",
    }


def sharpen_mask(mask, gamma: float = 1.5) -> np.ndarray:
    """Apply power-law sharpening M^gamma to focus protection on strong contours.

    When gamma == 1.0, returns a float32 copy clipped to [0, 1] without distortion.
    """
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not math.isfinite(gamma) or not 0.5 <= float(gamma) <= 3.0:
        raise ValueError("mask_gamma must be finite and within [0.5, 3.0]")
    arr = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)
    g = float(gamma)
    if g == 1.0:
        return arr
    return np.power(arr, g, dtype=np.float32)


def adaptive_alpha(distance: float, base: float = 0.35, slope: float = 0.35,
                   lo: float = 0.40, hi: float = 0.65) -> float:
    """Distance-adaptive orthogonal residual strength: clip(base + slope * d, lo, hi)."""
    if isinstance(distance, bool) or not isinstance(distance, (int, float)) or not math.isfinite(distance):
        raise ValueError("distance must be a finite number")
    if lo > hi:
        raise ValueError("lo must not exceed hi")
    return float(min(hi, max(lo, base + slope * float(distance))))
