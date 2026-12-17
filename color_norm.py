"""Gray-world color normalization to reduce ambient lighting color casts."""

from __future__ import annotations

import numpy as np


def gray_world_normalize(
    image_rgb: np.ndarray,
    mask: np.ndarray | None = None,
    eps: float = 1e-6,
    max_gain: float = 2.5,
    strength: float = 0.45,
) -> np.ndarray:
    """Apply damped Gray-World white balance to an RGB uint8 image.

    Full gray-world balancing on close-up mucosal photos (tongue, conjunctiva)
    can wash out diagnostic pink/redness because mucosa dominates the frame.
    Blending with ``strength < 1.0`` removes harsh lighting casts while
    preserving natural tissue erythema.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got shape {image_rgb.shape}")

    img = image_rgb.astype(np.float32)

    if mask is not None:
        valid = mask.astype(bool)
        if valid.sum() > 20:
            channel_means = img[valid].mean(axis=0)
        else:
            channel_means = img.mean(axis=(0, 1))
    else:
        channel_means = img.mean(axis=(0, 1))

    gray_mean = float(channel_means.mean())
    raw_gains = gray_mean / (channel_means + eps)
    raw_gains = np.clip(raw_gains, 1.0 / max_gain, max_gain)
    gains = 1.0 + strength * (raw_gains - 1.0)

    balanced = img * gains[None, None, :]
    return np.clip(balanced, 0, 255).astype(np.uint8)
