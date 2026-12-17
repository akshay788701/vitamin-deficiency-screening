"""Image quality gate for blur, brightness, resolution, and region-specific body-part plausibility."""

from __future__ import annotations

from dataclasses import dataclass, field
import cv2
import numpy as np

SUPPORTED_REGIONS = ("eye_conjunctiva", "tongue", "nails", "skin")


@dataclass
class QualityCheckResult:
    """Outcome of pre-inference image quality checks."""

    passed: bool
    message: str
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


def check_image_quality(
    image_rgb: np.ndarray,
    region: str = "eye_conjunctiva",
    min_laplacian_var: float = 35.0,
    min_brightness: float = 45.0,
    max_brightness: float = 245.0,
    min_resolution: int = 120,
    min_tissue_ratio: float = 0.03,
) -> QualityCheckResult:
    """Validate photo quality before running the screening model.

    Checks resolution, Laplacian sharpness (blur), illumination/glare, detail
    variance, and anatomical color-space plausibility for eye, tongue, nails, or skin.
    """
    if image_rgb is None or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        return QualityCheckResult(
            passed=False,
            message="Retake the photo: invalid image format.",
            reasons=["invalid_image"],
        )

    h, w, _ = image_rgb.shape
    reasons: list[str] = []

    if min(h, w) < min_resolution:
        reasons.append(
            f"Image resolution is too low ({w}x{h}px; need at least {min_resolution}px)."
        )

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if lap_var < min_laplacian_var:
        reasons.append(
            f"Image is blurry (sharpness score {lap_var:.1f} < {min_laplacian_var:.1f})."
        )

    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    mean_v = float(hsv[:, :, 2].mean())
    clipped_white_ratio = float((gray >= 250).mean())

    if mean_v < min_brightness:
        reasons.append(
            f"Lighting is too dark (brightness {mean_v:.1f} < {min_brightness:.1f})."
        )
    elif mean_v > max_brightness or clipped_white_ratio > 0.38:
        reasons.append(
            f"Image is overexposed or has heavy glare (brightness {mean_v:.1f})."
        )

    color_std = float(image_rgb.std())
    if color_std < 8.0:
        reasons.append("Image lacks visual detail (camera may be covered).")

    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    if region in {"eye_conjunctiva", "tongue"}:
        # Mucosa / skin warm-pink-red band
        tissue_mask = ((h_ch <= 28) | (h_ch >= 145)) & (s_ch >= 18) & (v_ch >= 35)
        target_label = (
            "lower eyelid / conjunctiva" if region == "eye_conjunctiva" else "tongue"
        )
    elif region == "nails":
        # Nail plate + surrounding finger skin (warm tones + pale keratin bed)
        warm_skin = ((h_ch <= 30) | (h_ch >= 145)) & (s_ch >= 12) & (v_ch >= 35)
        nail_plate = (s_ch <= 65) & (v_ch >= 115) & (v_ch <= 245)
        tissue_mask = warm_skin | nail_plate
        target_label = "fingernails"
    else:
        # Skin across Fitzpatrick I-VI (warm/tan/brown hues in YCrCb & HSV)
        ycrcb = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2YCrCb)
        cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
        tissue_mask = (cr >= 128) & (cr <= 185) & (cb >= 75) & (cb <= 135)
        target_label = "skin"

    tissue_ratio = float(tissue_mask.mean())
    if region in SUPPORTED_REGIONS and tissue_ratio < min_tissue_ratio:
        reasons.append(f"Target body part ({target_label}) not clearly detected.")

    metrics = {
        "width": float(w),
        "height": float(h),
        "laplacian_var": round(lap_var, 2),
        "mean_brightness": round(mean_v, 2),
        "clipped_white_ratio": round(clipped_white_ratio, 4),
        "tissue_color_ratio": round(tissue_ratio, 4),
        "color_std": round(color_std, 2),
    }

    if reasons:
        return QualityCheckResult(
            passed=False,
            message="Retake the photo. " + " ".join(reasons),
            reasons=reasons,
            metrics=metrics,
        )

    return QualityCheckResult(
        passed=True,
        message="Image quality check passed.",
        reasons=[],
        metrics=metrics,
    )
