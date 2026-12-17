"""End-to-end inference pipeline for single-region and multi-region late-fusion screening."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import cv2
import numpy as np

from src.inference.doctor_mapper import (
    DISCLAIMER_TEXT,
    DoctorRecommendation,
    UserProfile,
    recommend_doctor,
)
from src.inference.thresholds import ScreeningDecision, interpret_predictions
from src.preprocessing.color_norm import gray_world_normalize
from src.preprocessing.quality_check import QualityCheckResult, check_image_quality
from src.preprocessing.segmentation import RegionSegmenter

ALL_CLASSES = ["iron", "b12", "folate", "zinc_biotin", "vitamin_a", "normal", "out_of_scope"]


@dataclass
class InferenceOutput:
    """Complete bundle returned by the inference pipeline for UI/API display."""

    quality: QualityCheckResult
    decision: ScreeningDecision | None
    doctor: DoctorRecommendation | None
    normalized_rgb: np.ndarray | None
    roi_crop_rgb: np.ndarray | None
    gradcam_overlay_rgb: np.ndarray | None
    used_demo_fallback: bool = False
    region: str = "eye_conjunctiva"
    disclaimer: str = DISCLAIMER_TEXT


class ScreeningPipeline:
    """Single-region inference wrapper for eye_conjunctiva, tongue, nails, or skin."""

    def __init__(
        self,
        region: str = "eye_conjunctiva",
        checkpoint_path: str | Path | None = None,
        calibration_path: str | Path | None = None,
        thresholds_path: str | Path | None = None,
        backbone_name: str = "mobilenetv2_100",
        image_size: int = 224,
        mc_passes: int = 15,
        device: str = "cpu",
    ) -> None:
        self.region = region
        self.image_size = image_size
        self.mc_passes = mc_passes
        self.device = device
        self.segmenter = RegionSegmenter(region=region, backend="heuristic_hsv")
        self.model = None
        self.scaler = None
        self.class_thresholds: dict[str, float] = {}
        self.classes = list(ALL_CLASSES)

        if thresholds_path and Path(thresholds_path).exists():
            with open(thresholds_path, "r", encoding="utf-8") as f:
                self.class_thresholds = json.load(f)

        if calibration_path and Path(calibration_path).exists():
            from src.models.calibration import TemperatureScaler

            with open(calibration_path, "r", encoding="utf-8") as f:
                self.scaler = TemperatureScaler.from_dict(json.load(f))

        if checkpoint_path and Path(checkpoint_path).exists():
            import torch
            from src.models.classifier import VitaminScreeningModel

            ckpt = torch.load(checkpoint_path, map_location=device)
            saved_backbone = ckpt.get("backbone", backbone_name)
            self.classes = ckpt.get("classes", ALL_CLASSES)
            self.model = VitaminScreeningModel(
                backbone_name=saved_backbone,
                num_classes=len(self.classes),
                pretrained=False,
            ).to(device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()

    def predict(
        self,
        image_rgb: np.ndarray,
        profile: UserProfile | None = None,
        bypass_quality_check: bool = False,
    ) -> InferenceOutput:
        """Run quality gate -> gray-world norm -> segmentation -> CNN + Grad-CAM -> doctor mapping."""
        quality = check_image_quality(image_rgb, region=self.region)
        if not quality.passed and not bypass_quality_check:
            return InferenceOutput(
                quality=quality,
                decision=None,
                doctor=None,
                normalized_rgb=None,
                roi_crop_rgb=None,
                gradcam_overlay_rgb=None,
                region=self.region,
            )

        norm_rgb = gray_world_normalize(image_rgb)
        seg = self.segmenter.segment(norm_rgb)
        roi_crop = seg.crop_rgb

        if self.model is not None:
            probs, stds, overlay = self._run_torch_model(roi_crop)
            demo_mode = False
        else:
            probs, stds, overlay = self._run_region_demo_fallback(roi_crop)
            demo_mode = True

        decision = interpret_predictions(
            probabilities=probs,
            uncertainties=stds,
            class_thresholds=self.class_thresholds,
        )
        effective_profile = profile or UserProfile(region=self.region)
        if not effective_profile.region:
            effective_profile.region = self.region
        doctor = recommend_doctor(decision, profile=effective_profile)

        return InferenceOutput(
            quality=quality,
            decision=decision,
            doctor=doctor,
            normalized_rgb=norm_rgb,
            roi_crop_rgb=roi_crop,
            gradcam_overlay_rgb=overlay,
            used_demo_fallback=demo_mode,
            region=self.region,
        )

    def _run_torch_model(
        self, roi_crop_rgb: np.ndarray
    ) -> tuple[dict[str, float], dict[str, float], np.ndarray]:
        import torch
        from src.models.calibration import mc_dropout_predict
        from src.models.gradcam import GradCAM, overlay_gradcam

        resized = cv2.resize(roi_crop_rgb, (self.image_size, self.image_size))
        arr = resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)

        mean_probs, std_probs, _ = mc_dropout_predict(
            self.model, tensor, scaler=self.scaler, n_passes=self.mc_passes
        )
        probs = {c: float(mean_probs[i]) for i, c in enumerate(self.classes)}
        stds = {c: float(std_probs[i]) for i, c in enumerate(self.classes)}

        def_indices = [
            i for i, c in enumerate(self.classes) if c not in {"normal", "out_of_scope"}
        ]
        target_idx = max(def_indices, key=lambda i: probs[self.classes[i]]) if def_indices else 0

        gradcam = GradCAM(self.model, self.model.get_gradcam_target_layer())
        try:
            cam_map = gradcam.generate(tensor, class_idx=target_idx)
        finally:
            gradcam.remove_hooks()

        overlay = overlay_gradcam(roi_crop_rgb, cam_map)
        return probs, stds, overlay

    def _run_region_demo_fallback(
        self, roi_crop_rgb: np.ndarray
    ) -> tuple[dict[str, float], dict[str, float], np.ndarray]:
        """Region-aware colorimetric heuristic used ONLY when no CNN checkpoint is loaded."""
        lab = cv2.cvtColor(roi_crop_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        a_ch = lab[:, :, 1]
        l_ch = lab[:, :, 0]
        mean_a = float(np.percentile(a_ch, 65))

        if self.region == "eye_conjunctiva":
            hsv_roi = cv2.cvtColor(roi_crop_rgb, cv2.COLOR_RGB2HSV)
            # Detect bright, low-saturation foamy/white scleral patches (Bitot's spot proxy)
            white_patch = ((hsv_roi[:, :, 2] >= 205) & (hsv_roi[:, :, 1] <= 38)).astype(np.float32)
            # Ignore tiny specular flash highlights by checking textured white area ratio
            white_ratio = float(white_patch.mean())
            vit_a_p = float(np.clip(1.0 / (1.0 + np.exp(-(white_ratio - 0.14) / 0.045)), 0.04, 0.90))
            iron_p = float(np.clip(1.0 / (1.0 + np.exp((mean_a - 140.0) / 4.5)), 0.05, 0.95))
            if vit_a_p >= 0.55 and iron_p < 0.55:
                norm_p = float(np.clip(1.0 - vit_a_p, 0.05, 0.95))
            else:
                norm_p = float(np.clip(1.0 - max(iron_p, vit_a_p), 0.05, 0.95))
            probs = {"iron": iron_p, "b12": 0.08, "folate": 0.06, "zinc_biotin": 0.04, "vitamin_a": vit_a_p, "normal": norm_p, "out_of_scope": 0.02}
            sal = np.maximum(white_patch * 0.85, (a_ch.max() - a_ch) / max(float(a_ch.max() - a_ch.min()), 1.0))
        elif self.region == "tongue":
            # Very high a* suggests beefy-red glossitis (B12/folate); low a* (<135) suggests pallor (iron)
            b12_p = float(np.clip(1.0 / (1.0 + np.exp(-(mean_a - 165.0) / 4.5)), 0.05, 0.92))
            iron_p = float(np.clip(1.0 / (1.0 + np.exp((mean_a - 135.0) / 4.0)), 0.05, 0.92))
            norm_p = float(np.clip(1.0 - max(b12_p, iron_p), 0.05, 0.95))
            probs = {"iron": iron_p, "b12": b12_p, "folate": round(b12_p * 0.75, 4), "zinc_biotin": 0.05, "normal": norm_p, "out_of_scope": 0.02}
            sal = np.abs(a_ch - np.median(a_ch)) / max(float(a_ch.std() * 2.5), 1.0)
        elif self.region == "nails":
            # Texture variance + low redness in nail bed
            lap_energy = float(cv2.Laplacian(l_ch.astype(np.uint8), cv2.CV_32F).var())
            zinc_p = float(np.clip(1.0 / (1.0 + np.exp(-(lap_energy - 220.0) / 45.0)), 0.05, 0.90))
            iron_p = float(np.clip(1.0 / (1.0 + np.exp((mean_a - 131.0) / 4.0)), 0.05, 0.90))
            norm_p = float(np.clip(1.0 - max(zinc_p, iron_p), 0.05, 0.95))
            probs = {"iron": iron_p, "b12": 0.06, "folate": 0.05, "zinc_biotin": zinc_p, "normal": norm_p, "out_of_scope": 0.02}
            sal = np.clip(np.abs(cv2.Laplacian(l_ch.astype(np.uint8), cv2.CV_32F)) / 25.0, 0.0, 1.0)
        else:
            # Skin: blotchy erythema / rash variance (zinc_biotin) vs uniform pallor (iron)
            patch_var = float(a_ch.std())
            blotch_ratio = float((a_ch > (np.median(a_ch) + 6.0)).mean())
            rash_score = patch_var * 0.6 + blotch_ratio * 35.0
            zinc_p = float(np.clip(1.0 / (1.0 + np.exp(-(rash_score - 8.5) / 2.2)), 0.05, 0.92))
            iron_p = float(np.clip(1.0 / (1.0 + np.exp((mean_a - 129.0) / 4.0)), 0.05, 0.85)) if zinc_p < 0.5 else 0.12
            norm_p = float(np.clip(1.0 - max(zinc_p, iron_p), 0.05, 0.95))
            probs = {"iron": iron_p, "b12": 0.05, "folate": 0.05, "zinc_biotin": zinc_p, "normal": norm_p, "out_of_scope": 0.02}
            sal = np.clip((a_ch - np.median(a_ch)) / max(float(patch_var * 2.0), 1.0), 0.0, 1.0)

        probs = {k: round(float(v), 4) for k, v in probs.items()}
        stds = {k: 0.06 for k in probs}
        heatmap_bgr = cv2.applyColorMap(
            np.uint8(np.clip(sal * 255.0, 0, 255)), cv2.COLORMAP_TURBO
        )
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        overlay = np.clip(
            0.58 * roi_crop_rgb.astype(np.float32) + 0.42 * heatmap_rgb.astype(np.float32),
            0,
            255,
        ).astype(np.uint8)
        return probs, stds, overlay


def fuse_region_outputs(
    region_outputs: dict[str, InferenceOutput],
    profile: UserProfile | None = None,
) -> tuple[ScreeningDecision, DoctorRecommendation]:
    """Late-fusion across whichever regions passed quality check (1 to 4 regions)."""
    valid = {
        reg: out
        for reg, out in region_outputs.items()
        if out.quality.passed and out.decision is not None
    }
    if not valid:
        fallback_decision = interpret_predictions({"out_of_scope": 1.0})
        return fallback_decision, recommend_doctor(fallback_decision, profile=profile)

    # Inverse-variance weighted fusion of calibrated probabilities across regions
    fused_probs: dict[str, float] = {}
    fused_stds: dict[str, float] = {}
    for cls_name in ALL_CLASSES:
        weights = []
        vals = []
        stds = []
        for out in valid.values():
            p = out.decision.probabilities.get(cls_name, 0.0)
            s = max(out.decision.uncertainty_std, 0.02)
            weights.append(1.0 / (s * s))
            vals.append(p)
            stds.append(s)
        w_arr = np.asarray(weights, dtype=np.float64)
        w_norm = w_arr / w_arr.sum()
        fused_probs[cls_name] = round(float((w_norm * np.asarray(vals)).sum()), 4)
        fused_stds[cls_name] = round(float(np.sqrt(1.0 / w_arr.sum())), 4)

    decision = interpret_predictions(fused_probs, uncertainties=fused_stds)
    doctor = recommend_doctor(decision, profile=profile)
    return decision, doctor


# Backward-compatible alias
ConjunctivaScreeningPipeline = ScreeningPipeline
