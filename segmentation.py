"""Multi-region ROI segmentation: lightweight PyTorch U-Net + region-specific HSV/Lab fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None


@dataclass
class SegmentationOutput:
    """Segmented ROI crop and binary mask."""

    crop_rgb: np.ndarray
    mask: np.ndarray
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    method: str


if nn is not None:

    class _ConvBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int) -> None:
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.block(x)

    class LightweightUNet(nn.Module):
        """Compact 3-level U-Net for binary ROI segmentation."""

        def __init__(self, in_channels: int = 3, base_channels: int = 16) -> None:
            super().__init__()
            c = base_channels
            self.enc1 = _ConvBlock(in_channels, c)
            self.pool1 = nn.MaxPool2d(2)
            self.enc2 = _ConvBlock(c, c * 2)
            self.pool2 = nn.MaxPool2d(2)
            self.bottleneck = _ConvBlock(c * 2, c * 4)

            self.up2 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
            self.dec2 = _ConvBlock(c * 4, c * 2)
            self.up1 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
            self.dec1 = _ConvBlock(c * 2, c)
            self.head = nn.Conv2d(c, 1, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool1(e1))
            b = self.bottleneck(self.pool2(e2))
            d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
            return self.head(d1)


class RegionSegmenter:
    """Segments the diagnostic ROI for eye_conjunctiva, tongue, nails, or skin."""

    def __init__(
        self,
        region: str = "eye_conjunctiva",
        backend: str = "heuristic_hsv",
        unet_weights_path: str | Path | None = None,
        device: str = "cpu",
        padding_ratio: float = 0.12,
    ) -> None:
        self.region = region
        self.backend = backend
        self.device = device
        self.padding_ratio = padding_ratio
        self.unet = None

        if backend == "unet" and unet_weights_path and torch is not None:
            weights = Path(unet_weights_path)
            if weights.exists():
                self.unet = LightweightUNet().to(device)
                state = torch.load(weights, map_location=device)
                self.unet.load_state_dict(state)
                self.unet.eval()

    def segment(self, image_rgb: np.ndarray) -> SegmentationOutput:
        if self.unet is not None and torch is not None:
            mask = self._segment_unet(image_rgb)
            method = "unet"
        else:
            mask = self._segment_heuristic(image_rgb)
            method = f"heuristic_{self.region}"

        crop, bbox = self._crop_from_mask(image_rgb, mask)
        return SegmentationOutput(crop_rgb=crop, mask=mask, bbox=bbox, method=method)

    def _segment_unet(self, image_rgb: np.ndarray) -> np.ndarray:
        h, w, _ = image_rgb.shape
        resized = cv2.resize(image_rgb, (256, 256))
        tensor = (
            torch.from_numpy(resized.astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device)
        )
        with torch.no_grad():
            logits = self.unet(tensor)
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
        mask_small = (prob >= 0.5).astype(np.uint8)
        return cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)

    def _segment_heuristic(self, image_rgb: np.ndarray) -> np.ndarray:
        h, w, _ = image_rgb.shape
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        a_ch = lab[:, :, 1]
        h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        if self.region == "eye_conjunctiva":
            red_hue = (h_ch <= 22) | (h_ch >= 155)
            a_thresh = max(134, int(np.percentile(a_ch, 70)))
            raw_mask = (red_hue & (a_ch >= a_thresh) & (s_ch >= 25) & (v_ch >= 45)).astype(np.uint8)
            fallback_box = (int(h * 0.35), int(h * 0.85), int(w * 0.15), int(w * 0.85))
        elif self.region == "tongue":
            red_hue = (h_ch <= 24) | (h_ch >= 145)
            a_thresh = max(132, int(np.percentile(a_ch, 55)))
            raw_mask = (red_hue & (a_ch >= a_thresh) & (s_ch >= 22) & (v_ch >= 40)).astype(np.uint8)
            fallback_box = (int(h * 0.20), int(h * 0.85), int(w * 0.20), int(w * 0.80))
        elif self.region == "nails":
            # Focus on central nail bed + distal finger
            ycrcb = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2YCrCb)
            cr = ycrcb[:, :, 1]
            raw_mask = (((cr >= 130) & (s_ch <= 130) & (v_ch >= 60))).astype(np.uint8)
            fallback_box = (int(h * 0.18), int(h * 0.82), int(w * 0.22), int(w * 0.78))
        else:
            # Skin ROI: YCrCb skin-tone mask
            ycrcb = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2YCrCb)
            cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
            raw_mask = ((cr >= 128) & (cr <= 185) & (cb >= 75) & (cb <= 135)).astype(np.uint8)
            fallback_box = (int(h * 0.15), int(h * 0.85), int(w * 0.15), int(w * 0.85))

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned)
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            largest_idx = 1 + int(np.argmax(areas))
            if areas[largest_idx - 1] >= 0.02 * h * w:
                return (labels == largest_idx).astype(np.uint8)

        fallback = np.zeros((h, w), dtype=np.uint8)
        y1, y2, x1, x2 = fallback_box
        fallback[y1:y2, x1:x2] = 1
        return fallback

    def _crop_from_mask(
        self, image_rgb: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        h, w, _ = image_rgb.shape
        ys, xs = np.where(mask > 0)
        if len(xs) < 25:
            return image_rgb.copy(), (0, 0, w, h)

        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        pad_x = int((x2 - x1) * self.padding_ratio)
        pad_y = int((y2 - y1) * self.padding_ratio)

        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(w, x2 + pad_x)
        y2 = min(h, y2 + pad_y)

        if (x2 - x1) < 32 or (y2 - y1) < 32:
            return image_rgb.copy(), (0, 0, w, h)

        return image_rgb[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


# Backward-compatible alias for baseline imports
ConjunctivaSegmenter = RegionSegmenter
