"""Unified PyTorch Dataset supporting eye, tongue, nails, and skin regions."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
except ImportError:
    A = None
    ToTensorV2 = None

from src.preprocessing.color_norm import gray_world_normalize
from src.preprocessing.segmentation import RegionSegmenter

ALL_CLASSES = ["iron", "b12", "folate", "zinc_biotin", "normal", "out_of_scope"]


def build_transforms(image_size: int = 224, is_train: bool = True):
    """Build Albumentations pipeline with color jitter, rotation, and flip."""
    if A is None:
        raise ImportError(
            "albumentations is required for dataset transforms. "
            "Install with: pip install albumentations"
        )

    if is_train:
        return A.Compose(
            [
                A.Resize(image_size, image_size),
                A.HorizontalFlip(p=0.5),
                A.Rotate(limit=15, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
                A.ColorJitter(
                    brightness=0.15,
                    contrast=0.15,
                    saturation=0.12,
                    hue=0.03,
                    p=0.5,
                ),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ]
        )

    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )


def prepare_cp_anemic_metadata(
    dataset_root: str | Path, output_csv: str | Path
) -> Path:
    """Convert CP-AnemiC folder layout (Anemic/ and Non-anemic/) into standard metadata.csv."""
    root = Path(dataset_root)
    rows: list[dict] = []
    exts = {".jpg", ".jpeg", ".png", ".bmp"}

    for subdir in root.iterdir():
        if not subdir.is_dir():
            continue
        name = subdir.name.lower().replace("_", "-")
        is_anemic = "anemic" in name and "non" not in name
        is_normal = "non" in name or "normal" in name or "healthy" in name
        if not (is_anemic or is_normal):
            continue

        for img_path in sorted(subdir.rglob("*")):
            if img_path.suffix.lower() not in exts:
                continue
            rows.append(
                {
                    "sample_id": img_path.stem,
                    "image_path": str(img_path.relative_to(root)),
                    "region": "eye_conjunctiva",
                    "iron": 1 if is_anemic else 0,
                    "b12": np.nan,
                    "folate": np.nan,
                    "zinc_biotin": np.nan,
                    "normal": 0 if is_anemic else 1,
                    "out_of_scope": 0,
                }
            )

    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def derive_labels_from_blood_tests(
    df: pd.DataFrame,
    hb_female: float = 12.0,
    hb_male: float = 13.0,
    ferritin_cutoff: float = 30.0,
    b12_cutoff: float = 200.0,
    folate_cutoff: float = 3.0,
    zinc_cutoff: float = 70.0,
) -> pd.DataFrame:
    """Populate multi-label binary columns from raw blood-test values when missing."""
    df = df.copy()
    if "iron" not in df.columns and "hemoglobin_g_dl" in df.columns:
        sex = df.get("sex", pd.Series(["female"] * len(df))).fillna("female").str.lower()
        hb_thresh = np.where(sex == "male", hb_male, hb_female)
        anemic = df["hemoglobin_g_dl"] < hb_thresh
        if "ferritin_ng_ml" in df.columns:
            anemic = anemic | (df["ferritin_ng_ml"] < ferritin_cutoff)
        df["iron"] = anemic.astype(float)

    if "b12" not in df.columns and "b12_pg_ml" in df.columns:
        df["b12"] = (df["b12_pg_ml"] < b12_cutoff).astype(float)
    if "folate" not in df.columns and "folate_ng_ml" in df.columns:
        df["folate"] = (df["folate_ng_ml"] < folate_cutoff).astype(float)
    if "zinc_biotin" not in df.columns and "zinc_ug_dl" in df.columns:
        df["zinc_biotin"] = (df["zinc_ug_dl"] < zinc_cutoff).astype(float)

    for col in ALL_CLASSES:
        if col not in df.columns:
            df[col] = np.nan

    if df["normal"].isna().all():
        deficiency_cols = ["iron", "b12", "folate", "zinc_biotin"]
        any_def = df[deficiency_cols].fillna(0).max(axis=1) > 0
        oos = df["out_of_scope"].fillna(0) > 0
        df["normal"] = (~any_def & ~oos).astype(float)

    return df


class MultiRegionDataset(Dataset):
    """PyTorch Dataset returning (image_tensor, targets, valid_mask, metadata)."""

    def __init__(
        self,
        df: pd.DataFrame,
        root_dir: str | Path,
        image_size: int = 224,
        is_train: bool = True,
        use_gray_world: bool = True,
        use_segmentation: bool = True,
        segmentation_backend: str = "heuristic_hsv",
        classes: list[str] | None = None,
    ) -> None:
        self.df = derive_labels_from_blood_tests(df).reset_index(drop=True)
        self.root_dir = Path(root_dir)
        self.classes = classes or ALL_CLASSES
        self.use_gray_world = use_gray_world
        self.use_segmentation = use_segmentation
        self.segmentation_backend = segmentation_backend
        self._segmenters: dict[str, RegionSegmenter] = {}
        self.transform = build_transforms(image_size=image_size, is_train=is_train)

    def _get_segmenter(self, region: str) -> RegionSegmenter:
        if region not in self._segmenters:
            self._segmenters[region] = RegionSegmenter(
                region=region, backend=self.segmentation_backend
            )
        return self._segmenters[region]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        img_path = Path(row["image_path"])
        if not img_path.is_absolute():
            img_path = self.root_dir / img_path

        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if self.use_gray_world:
            rgb = gray_world_normalize(rgb)

        region = str(row.get("region", "eye_conjunctiva"))
        is_oos = float(row.get("out_of_scope", 0) or 0) > 0.5
        if self.use_segmentation and not is_oos:
            rgb = self._get_segmenter(region).segment(rgb).crop_rgb

        tensor = self.transform(image=rgb)["image"]

        raw_targets = np.array(
            [row.get(c, np.nan) for c in self.classes], dtype=np.float32
        )
        valid_mask = (~np.isnan(raw_targets)).astype(np.float32)
        targets = np.nan_to_num(raw_targets, nan=0.0)

        return {
            "image": tensor,
            "targets": torch.from_numpy(targets),
            "mask": torch.from_numpy(valid_mask),
            "region": region,
            "sample_id": str(row.get("sample_id", idx)),
            "fitzpatrick_type": str(row.get("fitzpatrick_type", "unknown")),
        }


# Backward-compatible alias
ConjunctivaDataset = MultiRegionDataset
