"""Synthetic multi-region dataset generator (eye_conjunctiva, tongue, nails, skin).

Generates realistic-looking synthetic images across Fitzpatrick skin types I-VI
paired with blood-test ground-truth CSVs so training, evaluation, and the
Streamlit UI work out of the box for all 4 anatomical regions.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

FITZPATRICK_SKIN_RGB: dict[str, tuple[int, int, int]] = {
    "I": (244, 214, 196),
    "II": (232, 194, 168),
    "III": (209, 162, 126),
    "IV": (176, 125, 88),
    "V": (134, 88, 58),
    "VI": (88, 55, 38),
}


def _render_conjunctiva_image(
    rng: np.random.Generator, is_anemic: bool, fitzpatrick: str, size: int = 256
) -> np.ndarray:
    skin_base = np.array(FITZPATRICK_SKIN_RGB[fitzpatrick], dtype=np.float32)
    skin_color = np.clip(skin_base + rng.normal(0, 8, size=3), 25, 250)
    img = np.ones((size, size, 3), dtype=np.float32) * skin_color[None, None, :]
    img = np.clip(img + rng.normal(0, 6.0, size=(size, size, 3)), 0, 255)

    cv2.ellipse(
        img,
        (size // 2, int(size * 0.22)),
        (int(size * 0.42), int(size * 0.24)),
        0,
        0,
        180,
        (232, 228, 224),
        -1,
    )
    cv2.circle(img, (size // 2, int(size * 0.14)), int(size * 0.16), (65, 50, 40), -1)

    mucosa_rgb = (
        (float(rng.uniform(195, 225)), float(rng.uniform(150, 180)), float(rng.uniform(148, 178)))
        if is_anemic
        else (float(rng.uniform(195, 232)), float(rng.uniform(75, 118)), float(rng.uniform(82, 122)))
    )
    pts = np.array(
        [
            [int(size * 0.12), int(size * 0.42)],
            [int(size * 0.35), int(size * 0.50)],
            [int(size * 0.65), int(size * 0.50)],
            [int(size * 0.88), int(size * 0.42)],
            [int(size * 0.82), int(size * 0.68)],
            [int(size * 0.50), int(size * 0.74)],
            [int(size * 0.18), int(size * 0.68)],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [pts], mucosa_rgb)
    img = np.clip(img * rng.uniform(0.88, 1.12, size=3)[None, None, :], 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0.6)


def _render_tongue_image(
    rng: np.random.Generator, deficient: str | None, fitzpatrick: str, size: int = 256
) -> np.ndarray:
    skin_base = np.array(FITZPATRICK_SKIN_RGB[fitzpatrick], dtype=np.float32)
    img = np.ones((size, size, 3), dtype=np.float32) * skin_base[None, None, :]
    img = np.clip(img + rng.normal(0, 6.0, size=(size, size, 3)), 0, 255)

    # Dark oral cavity background
    cv2.ellipse(img, (size // 2, int(size * 0.50)), (int(size * 0.36), int(size * 0.32)), 0, 0, 360, (48, 26, 28), -1)

    if deficient in {"b12", "folate"}:
        # Beefy-red smooth glossitis appearance
        tongue_rgb = (float(rng.uniform(195, 230)), float(rng.uniform(55, 85)), float(rng.uniform(70, 98)))
    elif deficient == "iron":
        # Pale tongue
        tongue_rgb = (float(rng.uniform(205, 228)), float(rng.uniform(155, 178)), float(rng.uniform(155, 178)))
    else:
        tongue_rgb = (float(rng.uniform(198, 225)), float(rng.uniform(110, 138)), float(rng.uniform(118, 145)))

    cv2.ellipse(img, (size // 2, int(size * 0.56)), (int(size * 0.25), int(size * 0.28)), 0, 0, 360, tongue_rgb, -1)
    cv2.line(img, (size // 2, int(size * 0.34)), (size // 2, int(size * 0.78)), (150, 75, 85), 2)
    return cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0.6)


def _render_nails_image(
    rng: np.random.Generator, deficient: str | None, fitzpatrick: str, size: int = 256
) -> np.ndarray:
    skin_base = np.array(FITZPATRICK_SKIN_RGB[fitzpatrick], dtype=np.float32)
    img = np.ones((size, size, 3), dtype=np.float32) * (skin_base * 0.85)[None, None, :]
    img = np.clip(img + rng.normal(0, 6.0, size=(size, size, 3)), 0, 255)
    # Finger silhouette
    cv2.ellipse(img, (size // 2, int(size * 0.60)), (int(size * 0.24), int(size * 0.38)), 0, 0, 360, skin_base.tolist(), -1)

    if deficient == "iron":
        nail_rgb = (218.0, 212.0, 208.0)  # Pale nail bed
    elif deficient == "zinc_biotin":
        nail_rgb = (212.0, 196.0, 184.0)  # Brittle/ridged nail bed
    else:
        nail_rgb = (224.0, 168.0, 168.0)  # Healthy pink nail bed

    cv2.ellipse(img, (size // 2, int(size * 0.42)), (int(size * 0.16), int(size * 0.20)), 0, 0, 360, nail_rgb, -1)
    if deficient == "zinc_biotin":
        for x_off in (-18, -6, 6, 18):
            cv2.line(img, (size // 2 + x_off, int(size * 0.27)), (size // 2 + x_off, int(size * 0.56)), (175, 160, 150), 1)
    return cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0.5)


def _render_skin_image(
    rng: np.random.Generator, deficient: str | None, fitzpatrick: str, size: int = 256
) -> np.ndarray:
    skin_base = np.array(FITZPATRICK_SKIN_RGB[fitzpatrick], dtype=np.float32)
    if deficient == "iron":
        skin_base = np.clip(skin_base * 0.92 + np.array([6.0, 10.0, 8.0]), 30, 222)
    img = np.ones((size, size, 3), dtype=np.float32) * skin_base[None, None, :]
    img = np.clip(img + rng.normal(0, 7.0, size=(size, size, 3)), 0, 255)
    if deficient == "zinc_biotin":
        # Dry / flaky erythematous patches
        for _ in range(4):
            cx = int(rng.integers(50, size - 50))
            cy = int(rng.integers(50, size - 50))
            cv2.circle(img, (cx, cy), int(rng.integers(14, 28)), (188, 128, 118), -1)
    return cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0.6)


def _render_out_of_scope_image(rng: np.random.Generator, size: int = 256) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :, 0] = rng.integers(20, 90, size=(size, size), dtype=np.uint8)
    img[:, :, 1] = rng.integers(90, 210, size=(size, size), dtype=np.uint8)
    img[:, :, 2] = rng.integers(110, 235, size=(size, size), dtype=np.uint8)
    for _ in range(5):
        p1 = (int(rng.integers(0, size)), int(rng.integers(0, size)))
        p2 = (int(rng.integers(0, size)), int(rng.integers(0, size)))
        col = tuple(int(c) for c in rng.integers(20, 240, size=3))
        cv2.rectangle(img, p1, p2, col, -1)
    return img


def generate_synthetic_dataset(
    output_dir: str | Path,
    num_samples: int = 120,
    region: str = "all",
    seed: int = 42,
) -> Path:
    """Generate synthetic images and a paired blood-test CSV for one or all 4 regions."""
    out = Path(output_dir)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    fitz_types = list(FITZPATRICK_SKIN_RGB.keys())
    regions = (
        ["eye_conjunctiva", "tongue", "nails", "skin"]
        if region == "all"
        else [region]
    )
    rows: list[dict] = []

    for idx in range(num_samples):
        reg = regions[idx % len(regions)]
        fitz = str(rng.choice(fitz_types))
        sex = str(rng.choice(["female", "male"]))
        age = int(rng.integers(18, 72))
        u = rng.random()

        iron_lbl, b12_lbl, folate_lbl, zinc_lbl, normal_lbl, oos_lbl = 0, 0, 0, 0, 0, 0
        hb = round(float(rng.uniform(13.2, 16.2)), 2)
        ferritin = round(float(rng.uniform(40.0, 140.0)), 1)
        b12_val = round(float(rng.uniform(280.0, 620.0)), 1)
        folate_val = round(float(rng.uniform(5.5, 16.0)), 1)
        zinc_val = round(float(rng.uniform(76.0, 120.0)), 1)
        def_key: str | None = None

        if u < 0.10:
            img = _render_out_of_scope_image(rng)
            oos_lbl = 1
            hb = ferritin = b12_val = folate_val = zinc_val = np.nan
        elif u < 0.55:
            if reg == "eye_conjunctiva":
                def_key = "iron"
            elif reg == "tongue":
                def_key = str(rng.choice(["iron", "b12", "folate"]))
            elif reg == "nails":
                def_key = str(rng.choice(["iron", "zinc_biotin"]))
            else:
                def_key = str(rng.choice(["iron", "zinc_biotin"]))

            if def_key == "iron":
                iron_lbl = 1
                hb = round(float(rng.uniform(7.5, 11.6)), 2)
                ferritin = round(float(rng.uniform(5.0, 24.0)), 1)
            elif def_key == "b12":
                b12_lbl = 1
                b12_val = round(float(rng.uniform(95.0, 185.0)), 1)
            elif def_key == "folate":
                folate_lbl = 1
                folate_val = round(float(rng.uniform(1.1, 2.8)), 1)
            elif def_key == "zinc_biotin":
                zinc_lbl = 1
                zinc_val = round(float(rng.uniform(35.0, 65.0)), 1)

            if reg == "eye_conjunctiva":
                img = _render_conjunctiva_image(rng, is_anemic=True, fitzpatrick=fitz)
            elif reg == "tongue":
                img = _render_tongue_image(rng, deficient=def_key, fitzpatrick=fitz)
            elif reg == "nails":
                img = _render_nails_image(rng, deficient=def_key, fitzpatrick=fitz)
            else:
                img = _render_skin_image(rng, deficient=def_key, fitzpatrick=fitz)
        else:
            normal_lbl = 1
            if reg == "eye_conjunctiva":
                img = _render_conjunctiva_image(rng, is_anemic=False, fitzpatrick=fitz)
            elif reg == "tongue":
                img = _render_tongue_image(rng, deficient=None, fitzpatrick=fitz)
            elif reg == "nails":
                img = _render_nails_image(rng, deficient=None, fitzpatrick=fitz)
            else:
                img = _render_skin_image(rng, deficient=None, fitzpatrick=fitz)

        filename = f"{reg}_{idx:04d}.png"
        cv2.imwrite(str(img_dir / filename), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        rows.append(
            {
                "sample_id": f"SYN-{idx:04d}",
                "image_path": f"images/{filename}",
                "region": reg,
                "age": age,
                "sex": sex,
                "fitzpatrick_type": fitz,
                "hemoglobin_g_dl": hb,
                "ferritin_ng_ml": ferritin,
                "b12_pg_ml": b12_val,
                "folate_ng_ml": folate_val,
                "zinc_ug_dl": zinc_val,
                "iron": iron_lbl,
                "b12": b12_lbl,
                "folate": folate_lbl,
                "zinc_biotin": zinc_lbl,
                "normal": normal_lbl,
                "out_of_scope": oos_lbl,
            }
        )

    csv_path = out / "metadata.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic multi-region dataset for smoke testing."
    )
    parser.add_argument("--output-dir", type=str, default="data/synthetic_multiregion")
    parser.add_argument("--num-samples", type=int, default=160)
    parser.add_argument(
        "--region",
        type=str,
        default="all",
        choices=["all", "eye_conjunctiva", "tongue", "nails", "skin"],
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    csv_path = generate_synthetic_dataset(
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        region=args.region,
        seed=args.seed,
    )
    print(f"Generated {args.num_samples} samples ({args.region}) -> {csv_path}")


if __name__ == "__main__":
    main()
