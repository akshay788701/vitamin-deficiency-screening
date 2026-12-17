"""Prepare metadata.csv from the Kaggle EYES-DEFY-ANEMIA dataset (India/ + Italy/).

Place this script in ``vitamin_deficiency_screening/data/`` (or run from repo root)
after extracting the Kaggle dataset into ``data/eyes_defy_anemia/``.

Usage:
    python data/prepare_eyes_defy_anemia.py --dataset-dir data/eyes_defy_anemia
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def _find_col(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    for col_l, orig in lower_map.items():
        if any(cand in col_l for cand in candidates):
            return orig
    return None


def prepare_eyes_defy_anemia(dataset_dir: str | Path) -> Path:
    root = Path(dataset_dir)
    rows: list[dict] = []
    img_exts = {".jpg", ".jpeg", ".png", ".bmp"}

    for country in ("India", "Italy"):
        c_dir = root / country
        if not c_dir.exists():
            continue

        excel_files = list(c_dir.glob("*.xlsx")) + list(c_dir.glob("*.xls"))
        if not excel_files:
            print(f"Warning: no Excel file found in {c_dir}, skipping.")
            continue

        df = pd.read_excel(excel_files[0])
        num_col = _find_col(df, ("number", "num", "id", "patient"))
        hb_col = _find_col(df, ("hgb", "hb", "hemoglobin", "haemoglobin"))
        sex_col = _find_col(df, ("gender", "sex"))
        age_col = _find_col(df, ("age",))

        if num_col is None or hb_col is None:
            raise ValueError(
                f"Could not find Number/Hgb columns in {excel_files[0]}. "
                f"Found columns: {list(df.columns)}"
            )

        for _, r in df.iterrows():
            raw_id = r[num_col]
            if pd.isna(raw_id):
                continue
            folder_name = str(int(float(raw_id))) if str(raw_id).replace(".", "", 1).isdigit() else str(raw_id).strip()
            patient_dir = c_dir / folder_name
            if not patient_dir.exists():
                continue

            hb_raw = str(r[hb_col]).replace(",", ".").strip()
            try:
                hb_val = float(hb_raw)
            except ValueError:
                continue

            sex_raw = str(r[sex_col]).strip().lower() if sex_col and not pd.isna(r[sex_col]) else "female"
            is_male = sex_raw.startswith("m")
            cutoff = 13.0 if is_male else 12.0
            is_anemic = int(hb_val < cutoff)

            age_val = int(float(r[age_col])) if age_col and not pd.isna(r[age_col]) else np.nan

            # Pick the original eye image (avoid duplicate segmented *_palpebral masks if present)
            imgs = sorted(p for p in patient_dir.iterdir() if p.suffix.lower() in img_exts)
            if not imgs:
                continue
            # Prefer full eye image (not mask) if multiple files exist
            non_masks = [p for p in imgs if "mask" not in p.stem.lower() and "forn" not in p.stem.lower()]
            chosen = non_masks[0] if non_masks else imgs[0]

            rows.append(
                {
                    "sample_id": f"{country}_{folder_name}",
                    "image_path": str(chosen.relative_to(root)),
                    "region": "eye_conjunctiva",
                    "age": age_val,
                    "sex": "male" if is_male else "female",
                    "fitzpatrick_type": "IV" if country == "India" else "II",
                    "hemoglobin_g_dl": hb_val,
                    "iron": is_anemic,
                    "b12": np.nan,
                    "folate": np.nan,
                    "zinc_biotin": np.nan,
                    "normal": 1 - is_anemic,
                    "out_of_scope": 0,
                }
            )

    out_csv = root / "metadata.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {len(rows)} labeled samples to {out_csv}")
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=str, default="data/eyes_defy_anemia")
    args = parser.parse_args()
    prepare_eyes_defy_anemia(args.dataset_dir)


if __name__ == "__main__":
    main()
