"""Automated test suite for all 4 regions (eye, tongue, nails, skin), fusion, calibration, and doctor mapping."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import cv2
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.synthetic_generator import generate_synthetic_dataset
from src.evaluation.metrics import (
    compute_binary_metrics,
    confidence_error_analysis,
    fitzpatrick_subgroup_report,
    plot_calibration_curve,
    plot_confidence_vs_error,
    plot_confusion_matrix,
)
from src.inference.doctor_mapper import DISCLAIMER_TEXT, UserProfile, recommend_doctor
from src.inference.pipeline import ScreeningPipeline, fuse_region_outputs
from src.inference.thresholds import interpret_predictions, select_high_sensitivity_threshold
from src.models.calibration import TemperatureScaler, expected_calibration_error
from src.preprocessing.color_norm import gray_world_normalize
from src.preprocessing.quality_check import check_image_quality
from src.preprocessing.segmentation import RegionSegmenter


def test_color_norm_and_quality_checks() -> None:
    dark = np.full((256, 256, 3), 12, dtype=np.uint8)
    q_dark = check_image_quality(dark)
    assert not q_dark.passed
    assert q_dark.message.startswith("Retake the photo")

    warm = np.zeros((160, 160, 3), dtype=np.uint8)
    warm[:, :, 0] = 200
    warm[:, :, 1] = 120
    warm[:, :, 2] = 90
    balanced = gray_world_normalize(warm)
    assert abs(float(balanced[:, :, 0].mean()) - float(balanced[:, :, 2].mean())) < 65.0


def test_multi_region_synthetic_and_fusion() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = generate_synthetic_dataset(tmp, num_samples=40, region="all", seed=7)
        df = pd.read_csv(csv_path)
        assert set(df["region"].unique()) == {"eye_conjunctiva", "tongue", "nails", "skin"}

        outputs = {}
        for reg in ("eye_conjunctiva", "tongue", "nails", "skin"):
            row = df[(df["region"] == reg) & (df["out_of_scope"] == 0)].iloc[0]
            img_bgr = cv2.imread(str(Path(tmp) / row["image_path"]))
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            seg = RegionSegmenter(region=reg, backend="heuristic_hsv").segment(img_rgb)
            assert seg.crop_rgb.shape[0] >= 32 and seg.crop_rgb.shape[1] >= 32

            pipe = ScreeningPipeline(region=reg)
            out = pipe.predict(
                img_rgb,
                profile=UserProfile(age=25, sex="female", diet="vegetarian", region=reg),
            )
            assert out.quality.passed, f"{reg} failed quality check: {out.quality.message}"
            assert out.decision is not None
            assert out.doctor is not None
            assert out.doctor.disclaimer == DISCLAIMER_TEXT
            outputs[reg] = out

        fused_decision, fused_doctor = fuse_region_outputs(outputs)
        assert fused_decision is not None
        assert fused_doctor.disclaimer == DISCLAIMER_TEXT


def test_thresholds_and_doctor_rules() -> None:
    d_high = interpret_predictions({"iron": 0.86, "normal": 0.10, "out_of_scope": 0.02})
    assert d_high.status == "likely"
    assert "Likely iron deficiency / anemia. Confirm with a blood test." == d_high.message

    d_mid = interpret_predictions({"iron": 0.65, "normal": 0.30, "out_of_scope": 0.02})
    assert d_mid.status == "possible"
    assert "Possible iron deficiency / anemia. Blood test recommended." == d_mid.message

    d_low = interpret_predictions({"iron": 0.30, "normal": 0.40, "out_of_scope": 0.05})
    assert d_low.status == "uncertain"
    assert "Unable to determine. Please get a blood test." == d_low.message

    d_norm = interpret_predictions({"iron": 0.08, "normal": 0.88, "out_of_scope": 0.02})
    assert d_norm.status == "normal"
    assert "No visible signs detected" in d_norm.message
    assert "healthy" not in d_norm.message.lower()

    rec_iron_sev = recommend_doctor(d_high, UserProfile(severe_or_persistent=True))
    assert rec_iron_sev.primary_doctor == "General Physician"
    assert "Hematologist" in rec_iron_sev.secondary_specialists

    d_b12 = interpret_predictions({"b12": 0.85, "iron": 0.1, "normal": 0.05, "out_of_scope": 0.01})
    rec_b12_neuro = recommend_doctor(d_b12, UserProfile(symptoms=["numbness", "tingling"]))
    assert "Neurologist" in rec_b12_neuro.secondary_specialists

    d_zinc = interpret_predictions({"zinc_biotin": 0.84, "normal": 0.1, "out_of_scope": 0.01})
    rec_zinc = recommend_doctor(d_zinc)
    assert rec_zinc.primary_doctor == "Dermatologist"

    rec_eye = recommend_doctor(d_norm, UserProfile(symptoms=["eye_redness"]))
    assert rec_eye.primary_doctor == "Ophthalmologist"

    d_vita = interpret_predictions({"vitamin_a": 0.82, "normal": 0.12, "out_of_scope": 0.02})
    rec_vita = recommend_doctor(d_vita)
    assert rec_vita.primary_doctor == "Ophthalmologist"


def test_calibration_and_evaluation_plots() -> None:
    rng = np.random.default_rng(123)
    y_true = rng.integers(0, 2, size=100)
    logits = np.where(y_true == 1, rng.normal(2.2, 1.1, size=100), rng.normal(-2.2, 1.1, size=100))

    scaler = TemperatureScaler(num_classes=1, per_class=True)
    scaler.fit(logits[:, None], y_true[:, None])
    probs = scaler.transform(logits[:, None])[:, 0]

    tuned = select_high_sensitivity_threshold(y_true, probs, target_sensitivity=0.90)
    assert tuned["sensitivity"] >= 0.88

    metrics = compute_binary_metrics(y_true, probs, threshold=tuned["threshold"])
    assert metrics["roc_auc"] > 0.85
    assert expected_calibration_error(y_true, probs) < 0.25

    conf_err = confidence_error_analysis(y_true, probs, threshold=tuned["threshold"])
    assert conf_err["error_detection_auc"] is not None

    df = pd.DataFrame(
        {
            "iron": y_true,
            "pred_iron_prob": probs,
            "fitzpatrick_type": rng.choice(["I", "II", "III", "IV", "V", "VI"], size=100),
        }
    )
    fitz_df = fitzpatrick_subgroup_report(df, "iron", "pred_iron_prob")
    assert len(fitz_df) == 6

    with tempfile.TemporaryDirectory() as tmp:
        p1 = plot_confusion_matrix(metrics["confusion_matrix"], Path(tmp) / "cm.png")
        p2 = plot_calibration_curve(y_true, probs, Path(tmp) / "cal.png")
        p3 = plot_confidence_vs_error(conf_err, Path(tmp) / "err.png")
        assert p1.exists() and p2.exists() and p3.exists()


if __name__ == "__main__":
    test_color_norm_and_quality_checks()
    test_multi_region_synthetic_and_fusion()
    test_thresholds_and_doctor_rules()
    test_calibration_and_evaluation_plots()
    print("All multi-region pipeline tests passed successfully.")
