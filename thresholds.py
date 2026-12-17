"""Threshold tuning (high-sensitivity screening) and clinical output messaging logic."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

DEFICIENCY_LABELS: dict[str, str] = {
    "iron": "iron deficiency / anemia",
    "b12": "vitamin B12 deficiency",
    "folate": "folate deficiency",
    "zinc_biotin": "zinc/biotin deficiency",
    "vitamin_a": "vitamin A deficiency (ocular surface / Bitot's spot signs)",
}

BLOOD_TEST_PANELS: dict[str, list[str]] = {
    "iron": ["Complete Blood Count (CBC / Hemoglobin)", "Serum Ferritin", "Iron & TIBC"],
    "b12": ["Serum Vitamin B12", "CBC (MCV)", "Methylmalonic Acid (if borderline)"],
    "folate": ["Serum Folate", "CBC (MCV)"],
    "zinc_biotin": ["Serum Zinc", "Biotin / Nutritional Panel (as advised by clinician)"],
    "vitamin_a": ["Serum Retinol (Vitamin A)", "Retinol-Binding Protein (RBP)"],
    "general": ["Complete Blood Count (CBC)", "Serum Ferritin", "Vitamin B12 & Folate"],
}


@dataclass
class ScreeningDecision:
    """Structured output of threshold & confidence-tier logic."""

    status: str  # "likely" | "possible" | "uncertain" | "normal" | "out_of_scope"
    primary_finding: str  # class key or "normal" | "out_of_scope" | "undetermined"
    detected_deficiencies: list[str]
    confidence: float
    uncertainty_std: float
    message: str
    blood_tests: list[str] = field(default_factory=list)
    probabilities: dict[str, float] = field(default_factory=dict)


def select_high_sensitivity_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_sensitivity: float = 0.90,
    min_threshold: float = 0.20,
    max_threshold: float = 0.85,
) -> dict[str, float]:
    """Select the highest threshold on a validation set that achieves >= target_sensitivity."""
    y_true = np.asarray(y_true, dtype=np.int32).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()

    positives = (y_true == 1).sum()
    negatives = (y_true == 0).sum()
    if positives == 0 or negatives == 0:
        return {"threshold": 0.50, "sensitivity": 0.0, "specificity": 0.0}

    candidates = np.linspace(max_threshold, min_threshold, 131)
    best = None
    best_sens_fallback = (-1.0, 0.50, 0.0)

    for thr in candidates:
        preds = (y_prob >= thr).astype(np.int32)
        tp = int(((preds == 1) & (y_true == 1)).sum())
        tn = int(((preds == 0) & (y_true == 0)).sum())
        sens = tp / positives
        spec = tn / negatives

        if sens > best_sens_fallback[0]:
            best_sens_fallback = (sens, float(thr), spec)

        if sens >= target_sensitivity:
            best = {
                "threshold": round(float(thr), 4),
                "sensitivity": round(float(sens), 4),
                "specificity": round(float(spec), 4),
            }
            break

    if best is None:
        return {
            "threshold": round(best_sens_fallback[1], 4),
            "sensitivity": round(best_sens_fallback[0], 4),
            "specificity": round(best_sens_fallback[2], 4),
        }
    return best


def interpret_predictions(
    probabilities: dict[str, float],
    uncertainties: dict[str, float] | None = None,
    high_conf_threshold: float = 0.80,
    medium_conf_threshold: float = 0.50,
    oos_threshold: float = 0.50,
    class_thresholds: dict[str, float] | None = None,
) -> ScreeningDecision:
    """Apply calibrated confidence tiers and safe phrasing rules."""
    uncertainties = uncertainties or {}
    class_thresholds = class_thresholds or {}

    oos_prob = float(probabilities.get("out_of_scope", 0.0))
    if oos_prob >= oos_threshold:
        return ScreeningDecision(
            status="out_of_scope",
            primary_finding="out_of_scope",
            detected_deficiencies=[],
            confidence=oos_prob,
            uncertainty_std=float(uncertainties.get("out_of_scope", 0.0)),
            message="Retake the photo. The image does not appear to show a valid target body part.",
            blood_tests=BLOOD_TEST_PANELS["general"],
            probabilities=probabilities,
        )

    deficiency_scores = {
        k: float(probabilities.get(k, 0.0)) for k in DEFICIENCY_LABELS
    }

    flagged = [
        k
        for k, p in sorted(
            deficiency_scores.items(), key=lambda kv: kv[1], reverse=True
        )
        if p >= class_thresholds.get(k, medium_conf_threshold)
    ]

    top_def, top_prob = max(deficiency_scores.items(), key=lambda kv: kv[1])
    top_std = float(uncertainties.get(top_def, 0.0))

    if top_prob >= high_conf_threshold:
        label_str = DEFICIENCY_LABELS[top_def]
        tests = _collect_tests(flagged or [top_def])
        return ScreeningDecision(
            status="likely",
            primary_finding=top_def,
            detected_deficiencies=flagged or [top_def],
            confidence=top_prob,
            uncertainty_std=top_std,
            message=f"Likely {label_str}. Confirm with a blood test.",
            blood_tests=tests,
            probabilities=probabilities,
        )

    if top_prob >= medium_conf_threshold or flagged:
        target = flagged[0] if flagged else top_def
        prob = deficiency_scores[target]
        label_str = DEFICIENCY_LABELS[target]
        tests = _collect_tests(flagged or [target])
        return ScreeningDecision(
            status="possible",
            primary_finding=target,
            detected_deficiencies=flagged or [target],
            confidence=prob,
            uncertainty_std=float(uncertainties.get(target, 0.0)),
            message=f"Possible {label_str}. Blood test recommended.",
            blood_tests=tests,
            probabilities=probabilities,
        )

    normal_prob = float(probabilities.get("normal", 0.0))
    if normal_prob >= medium_conf_threshold:
        return ScreeningDecision(
            status="normal",
            primary_finding="normal",
            detected_deficiencies=[],
            confidence=normal_prob,
            uncertainty_std=float(uncertainties.get("normal", 0.0)),
            message="No visible signs detected. If you have symptoms, please consult a doctor and consider a routine blood test.",
            blood_tests=[],
            probabilities=probabilities,
        )

    return ScreeningDecision(
        status="uncertain",
        primary_finding="undetermined",
        detected_deficiencies=[],
        confidence=max(top_prob, normal_prob),
        uncertainty_std=top_std,
        message="Unable to determine. Please get a blood test.",
        blood_tests=BLOOD_TEST_PANELS["general"],
        probabilities=probabilities,
    )


def _collect_tests(deficiencies: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for d in deficiencies:
        for test in BLOOD_TEST_PANELS.get(d, BLOOD_TEST_PANELS["general"]):
            if test not in seen:
                seen.add(test)
                ordered.append(test)
    return ordered
