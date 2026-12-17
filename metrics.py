"""Clinical evaluation metrics: blood-test validation, calibration, error-confidence, and Fitzpatrick fairness."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.calibration import expected_calibration_error


def _roc_auc_manual(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Rank-based ROC-AUC (Mann-Whitney U) without requiring scikit-learn."""
    y_true = np.asarray(y_true, dtype=np.int32).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_prob)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_prob) + 1, dtype=np.float64)
    # Average ranks for ties
    unique_vals, inv, counts = np.unique(
        y_prob, return_inverse=True, return_counts=True
    )
    if np.any(counts > 1):
        for idx, cnt in enumerate(counts):
            if cnt > 1:
                mask = inv == idx
                ranks[mask] = ranks[mask].mean()
    sum_pos_ranks = ranks[pos].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float | list[list[int]]]:
    """Compute sensitivity, specificity, precision, F1, ROC-AUC, ECE, and confusion matrix."""
    y_true = np.asarray(y_true, dtype=np.int32).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    y_pred = (y_prob >= threshold).astype(np.int32)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    precision = tp / max(tp + fp, 1)
    f1 = 2 * precision * sensitivity / max(precision + sensitivity, 1e-8)
    accuracy = (tp + tn) / max(len(y_true), 1)
    auc = _roc_auc_manual(y_true, y_prob)
    ece = expected_calibration_error(y_true, y_prob, n_bins=10)

    return {
        "n_samples": int(len(y_true)),
        "threshold": round(float(threshold), 4),
        "sensitivity": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
        "precision": round(float(precision), 4),
        "f1": round(float(f1), 4),
        "accuracy": round(float(accuracy), 4),
        "roc_auc": round(float(auc), 4) if not np.isnan(auc) else float("nan"),
        "ece": round(float(ece), 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def confidence_error_analysis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, object]:
    """Verify whether low-confidence predictions correspond to higher error rates."""
    y_true = np.asarray(y_true, dtype=np.int32).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    y_pred = (y_prob >= threshold).astype(np.int32)
    is_error = (y_pred != y_true).astype(np.int32)

    # Confidence = distance from 0.5 decision boundary mapped to [0.5, 1.0]
    confidence = np.maximum(y_prob, 1.0 - y_prob)

    bands = [
        ("low (<0.65)", confidence < 0.65),
        ("medium (0.65-0.80)", (confidence >= 0.65) & (confidence < 0.80)),
        ("high (>=0.80)", confidence >= 0.80),
    ]
    band_stats = []
    for label, mask in bands:
        n = int(mask.sum())
        err_rate = float(is_error[mask].mean()) if n > 0 else float("nan")
        band_stats.append(
            {"band": label, "count": n, "error_rate": round(err_rate, 4) if n > 0 else None}
        )

    # Higher (1 - confidence) should rank errors above correct predictions
    error_detection_auc = _roc_auc_manual(is_error, 1.0 - confidence)
    return {
        "error_detection_auc": (
            round(float(error_detection_auc), 4)
            if not np.isnan(error_detection_auc)
            else None
        ),
        "mean_conf_correct": round(float(confidence[is_error == 0].mean()), 4)
        if (is_error == 0).any()
        else None,
        "mean_conf_wrong": round(float(confidence[is_error == 1].mean()), 4)
        if (is_error == 1).any()
        else None,
        "bands": band_stats,
    }


def fitzpatrick_subgroup_report(
    df: pd.DataFrame,
    y_true_col: str,
    y_prob_col: str,
    skin_tone_col: str = "fitzpatrick_type",
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Compute per-Fitzpatrick-skin-tone sensitivity, specificity, AUC, and ECE."""
    rows = []
    for tone, grp in df.groupby(skin_tone_col, dropna=False):
        valid = grp.dropna(subset=[y_true_col, y_prob_col])
        if len(valid) == 0:
            continue
        m = compute_binary_metrics(
            valid[y_true_col].to_numpy(),
            valid[y_prob_col].to_numpy(),
            threshold=threshold,
        )
        rows.append(
            {
                "fitzpatrick_type": str(tone),
                "n_samples": m["n_samples"],
                "sensitivity": m["sensitivity"],
                "specificity": m["specificity"],
                "roc_auc": m["roc_auc"],
                "ece": m["ece"],
            }
        )
    return pd.DataFrame(rows)


def plot_confusion_matrix(
    cm: list[list[int]], output_path: str | Path, title: str = "Confusion Matrix"
) -> Path:
    """Save a clean 2x2 confusion matrix PNG."""
    arr = np.asarray(cm, dtype=np.int32)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Normal", "Pred Anemic"])
    ax.set_yticklabels(["True Normal", "True Anemic"])
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            val = int(arr[i, j])
            color = "white" if val > arr.max() * 0.5 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_calibration_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_path: str | Path,
    n_bins: int = 10,
    title: str = "Reliability Diagram (Calibration Plot)",
) -> Path:
    """Save a reliability diagram with ECE annotation."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    ece = expected_calibration_error(y_true, y_prob, n_bins=n_bins)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    xs, ys = [], []
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if in_bin.sum() > 0:
            xs.append(float(y_prob[in_bin].mean()))
            ys.append(float(y_true[in_bin].mean()))

    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    ax.plot(xs, ys, marker="o", linewidth=2, color="#1f77b4", label=f"Model (ECE = {ece:.3f})")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive fraction")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_confidence_vs_error(
    analysis: dict, output_path: str | Path
) -> Path:
    """Bar chart showing error rate across low, medium, and high confidence bands."""
    bands = analysis["bands"]
    labels = [b["band"] for b in bands]
    rates = [b["error_rate"] if b["error_rate"] is not None else 0.0 for b in bands]

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    bars = ax.bar(labels, rates, color=["#d95f02", "#7570b3", "#1b9e77"])
    ax.set_ylabel("Prediction error rate")
    ax.set_ylim(0, 1.0)
    auc_txt = analysis.get("error_detection_auc")
    ax.set_title(f"Error Rate by Confidence Band (Error-Detect AUC: {auc_txt})")
    for bar, b in zip(bars, bands):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"n={b['count']}",
            ha="center",
            fontsize=9,
        )
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
