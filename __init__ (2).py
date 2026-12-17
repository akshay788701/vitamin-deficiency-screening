"""Evaluation metrics, blood-test validation, calibration plots, and fairness analysis."""

from .metrics import (
    compute_binary_metrics,
    confidence_error_analysis,
    fitzpatrick_subgroup_report,
    plot_calibration_curve,
    plot_confidence_vs_error,
    plot_confusion_matrix,
)

__all__ = [
    "compute_binary_metrics",
    "confidence_error_analysis",
    "fitzpatrick_subgroup_report",
    "plot_calibration_curve",
    "plot_confidence_vs_error",
    "plot_confusion_matrix",
]
