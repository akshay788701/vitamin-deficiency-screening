"""Post-hoc temperature scaling calibration and MC Dropout uncertainty estimation."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit as sigmoid


class TemperatureScaler:
    """Per-class or global post-hoc temperature scaling for multi-label logits."""

    def __init__(self, num_classes: int = 6, per_class: bool = True) -> None:
        self.num_classes = num_classes
        self.per_class = per_class
        self.temperatures = np.ones(num_classes, dtype=np.float32)

    def fit(
        self,
        logits: np.ndarray,
        targets: np.ndarray,
        valid_mask: np.ndarray | None = None,
    ) -> "TemperatureScaler":
        """Optimize temperature(s) to minimize binary cross-entropy on validation logits."""
        logits = np.asarray(logits, dtype=np.float64)
        targets = np.asarray(targets, dtype=np.float64)
        if valid_mask is None:
            valid_mask = np.ones_like(targets, dtype=np.float64)
        else:
            valid_mask = np.asarray(valid_mask, dtype=np.float64)

        eps = 1e-7

        def _nll(t_val: np.ndarray, z: np.ndarray, y: np.ndarray, m: np.ndarray) -> float:
            t = float(np.clip(t_val[0], 0.1, 10.0))
            p = np.clip(sigmoid(z / t), eps, 1.0 - eps)
            bce = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)) * m
            return float(bce.sum() / max(m.sum(), 1.0))

        if self.per_class:
            temps = np.ones(logits.shape[1], dtype=np.float32)
            for c in range(logits.shape[1]):
                if valid_mask[:, c].sum() < 10:
                    continue
                res = minimize(
                    _nll,
                    x0=np.array([1.0]),
                    args=(logits[:, c], targets[:, c], valid_mask[:, c]),
                    bounds=[(0.1, 10.0)],
                    method="L-BFGS-B",
                )
                temps[c] = float(res.x[0])
            self.temperatures = temps
        else:
            res = minimize(
                _nll,
                x0=np.array([1.0]),
                args=(logits.ravel(), targets.ravel(), valid_mask.ravel()),
                bounds=[(0.1, 10.0)],
                method="L-BFGS-B",
            )
            self.temperatures = np.full(
                logits.shape[1], float(res.x[0]), dtype=np.float32
            )

        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        """Apply learned temperature scaling and return calibrated probabilities."""
        z = np.asarray(logits, dtype=np.float64)
        return sigmoid(z / self.temperatures[None, :] if z.ndim == 2 else z / self.temperatures)

    def to_dict(self) -> dict:
        return {
            "num_classes": self.num_classes,
            "per_class": self.per_class,
            "temperatures": [float(t) for t in self.temperatures],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TemperatureScaler":
        scaler = cls(
            num_classes=int(data["num_classes"]),
            per_class=bool(data.get("per_class", True)),
        )
        scaler.temperatures = np.array(data["temperatures"], dtype=np.float32)
        return scaler


def mc_dropout_predict(
    model,
    input_tensor,
    scaler: TemperatureScaler | None = None,
    n_passes: int = 15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run stochastic MC Dropout forward passes to estimate predictive uncertainty.

    Returns:
        mean_probs: Calibrated mean probability per class, shape (C,).
        std_probs: Predictive standard deviation (epistemic uncertainty), shape (C,).
        mean_logits: Mean raw logits across passes, shape (C,).
    """
    import torch
    import torch.nn as nn

    model.eval()
    # Re-enable only Dropout layers while keeping BatchNorm in eval mode
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()

    all_logits = []
    all_probs = []
    with torch.no_grad():
        for _ in range(max(1, n_passes)):
            logits = model(input_tensor).detach().cpu().numpy()[0]
            probs = scaler.transform(logits) if scaler is not None else sigmoid(logits)
            all_logits.append(logits)
            all_probs.append(probs)

    model.eval()
    logits_arr = np.stack(all_logits, axis=0)
    probs_arr = np.stack(all_probs, axis=0)
    return probs_arr.mean(axis=0), probs_arr.std(axis=0), logits_arr.mean(axis=0)


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    """Compute Expected Calibration Error (ECE) for binary probabilities."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        count = int(in_bin.sum())
        if count > 0:
            acc = float(y_true[in_bin].mean())
            conf = float(y_prob[in_bin].mean())
            ece += (count / n) * abs(acc - conf)
    return float(ece)
