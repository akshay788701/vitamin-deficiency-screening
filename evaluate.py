"""CLI evaluation script: validates predictions against blood tests and exports clinical plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.dataset import ALL_CLASSES, ConjunctivaDataset
from src.evaluation.metrics import (
    compute_binary_metrics,
    confidence_error_analysis,
    fitzpatrick_subgroup_report,
    plot_calibration_curve,
    plot_confidence_vs_error,
    plot_confusion_matrix,
)
from src.models.calibration import TemperatureScaler
from src.models.classifier import VitaminScreeningModel


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    metadata_csv: str | Path,
    data_root: str | Path,
    output_dir: str | Path,
    calibration_path: str | Path | None = None,
    thresholds_path: str | Path | None = None,
    batch_size: int = 16,
) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(checkpoint_path, map_location=device)
    classes = ckpt.get("classes", ALL_CLASSES)
    model = VitaminScreeningModel(
        backbone_name=ckpt["backbone"],
        num_classes=len(classes),
        pretrained=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    scaler = None
    if calibration_path and Path(calibration_path).exists():
        with open(calibration_path, "r", encoding="utf-8") as f:
            scaler = TemperatureScaler.from_dict(json.load(f))

    threshold = 0.50
    if thresholds_path and Path(thresholds_path).exists():
        with open(thresholds_path, "r", encoding="utf-8") as f:
            threshold = float(json.load(f).get("iron", 0.50))

    df = pd.read_csv(metadata_csv)
    ds = ConjunctivaDataset(df, data_root, is_train=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    all_logits = []
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["image"].to(device)).cpu().numpy()
            all_logits.append(logits)

    logits_arr = np.concatenate(all_logits, axis=0)
    probs_arr = (
        scaler.transform(logits_arr)
        if scaler is not None
        else 1.0 / (1.0 + np.exp(-logits_arr))
    )

    iron_idx = classes.index("iron")
    eval_df = ds.df.copy()
    eval_df["pred_iron_prob"] = probs_arr[:, iron_idx]
    eval_df.to_csv(out / "predictions.csv", index=False)

    valid = eval_df.dropna(subset=["iron"])
    y_true = valid["iron"].to_numpy(dtype=np.int32)
    y_prob = valid["pred_iron_prob"].to_numpy(dtype=np.float64)

    metrics = compute_binary_metrics(y_true, y_prob, threshold=threshold)
    conf_err = confidence_error_analysis(y_true, y_prob, threshold=threshold)

    plot_confusion_matrix(
        metrics["confusion_matrix"], out / "confusion_matrix.png"
    )
    plot_calibration_curve(y_true, y_prob, out / "calibration_plot.png")
    plot_confidence_vs_error(conf_err, out / "confidence_vs_error.png")

    fitz_df = fitzpatrick_subgroup_report(
        valid, y_true_col="iron", y_prob_col="pred_iron_prob", threshold=threshold
    )
    fitz_df.to_csv(out / "fitzpatrick_subgroup_metrics.csv", index=False)

    report = {
        "iron_blood_test_metrics": metrics,
        "confidence_vs_error": conf_err,
        "fitzpatrick_subgroups": fitz_df.to_dict(orient="records"),
    }
    with open(out / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained baseline against blood tests.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--metadata-csv", type=str, required=True)
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="runs/eval")
    parser.add_argument("--calibration", type=str, default=None)
    parser.add_argument("--thresholds", type=str, default=None)
    args = parser.parse_args()

    report = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        metadata_csv=args.metadata_csv,
        data_root=args.data_root,
        output_dir=args.output_dir,
        calibration_path=args.calibration,
        thresholds_path=args.thresholds,
    )
    print(json.dumps(report["iron_blood_test_metrics"], indent=2))


if __name__ == "__main__":
    main()
