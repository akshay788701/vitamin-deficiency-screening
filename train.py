"""Transfer-learning training script for the conjunctival pallor baseline.

Includes staged backbone freezing, masked multi-label BCE loss, cosine LR
scheduling, post-hoc temperature scaling, and high-sensitivity threshold tuning.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader
import yaml

from data.dataset import ALL_CLASSES, ConjunctivaDataset
from src.evaluation.metrics import compute_binary_metrics
from src.inference.thresholds import select_high_sensitivity_threshold
from src.models.calibration import TemperatureScaler
from src.models.classifier import VitaminScreeningModel, masked_bce_with_logits_loss


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collect_logits(model: torch.nn.Module, loader: DataLoader, device: str):
    model.eval()
    all_logits, all_targets, all_masks = [], [], []
    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].to(device)
            logits = model(imgs).cpu().numpy()
            all_logits.append(logits)
            all_targets.append(batch["targets"].numpy())
            all_masks.append(batch["mask"].numpy())
    return (
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_targets, axis=0),
        np.concatenate(all_masks, axis=0),
    )


def train_model(
    metadata_csv: str | Path,
    data_root: str | Path,
    output_dir: str | Path,
    backbone: str = "mobilenetv2_100",
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    freeze_epochs: int = 3,
    image_size: int = 224,
    target_sensitivity: float = 0.90,
    pretrained: bool = True,
    seed: int = 42,
) -> dict:
    """Train, calibrate, and tune high-sensitivity thresholds for a single backbone."""
    seed_everything(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(metadata_csv)
    strat_col = df["iron"].fillna(-1).astype(int) if "iron" in df.columns else None
    train_df, temp_df = train_test_split(
        df, test_size=0.35, random_state=seed, stratify=strat_col
    )
    strat_temp = temp_df["iron"].fillna(-1).astype(int) if "iron" in temp_df.columns else None
    val_df, test_df = train_test_split(
        temp_df, test_size=0.45, random_state=seed, stratify=strat_temp
    )

    train_df.to_csv(out / "train_split.csv", index=False)
    val_df.to_csv(out / "val_split.csv", index=False)
    test_df.to_csv(out / "test_split.csv", index=False)

    train_ds = ConjunctivaDataset(train_df, data_root, image_size=image_size, is_train=True)
    val_ds = ConjunctivaDataset(val_df, data_root, image_size=image_size, is_train=False)
    test_ds = ConjunctivaDataset(test_df, data_root, image_size=image_size, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = VitaminScreeningModel(
        backbone_name=backbone,
        num_classes=len(ALL_CLASSES),
        pretrained=pretrained,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_val_auc = -1.0
    best_ckpt_path = out / f"{backbone}_best.pt"
    iron_idx = ALL_CLASSES.index("iron")

    for epoch in range(1, epochs + 1):
        model.freeze_backbone(epoch <= freeze_epochs)
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            imgs = batch["image"].to(device)
            targets = batch["targets"].to(device)
            mask = batch["mask"].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)
            loss = masked_bce_with_logits_loss(logits, targets, mask)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(imgs)

        scheduler.step()
        train_loss = running_loss / max(len(train_ds), 1)

        val_logits, val_targets, val_masks = collect_logits(model, val_loader, device)
        valid_iron = val_masks[:, iron_idx] > 0.5
        val_probs = 1.0 / (1.0 + np.exp(-val_logits[valid_iron, iron_idx]))
        val_metrics = compute_binary_metrics(val_targets[valid_iron, iron_idx], val_probs)
        val_auc = val_metrics["roc_auc"]

        print(
            f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | "
            f"val_iron_auc={val_auc:.4f} | val_sens={val_metrics['sensitivity']:.4f}"
        )

        if np.isnan(val_auc) or val_auc >= best_val_auc:
            best_val_auc = val_auc if not np.isnan(val_auc) else best_val_auc
            torch.save(
                {
                    "backbone": backbone,
                    "classes": ALL_CLASSES,
                    "model_state_dict": model.state_dict(),
                    "val_auc": float(best_val_auc),
                },
                best_ckpt_path,
            )

    # Load best checkpoint for post-hoc calibration and threshold selection
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    val_logits, val_targets, val_masks = collect_logits(model, val_loader, device)
    scaler = TemperatureScaler(num_classes=len(ALL_CLASSES), per_class=True)
    scaler.fit(val_logits, val_targets, val_masks)
    cal_path = out / f"{backbone}_calibration.json"
    with open(cal_path, "w", encoding="utf-8") as f:
        json.dump(scaler.to_dict(), f, indent=2)

    val_cal_probs = scaler.transform(val_logits)
    valid_iron = val_masks[:, iron_idx] > 0.5
    tuned = select_high_sensitivity_threshold(
        val_targets[valid_iron, iron_idx],
        val_cal_probs[valid_iron, iron_idx],
        target_sensitivity=target_sensitivity,
    )
    thresholds = {"iron": tuned["threshold"]}
    thr_path = out / f"{backbone}_thresholds.json"
    with open(thr_path, "w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=2)

    # Final held-out test metrics
    test_logits, test_targets, test_masks = collect_logits(model, test_loader, device)
    test_cal_probs = scaler.transform(test_logits)
    valid_test = test_masks[:, iron_idx] > 0.5
    test_metrics = compute_binary_metrics(
        test_targets[valid_test, iron_idx],
        test_cal_probs[valid_test, iron_idx],
        threshold=tuned["threshold"],
    )

    summary = {
        "backbone": backbone,
        "checkpoint": str(best_ckpt_path),
        "calibration": str(cal_path),
        "thresholds": str(thr_path),
        "val_tuned_threshold": tuned,
        "test_iron_metrics": test_metrics,
    }
    with open(out / f"{backbone}_train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train conjunctival pallor baseline CNN.")
    parser.add_argument("--config", type=str, default="configs/baseline_conjunctiva.yaml")
    parser.add_argument("--metadata-csv", type=str, required=True)
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="runs/baseline")
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    cfg = {}
    if Path(args.config).exists():
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    backbone = args.backbone or cfg.get("model", {}).get("backbone", "mobilenetv2_100")
    epochs = args.epochs or cfg.get("training", {}).get("epochs", 15)
    batch_size = cfg.get("data", {}).get("batch_size", 16)
    lr = float(cfg.get("training", {}).get("learning_rate", 3e-4))
    target_sens = float(cfg.get("training", {}).get("target_sensitivity", 0.90))

    summary = train_model(
        metadata_csv=args.metadata_csv,
        data_root=args.data_root,
        output_dir=args.output_dir,
        backbone=backbone,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        target_sensitivity=target_sens,
        pretrained=not args.no_pretrained,
    )
    print(json.dumps(summary["test_iron_metrics"], indent=2))


if __name__ == "__main__":
    main()
