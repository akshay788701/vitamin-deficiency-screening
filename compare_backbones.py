"""Benchmark MobileNetV2 vs ResNet50 vs EfficientNet-B0 on the conjunctival baseline.

Also provides a clean CLI entry point for Phase 2 single-region vs fused-region ablations.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import pandas as pd

from src.training.train import train_model

DEFAULT_BACKBONES = ["mobilenetv2_100", "resnet50", "efficientnet_b0"]


def compare_backbones(
    metadata_csv: str | Path,
    data_root: str | Path,
    output_dir: str | Path,
    backbones: list[str] | None = None,
    epochs: int = 10,
    pretrained: bool = True,
) -> pd.DataFrame:
    backbones = backbones or DEFAULT_BACKBONES
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    for bb in backbones:
        print(f"\n=== Benchmarking backbone: {bb} ===")
        t0 = time.perf_counter()
        summary = train_model(
            metadata_csv=metadata_csv,
            data_root=data_root,
            output_dir=out / bb,
            backbone=bb,
            epochs=epochs,
            pretrained=pretrained,
        )
        elapsed = time.perf_counter() - t0
        m = summary["test_iron_metrics"]
        rows.append(
            {
                "backbone": bb,
                "threshold": m["threshold"],
                "sensitivity": m["sensitivity"],
                "specificity": m["specificity"],
                "roc_auc": m["roc_auc"],
                "ece": m["ece"],
                "train_seconds": round(elapsed, 2),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out / "backbone_comparison.csv", index=False)
    print("\nBackbone Comparison Summary:")
    print(df.to_string(index=False))
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare MobileNetV2, ResNet50, and EfficientNet-B0."
    )
    parser.add_argument("--metadata-csv", type=str, required=True)
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="runs/backbone_benchmark")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    compare_backbones(
        metadata_csv=args.metadata_csv,
        data_root=args.data_root,
        output_dir=args.output_dir,
        epochs=args.epochs,
        pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()
