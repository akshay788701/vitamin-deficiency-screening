# AI-Based Vitamin Deficiency Screening — Conjunctival Pallor Baseline

> **Medical Disclaimer:** This is a screening aid, not a diagnosis. Any positive, borderline, or uncertain result must be confirmed with clinical blood tests and evaluated by a qualified healthcare professional.

This project implements Phase 1 (the **conjunctival pallor baseline for iron-deficiency anemia**) of an end-to-end multi-region vitamin deficiency screening system using **PyTorch (`timm`)** and **Streamlit**. The model schema, masked multi-label loss, embedding extractor, and late-fusion head are structured so that **tongue, nail, and skin** region models plug in cleanly in Phase 2 without breaking the inference or evaluation APIs.

---

## Project Structure

```text
vitamin_deficiency_screening/
├── configs/
│   └── baseline_conjunctiva.yaml     # Model, quality-gate, threshold, and blood-test cutoffs
├── data/
│   ├── synthetic_generator.py        # Synthetic conjunctiva + blood-test CSV generator for instant testing
│   └── dataset.py                    # Unified PyTorch Dataset + CP-AnemiC & lab-CSV adapters
├── src/
│   ├── preprocessing/
│   │   ├── color_norm.py             # Gray-world white balance normalization
│   │   ├── quality_check.py          # Blur, exposure/glare, resolution, and tissue plausibility gate
│   │   └── segmentation.py           # Lightweight U-Net (PyTorch) + CIELAB/HSV ROI fallback
│   ├── models/
│   │   ├── classifier.py             # timm CNN (MobileNetV2, ResNet50, EfficientNet-B0) + MC Dropout + LateFusion
│   │   ├── calibration.py            # Temperature scaling, MC Dropout uncertainty, and ECE
│   │   └── gradcam.py                # Grad-CAM heatmap generation and overlay
│   ├── inference/
│   │   ├── thresholds.py             # High-sensitivity validation threshold tuning & 3-tier output logic
│   │   ├── doctor_mapper.py          # Rule-based specialist routing refined by user profile & symptoms
│   │   └── pipeline.py               # End-to-end inference pipeline (with colorimetric demo fallback)
│   ├── training/
│   │   ├── train.py                  # Transfer-learning training, calibration, and threshold tuning CLI
│   │   └── compare_backbones.py      # MobileNetV2 vs ResNet50 vs EfficientNet-B0 benchmark
│   └── evaluation/
│       ├── metrics.py                # Blood-test validation, ROC-AUC, ECE, error-confidence, Fitzpatrick fairness
│       └── evaluate.py               # CLI evaluation report & plot generator
├── app/
│   └── streamlit_app.py              # Interactive Streamlit demo with guided overlay & progress log
├── tests/
│   └── test_core_pipeline.py         # Automated verification suite
└── requirements.txt
```

---

## Quickstart

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate Synthetic Smoke-Test Data (or Prepare Public Datasets)

**Option A — Instant synthetic dataset (recommended for first run):**
```bash
python3 -m data.synthetic_generator --output-dir data/synthetic_conjunctiva --num-samples 160
```

**Option B — Public datasets (CP-AnemiC / Eyes-defy-anemia):**
Download the public conjunctiva dataset (e.g., CP-AnemiC from Mendeley Data / Kaggle or Eyes-defy-anemia from Kaggle), extract it into `data/cp_anemic/`, and build `metadata.csv`:
```python
from data.dataset import prepare_cp_anemic_metadata
prepare_cp_anemic_metadata("data/cp_anemic", "data/cp_anemic/metadata.csv")
```
If you have paired blood-test CSVs with columns `hemoglobin_g_dl`, `ferritin_ng_ml`, `b12_pg_ml`, `folate_ng_ml`, `zinc_ug_dl`, and `fitzpatrick_type`, `ConjunctivaDataset` automatically derives ground-truth binary labels using clinical cutoffs.

### 3. Train, Calibrate, and Tune Thresholds

```bash
python3 -m src.training.train \
  --metadata-csv data/synthetic_conjunctiva/metadata.csv \
  --data-root data/synthetic_conjunctiva \
  --output-dir runs/baseline \
  --backbone mobilenetv2_100 \
  --epochs 15
```

This exports:
- `runs/baseline/mobilenetv2_100_best.pt` (model weights)
- `runs/baseline/mobilenetv2_100_calibration.json` (temperature scaling parameters)
- `runs/baseline/mobilenetv2_100_thresholds.json` (validation-tuned high-sensitivity threshold)

### 4. Compare Backbones (MobileNetV2 vs ResNet50 vs EfficientNet-B0)

```bash
python3 -m src.training.compare_backbones \
  --metadata-csv data/synthetic_conjunctiva/metadata.csv \
  --data-root data/synthetic_conjunctiva \
  --output-dir runs/backbone_benchmark \
  --epochs 10
```

### 5. Evaluate Against Blood Tests & Fitzpatrick Skin Tones

```bash
python3 -m src.evaluation.evaluate \
  --checkpoint runs/baseline/mobilenetv2_100_best.pt \
  --calibration runs/baseline/mobilenetv2_100_calibration.json \
  --thresholds runs/baseline/mobilenetv2_100_thresholds.json \
  --metadata-csv runs/baseline/test_split.csv \
  --data-root data/synthetic_conjunctiva \
  --output-dir runs/eval
```

Outputs `evaluation_report.json`, `confusion_matrix.png`, `calibration_plot.png`, `confidence_vs_error.png`, and `fitzpatrick_subgroup_metrics.csv`.

### 6. Launch the Streamlit Demo

```bash
streamlit run app/streamlit_app.py
```

### 7. Optional On-Device Export (ONNX / TFLite)

To run locally on mobile devices for privacy, export the trained `VitaminScreeningModel` via `torch.onnx.export(...)` and convert to TFLite using `ai-edge-torch` or `onnx2tf`.

---

## Clinical Output & Doctor Mapping Rules

- **Quality Gate:** Fails blurry, dark, overexposed, low-resolution, or non-tissue images with `"Retake the photo"`.
- **Calibrated Confidence Tiers:**
  - `>= 0.80`: `"Likely [deficiency]. Confirm with a blood test."`
  - `0.50 – 0.80`: `"Possible [deficiency]. Blood test recommended."`
  - `< 0.50`: `"Unable to determine. Please get a blood test."`
  - Normal: `"No visible signs detected"` (never claims the user is healthy).
- **Rule-Based Specialist Routing:** Maps iron/anemia to a General Physician (or Hematologist if severe/persistent), B12/folate to a General Physician/Hematologist (plus Neurologist for numbness, tingling, or balance symptoms), zinc/biotin to a Dermatologist, oral findings to a Dentist/General Physician, eye symptoms to an Ophthalmologist, and low-confidence/multi-deficiency/out-of-scope cases to a General Physician.

---

## Limitations & Clinical Safety

1. **Not a Diagnostic Tool:** Visual pallor cannot measure hemoglobin or micronutrient concentrations accurately enough to diagnose or rule out deficiency. Mild or early iron deficiency frequently shows no visible conjunctival pallor.
2. **Overlapping Clinical Signs:** Conjunctival pallor occurs in iron-deficiency anemia, B12/folate (megaloblastic) anemia, chronic disease, and blood loss. Visual cues alone cannot distinguish the underlying cause without blood tests.
3. **Dataset Bias & Skin-Tone / Device Generalization:** Public anemia datasets (such as CP-AnemiC and Eyes-defy-anemia) are small, geographically concentrated, and captured on specific smartphone cameras. Models may underperform across underrepresented Fitzpatrick skin types, ambient lighting conditions, or camera ISP color pipelines—making subgroup evaluation mandatory.
4. **Confounders:** Conjunctivitis (redness), eye drops, poor lighting, or makeup can mask pallor and cause false negatives.

---

## Phase 2 Roadmap (Next Step)

1. Add per-region datasets & segmenters for **tongue** (glossitis/pallor), **nails** (koilonychia/brittleness), and **skin** (perioral/dermatitis signs).
2. Train per-region `VitaminScreeningModel` encoders and activate `MultiRegionLateFusion` in `src/models/classifier.py`.
3. Run single-region vs. fused-region ablation studies in `src/training/compare_backbones.py`.
