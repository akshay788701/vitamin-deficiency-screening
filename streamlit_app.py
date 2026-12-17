"""Streamlit web app supporting Gemini Vision AI (with paste/upload/webcam), Color & Texture, and PyTorch CNN."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

try:
    from streamlit_paste_button import paste_image_button
    HAS_PASTE_BUTTON = True
except ImportError:
    HAS_PASTE_BUTTON = False

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference.doctor_mapper import DISCLAIMER_TEXT, UserProfile
from src.inference.gemini_screener import (
    GeminiScreeningResult,
    analyze_with_gemini,
    resolve_gemini_api_key,
)
from src.inference.pipeline import ScreeningPipeline, fuse_region_outputs
from src.preprocessing.color_norm import gray_world_normalize
from src.preprocessing.segmentation import RegionSegmenter

HISTORY_CSV = REPO_ROOT / "runs" / "screening_history.csv"

REGION_LABELS = {
    "eye_conjunctiva": "Eye (Lower Conjunctiva)",
    "tongue": "Tongue",
    "nails": "Nails (Fingernails)",
    "skin": "Skin",
}


def get_server_gemini_key() -> str | None:
    """Check Streamlit Secrets first (for deployed web app), then environment variables."""
    try:
        for secret_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            val = st.secrets.get(secret_name, "")
            if isinstance(val, str) and val.strip():
                return val.strip()
    except Exception:
        pass
    return resolve_gemini_api_key(None)


def draw_capture_guide_overlay(region: str, width: int = 420, height: int = 220) -> np.ndarray:
    """Render a region-specific visual guide for photo capture."""
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    cx, cy = width // 2, height // 2

    if region == "eye_conjunctiva":
        cv2.ellipse(canvas, (cx, cy - 10), (145, 70), 0, 0, 360, (175, 175, 175), 2)
        pts = np.array(
            [
                [cx - 105, cy + 8],
                [cx - 45, cy + 25],
                [cx + 45, cy + 25],
                [cx + 105, cy + 8],
                [cx + 85, cy + 50],
                [cx, cy + 60],
                [cx - 85, cy + 50],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [pts], (235, 175, 180))
        cv2.polylines(canvas, [pts], True, (185, 45, 60), 2)
        tip = "Align lower inner eyelid here"
    elif region == "tongue":
        cv2.ellipse(canvas, (cx, cy), (105, 75), 0, 0, 360, (140, 120, 120), 2)
        cv2.ellipse(canvas, (cx, cy + 12), (68, 56), 0, 0, 360, (230, 165, 175), -1)
        cv2.ellipse(canvas, (cx, cy + 12), (68, 56), 0, 0, 360, (185, 55, 75), 2)
        tip = "Stick tongue out evenly in daylight"
    elif region == "nails":
        cv2.rectangle(canvas, (cx - 95, cy - 65), (cx + 95, cy + 75), (225, 200, 185), -1)
        cv2.ellipse(canvas, (cx, cy - 12), (48, 42), 0, 0, 360, (235, 195, 195), -1)
        cv2.ellipse(canvas, (cx, cy - 12), (48, 42), 0, 0, 360, (160, 100, 100), 2)
        tip = "Center clean, unpolished fingernail"
    else:
        cv2.rectangle(canvas, (cx - 120, cy - 60), (cx + 120, cy + 60), (222, 188, 166), -1)
        cv2.rectangle(canvas, (cx - 120, cy - 60), (cx + 120, cy + 60), (140, 110, 90), 2)
        tip = "Fill frame with well-lit skin area"

    cv2.putText(canvas, tip, (cx - 135, height - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (55, 55, 55), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Indirect daylight | No flash glare", (cx - 138, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (70, 70, 70), 1, cv2.LINE_AA)
    return canvas


def save_progress_entry(region: str, primary_finding: str, top_prob: float, status: str) -> None:
    HISTORY_CSV.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame(
        [
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "region": region,
                "primary_finding": primary_finding,
                "top_probability": round(top_prob, 4),
                "status": status,
            }
        ]
    )
    if HISTORY_CSV.exists():
        prev = pd.read_csv(HISTORY_CSV)
        pd.concat([prev, row], ignore_index=True).to_csv(HISTORY_CSV, index=False)
    else:
        row.to_csv(HISTORY_CSV, index=False)


def _display_result(decision, doctor, region_key: str) -> None:
    m1, m2, m3 = st.columns(3)
    m1.metric("Primary Output", decision.primary_finding.replace("_", " ").title())
    m2.metric("Calibrated Confidence", f"{decision.confidence * 100:.1f}%")
    m3.metric("MC Uncertainty (std)", f"±{decision.uncertainty_std * 100:.1f}%")

    if decision.status in {"likely", "possible"}:
        st.warning(decision.message)
    elif decision.status == "normal":
        st.success(decision.message)
    else:
        st.info(decision.message)

    rec_col, test_col = st.columns(2)
    with rec_col:
        st.subheader("Doctor to Consult")
        st.write(f"**Primary:** {doctor.primary_doctor}")
        if doctor.secondary_specialists:
            st.write("**Also consider:** " + ", ".join(doctor.secondary_specialists))
        if doctor.urgency_note:
            st.error(doctor.urgency_note)
        for note in doctor.rationale:
            st.write(f"- {note}")

    with test_col:
        st.subheader("Recommended Blood Tests")
        if decision.blood_tests:
            for test in decision.blood_tests:
                st.write(f"- {test}")
        else:
            st.write("- Routine CBC / nutritional panel only if symptoms are present.")

    if st.button("Save to Progress Log", key=f"save_{region_key}"):
        top_def_prob = max(
            decision.probabilities.get(k, 0.0)
            for k in ("iron", "b12", "folate", "zinc_biotin", "vitamin_a")
        )
        save_progress_entry(region_key, decision.primary_finding, top_def_prob, decision.status)
        st.success("Saved screening entry to local progress tracker.")


def _display_gemini_result(res: GeminiScreeningResult, region_key: str) -> None:
    m1, m2, m3 = st.columns(3)
    m1.metric("Primary Finding", res.primary_deficiency)
    m2.metric("Screening Confidence", f"{res.confidence_percent:.0f}%")
    m3.metric("Engine", res.model_used)

    if res.status in {"likely", "possible"}:
        st.warning(res.summary_message)
    elif res.status == "normal":
        st.success(res.summary_message)
    elif res.status == "out_of_scope":
        st.error(res.summary_message)
    else:
        st.info(res.summary_message)

    if res.suspected_deficiencies:
        st.write("**Possible deficiencies flagged:** " + ", ".join(res.suspected_deficiencies))

    if res.visual_observations:
        st.subheader("Visible Signs Observed")
        for obs in res.visual_observations:
            st.write(f"- {obs}")

    rec_col, test_col = st.columns(2)
    with rec_col:
        st.subheader("Doctor to Consult")
        st.write(f"**Primary:** {res.primary_doctor}")
        if res.secondary_specialists:
            st.write("**Also consider:** " + ", ".join(res.secondary_specialists))
        if res.urgency_note:
            st.error(res.urgency_note)
        for note in res.doctor_rationale:
            st.write(f"- {note}")

    with test_col:
        st.subheader("Recommended Blood Tests")
        if res.recommended_blood_tests:
            for test in res.recommended_blood_tests:
                st.write(f"- {test}")
        else:
            st.write("- Routine CBC / nutritional panel only if symptoms are present.")

    if st.button("Save to Progress Log", key=f"save_gem_{region_key}"):
        save_progress_entry(
            region_key,
            res.primary_deficiency,
            round(res.confidence_percent / 100.0, 4),
            res.status,
        )
        st.success("Saved screening entry to local progress tracker.")


def main() -> None:
    st.set_page_config(page_title="AI Vitamin Deficiency Screening", layout="wide")
    st.title("AI Vitamin Deficiency Screening (Eye, Tongue, Nails & Skin)")
    st.warning(f"**Medical Disclaimer:** {DISCLAIMER_TEXT}")

    server_key = get_server_gemini_key()

    with st.sidebar:
        st.header("Screening Mode")
        mode = st.radio(
            "Choose body region",
            [
                "Eye (Lower Conjunctiva)",
                "Tongue",
                "Nails (Fingernails)",
                "Skin",
                "Multi-Region Fusion (Upload 2–4 regions)",
            ],
        )

        st.header("Screening Engine")
        engine_mode = st.radio(
            "Select engine",
            [
                "Gemini Vision AI (All Vitamin Deficiencies)",
                "Color & Texture Screening (Offline Demo)",
                "Trained PyTorch CNN (.pt checkpoint)",
            ],
        )
        use_gemini = engine_mode.startswith("Gemini")
        use_cnn = engine_mode.startswith("Trained")

        gemini_key_input = ""
        gemini_model = "gemini-2.5-flash"
        if use_gemini:
            if server_key:
                st.success("Gemini AI Connected (Ready to screen)")
            else:
                gemini_key_input = st.text_input(
                    "Gemini API Key",
                    type="password",
                    placeholder="Paste your AIza... key here",
                    help="Get a free API key from Google AI Studio (aistudio.google.com/apikey) or set GEMINI_API_KEY.",
                )
                st.caption("Need a key? Create one at [Google AI Studio](https://aistudio.google.com/apikey).")
            gemini_model = st.selectbox(
                "Gemini model",
                ["gemini-2.5-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-2.5-pro"],
            )
        elif use_cnn:
            ckpt_path = st.text_input("Checkpoint path", value="runs/baseline/mobilenetv2_100_best.pt")
            cal_path = st.text_input("Calibration JSON", value="runs/baseline/mobilenetv2_100_calibration.json")
            thr_path = st.text_input("Thresholds JSON", value="runs/baseline/mobilenetv2_100_thresholds.json")
        else:
            ckpt_path = ""
            cal_path = ""
            thr_path = ""

        st.header("Optional User Profile")
        age = st.number_input("Age", min_value=1, max_value=110, value=28)
        sex = st.selectbox("Sex", ["unspecified", "female", "male", "other"])
        diet = st.selectbox("Diet", ["unspecified", "omnivore", "vegetarian", "vegan"])
        symptom_options = {
            "Severe fatigue": "severe_fatigue",
            "Dizziness / lightheadedness": "dizziness",
            "Shortness of breath": "shortness_of_breath",
            "Eye redness / pain / vision changes": "eye_redness",
            "Numbness or tingling": "numbness",
            "Sore tongue / mouth ulcers": "glossitis",
            "Brittle nails or hair loss": "brittle_nails",
        }
        chosen_labels = st.multiselect("Current symptoms (optional)", list(symptom_options))
        severe_or_persistent = st.checkbox("Symptoms are severe or persistent")

    label_to_key = {v: k for k, v in REGION_LABELS.items()}

    if mode != "Multi-Region Fusion (Upload 2–4 regions)":
        reg_key = label_to_key[mode]
        col_guide, col_input = st.columns([1, 1.3])
        with col_guide:
            st.subheader("Guided Capture Overlay")
            st.image(draw_capture_guide_overlay(reg_key), width="stretch")

        with col_input:
            st.subheader(f"Upload or Paste {mode} Photo")
            input_choices = ["Upload photo", "Use webcam"]
            if HAS_PASTE_BUTTON:
                input_choices.insert(1, "Paste from clipboard")
            source = st.radio("Input method", input_choices, horizontal=True)

            pil_input: Image.Image | None = None
            if source == "Upload photo":
                uploaded = st.file_uploader(
                    f"Drag & drop or browse {mode} image (JPG/PNG)",
                    type=["jpg", "jpeg", "png"],
                )
                if uploaded is not None:
                    pil_input = Image.open(uploaded).convert("RGB")
            elif source == "Paste from clipboard" and HAS_PASTE_BUTTON:
                st.caption("Copy any image (Ctrl+C or right-click → Copy image), then click below:")
                paste_res = paste_image_button(
                    label=f"Paste {mode} Image",
                    key=f"paste_{reg_key}",
                )
                if paste_res.image_data is not None:
                    pil_input = paste_res.image_data.convert("RGB")
            else:
                cam = st.camera_input(f"Capture {mode} photo")
                if cam is not None:
                    pil_input = Image.open(cam).convert("RGB")

        if pil_input is not None:
            image_rgb = np.array(pil_input)
            profile = UserProfile(
                age=int(age),
                sex=None if sex == "unspecified" else sex,
                diet=None if diet == "unspecified" else diet,
                region=reg_key,
                symptoms=[symptom_options[k] for k in chosen_labels],
                severe_or_persistent=severe_or_persistent,
            )

            if use_gemini:
                api_key = server_key or resolve_gemini_api_key(gemini_key_input)
                if not api_key:
                    st.warning(
                        "Please paste your **Gemini API Key** in the left sidebar (or add `GEMINI_API_KEY` in Streamlit Secrets) "
                        "to analyze the photo with Gemini."
                    )
                    return

                norm_rgb = gray_world_normalize(image_rgb)
                roi_crop = RegionSegmenter(region=reg_key, backend="heuristic_hsv").segment(norm_rgb).crop_rgb

                st.subheader("Gemini Screening Result")
                c1, c2 = st.columns(2)
                c1.image(image_rgb, caption="Original Photo", width="stretch")
                c2.image(roi_crop, caption="Gray-World Normalized Region", width="stretch")

                try:
                    with st.spinner("Sending photo to Gemini for vitamin deficiency screening..."):
                        gem_res = analyze_with_gemini(
                            images=[(reg_key, image_rgb)],
                            api_key=api_key,
                            profile=profile,
                            model_name=gemini_model,
                        )
                    _display_gemini_result(gem_res, reg_key)
                except Exception as exc:
                    st.error(f"Gemini screening failed: {exc}")
                return

            pipeline = ScreeningPipeline(
                region=reg_key,
                checkpoint_path=ckpt_path if (use_cnn and Path(ckpt_path).exists()) else None,
                calibration_path=cal_path if Path(cal_path).exists() else None,
                thresholds_path=thr_path if Path(thr_path).exists() else None,
            )
            result = pipeline.predict(image_rgb, profile=profile)

            st.subheader("Screening Result")
            if not result.quality.passed:
                st.error(result.quality.message)
                st.json(result.quality.metrics)
                return

            if result.used_demo_fallback:
                st.info(
                    "Running built-in colorimetric demo mode (no trained `.pt` checkpoint loaded). "
                    "Switch to Gemini Vision AI in the sidebar for full multi-deficiency screening."
                )

            c1, c2, c3 = st.columns(3)
            c1.image(image_rgb, caption="Original Photo", width="stretch")
            c2.image(result.roi_crop_rgb, caption="Gray-World Normalized ROI", width="stretch")
            c3.image(result.gradcam_overlay_rgb, caption="Saliency / Grad-CAM Heatmap", width="stretch")

            _display_result(result.decision, result.doctor, reg_key)
    else:
        st.subheader("Upload Photos for Any Combination of Regions")
        cols = st.columns(2)
        uploads = {}
        for idx, (reg_key, reg_label) in enumerate(REGION_LABELS.items()):
            with cols[idx % 2]:
                st.image(draw_capture_guide_overlay(reg_key), caption=reg_label, width="stretch")
                uploads[reg_key] = st.file_uploader(
                    f"{reg_label} (optional)", type=["jpg", "jpeg", "png"], key=f"up_{reg_key}"
                )

        if any(v is not None for v in uploads.values()):
            profile = UserProfile(
                age=int(age),
                sex=None if sex == "unspecified" else sex,
                diet=None if diet == "unspecified" else diet,
                region="multi_region",
                symptoms=[symptom_options[k] for k in chosen_labels],
                severe_or_persistent=severe_or_persistent,
            )

            if use_gemini:
                api_key = server_key or resolve_gemini_api_key(gemini_key_input)
                if not api_key:
                    st.warning(
                        "Please paste your **Gemini API Key** in the left sidebar (or add `GEMINI_API_KEY` in Streamlit Secrets) "
                        "to analyze these photos with Gemini."
                    )
                    return

                gem_images = [
                    (reg_key, np.array(Image.open(up_file).convert("RGB")))
                    for reg_key, up_file in uploads.items()
                    if up_file is not None
                ]
                try:
                    with st.spinner(f"Sending {len(gem_images)} photo(s) to Gemini for combined screening..."):
                        gem_res = analyze_with_gemini(
                            images=gem_images,
                            api_key=api_key,
                            profile=profile,
                            model_name=gemini_model,
                        )
                    st.subheader(f"Gemini Multi-Region Result ({len(gem_images)} regions)")
                    _display_gemini_result(gem_res, "multi_region")
                except Exception as exc:
                    st.error(f"Gemini multi-region screening failed: {exc}")
                return

            region_outputs = {}
            for reg_key, up_file in uploads.items():
                if up_file is None:
                    continue
                img_rgb = np.array(Image.open(up_file).convert("RGB"))
                pipe = ScreeningPipeline(
                    region=reg_key,
                    checkpoint_path=ckpt_path if (use_cnn and Path(ckpt_path).exists()) else None,
                    calibration_path=cal_path if Path(cal_path).exists() else None,
                    thresholds_path=thr_path if Path(thr_path).exists() else None,
                )
                out = pipe.predict(img_rgb)
                if not out.quality.passed:
                    st.warning(f"**{REGION_LABELS[reg_key]}:** {out.quality.message}")
                else:
                    region_outputs[reg_key] = out

            if region_outputs:
                fused_decision, fused_doctor = fuse_region_outputs(region_outputs, profile=profile)
                st.subheader(f"Fused Multi-Region Result ({len(region_outputs)} regions)")
                _display_result(fused_decision, fused_doctor, "multi_region")

    st.caption(f"Reminder: {DISCLAIMER_TEXT}")
    if HISTORY_CSV.exists():
        st.subheader("Progress Tracking Over Time")
        hist = pd.read_csv(HISTORY_CSV)
        col_name = "top_probability" if "top_probability" in hist.columns else "iron_probability"
        st.line_chart(hist.set_index("timestamp")[col_name])
        st.dataframe(hist.tail(10), width="stretch")


if __name__ == "__main__":
    main()
