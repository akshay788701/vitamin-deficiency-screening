"""Standalone Streamlit web app for AI Vitamin Deficiency Screening powered by Gemini Vision AI."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import re
from typing import Sequence

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

try:
    from streamlit_paste_button import paste_image_button
    HAS_PASTE_BUTTON = True
except ImportError:
    HAS_PASTE_BUTTON = False

DISCLAIMER_TEXT = "This is a screening aid, not a diagnosis."
HISTORY_CSV = Path("runs") / "screening_history.csv"

REGION_LABELS = {
    "eye_conjunctiva": "Eye (Lower Conjunctiva)",
    "tongue": "Tongue",
    "nails": "Nails (Fingernails)",
    "skin": "Skin",
}

REGION_GUIDANCE = {
    "eye_conjunctiva": (
        "Eye (lower palpebral conjunctiva / ocular surface): Check for conjunctival pallor (iron/anemia, B12, folate), "
        "Bitot's spots or foamy white/dry conjunctival patches (Vitamin A deficiency), corneal/scleral changes, or "
        "ocular signs (Vitamin B2/riboflavin). Note if blurry, too dark, or not an eye."
    ),
    "tongue": (
        "Tongue: Check for pale smooth/atrophic tongue (iron deficiency), beefy-red swollen/smooth glossitis "
        "(Vitamin B12 or folate deficiency), magenta/purplish tongue or angular cheilitis (Vitamin B2/riboflavin, B3/niacin, B6), "
        "or patchy/coated changes (zinc). Note if the image does not clearly show a tongue."
    ),
    "nails": (
        "Nails (fingernails): Check for pale nail beds or spoon-shaped koilonychia (iron deficiency), "
        "brittle/splitting/ridged nails or Beau's lines (biotin, zinc), longitudinal dark bands/hyperpigmentation "
        "(Vitamin B12), or splinter hemorrhages (Vitamin C). Note if nail polish obscures the nail or image is invalid."
    ),
    "skin": (
        "Skin: Check for generalized pallor (iron/anemia), perifollicular hemorrhages/petechiae/bruising (Vitamin C), "
        "follicular hyperkeratosis / rough bumpy 'toad skin' (Vitamin A), scaly erythematous/perioral/acral dermatitis "
        "(zinc, biotin, B2/B6), or symmetric photosensitive hyperpigmented rash (niacin/B3). Note if image is invalid."
    ),
}


def get_api_key(explicit_key: str | None = None) -> str | None:
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    try:
        for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            val = st.secrets.get(name, "")
            if isinstance(val, str) and val.strip():
                return val.strip()
    except Exception:
        pass
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(name, "").strip()
        if val:
            return val
    return None


def extract_json_object(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    return json.loads(cleaned)


def analyze_with_gemini(
    images: Sequence[tuple[str, np.ndarray]],
    api_key: str,
    model_name: str,
    age: int,
    sex: str,
    diet: str,
    symptoms: list[str],
    severe_or_persistent: bool,
) -> dict:
    from google import genai
    from google.genai import types

    guidance_lines = [
        f"- {r}: {REGION_GUIDANCE.get(r, '')}"
        for r, _ in images
    ]

    profile_lines = [f"Age: {age}"]
    if sex != "unspecified":
        profile_lines.append(f"Sex: {sex}")
    if diet != "unspecified":
        profile_lines.append(f"Diet: {diet}")
    if symptoms:
        profile_lines.append(f"Reported symptoms: {', '.join(symptoms)}")
    if severe_or_persistent:
        profile_lines.append("User marked symptoms as severe or persistent.")

    prompt = f"""You are a medical-screening visual assistant (not a diagnostic tool).
Analyze the attached body-part image(s) for visible signs associated with vitamin or mineral deficiencies.

Target region(s) and visual signs to evaluate:
{chr(10).join(guidance_lines)}

User context:
{chr(10).join(profile_lines)}

Instructions:
1. First verify whether each photo clearly shows the stated body region. If blurry, too dark/glare-heavy, or unrelated, set status to "out_of_scope" and explain what to retake.
2. Otherwise, evaluate visible signs across ALL relevant vitamin/mineral deficiencies (such as Iron / Anemia, Vitamin A, Vitamin B12, Folate, Vitamin B2/B3/B6, Vitamin C, Vitamin D, Zinc, Biotin) or determine if the photo appears "normal" (no visible signs detected).
3. Recommend specific confirmatory blood tests (e.g., CBC / Hemoglobin, Serum Ferritin, Iron/TIBC, Serum Vitamin B12, Serum Folate, Serum Retinol (Vitamin A), RBP, Serum Zinc, Vitamin C, 25-OH Vitamin D, etc. — tailored to the suspected deficiencies).
4. Recommend the most appropriate primary doctor/specialist (e.g., Ophthalmologist, Dermatologist, General Physician, Hematologist, Dentist, Neurologist) and any secondary specialists, plus an urgency_note if red-flag signs or severe symptoms are present.
5. Never claim a definitive diagnosis; frame findings as visible screening signs that require blood test confirmation.

Return ONLY a valid JSON object with this exact structure:
{{
  "status": "likely | possible | uncertain | normal | out_of_scope",
  "primary_deficiency": "Short clear title, e.g. 'Vitamin A Deficiency', 'Iron Deficiency / Anemia', 'Normal (No Visible Signs)', or 'Retake Photo'",
  "suspected_deficiencies": ["list of any suspected deficiencies, empty if normal"],
  "confidence_percent": 0 to 100 number,
  "visual_observations": ["2 to 4 concise bullet strings describing what is visible in the photo"],
  "summary_message": "1 to 2 clear sentences summarizing the screening result and advising blood test confirmation if flagged",
  "recommended_blood_tests": ["specific blood tests to confirm"],
  "primary_doctor": "Primary specialist to consult (or 'No specialist visit needed' if normal with no symptoms)",
  "secondary_specialists": ["optional secondary specialists"],
  "urgency_note": "empty string unless prompt/urgent care is warranted",
  "doctor_rationale": ["1 to 3 short sentences explaining why these specialists and tests are recommended"]
}}"""

    contents: list = [prompt]
    for reg_key, img_rgb in images:
        contents.append(f"Image for region: {reg_key}")
        contents.append(Image.fromarray(img_rgb.astype(np.uint8)))

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            temperature=0.2,
            response_mime_type="application/json",
        ),
    )

    raw_text = response.text or ""
    if not raw_text.strip():
        raise RuntimeError("Gemini returned an empty response. Please try again.")
    return extract_json_object(raw_text)


def save_progress_entry(region: str, primary_finding: str, conf_pct: float, status: str) -> None:
    HISTORY_CSV.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame(
        [
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "region": region,
                "primary_finding": primary_finding,
                "confidence_percent": round(float(conf_pct), 1),
                "status": status,
            }
        ]
    )
    if HISTORY_CSV.exists():
        prev = pd.read_csv(HISTORY_CSV)
        pd.concat([prev, row], ignore_index=True).to_csv(HISTORY_CSV, index=False)
    else:
        row.to_csv(HISTORY_CSV, index=False)


def display_result(data: dict, region_key: str, model_name: str) -> None:
    status = str(data.get("status", "uncertain")).strip().lower()
    primary = str(data.get("primary_deficiency", "Undetermined"))
    conf = float(data.get("confidence_percent", 0.0))
    summary = str(data.get("summary_message", ""))
    suspected = [str(x) for x in data.get("suspected_deficiencies", [])]
    observations = [str(x) for x in data.get("visual_observations", [])]
    tests = [str(x) for x in data.get("recommended_blood_tests", [])]
    primary_doc = str(data.get("primary_doctor", "General Physician"))
    secondary_docs = [str(x) for x in data.get("secondary_specialists", [])]
    urgency = str(data.get("urgency_note", "") or "")
    rationale = [str(x) for x in data.get("doctor_rationale", [])]

    m1, m2, m3 = st.columns(3)
    m1.metric("Primary Finding", primary)
    m2.metric("Screening Confidence", f"{conf:.0f}%")
    m3.metric("Model", model_name)

    if status in {"likely", "possible"}:
        st.warning(summary)
    elif status == "normal":
        st.success(summary)
    elif status == "out_of_scope":
        st.error(summary)
    else:
        st.info(summary)

    if suspected:
        st.write("**Possible deficiencies flagged:** " + ", ".join(suspected))

    if observations:
        st.subheader("Visible Signs Observed")
        for obs in observations:
            st.write(f"- {obs}")

    col_doc, col_test = st.columns(2)
    with col_doc:
        st.subheader("Doctor to Consult")
        st.write(f"**Primary:** {primary_doc}")
        if secondary_docs:
            st.write("**Also consider:** " + ", ".join(secondary_docs))
        if urgency:
            st.error(urgency)
        for note in rationale:
            st.write(f"- {note}")

    with col_test:
        st.subheader("Recommended Blood Tests")
        if tests:
            for test in tests:
                st.write(f"- {test}")
        else:
            st.write("- Routine CBC / nutritional panel only if symptoms are present.")

    if st.button("Save to Progress Log", key=f"save_{region_key}"):
        save_progress_entry(region_key, primary, conf, status)
        st.success("Saved screening entry to progress tracker.")


def main() -> None:
    st.set_page_config(page_title="AI Vitamin Deficiency Screening", layout="wide")
    st.title("AI Vitamin Deficiency Screening (Eye, Tongue, Nails & Skin)")
    st.warning(f"**Medical Disclaimer:** {DISCLAIMER_TEXT}")

    server_key = get_api_key(None)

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

        st.header("Gemini AI Engine")
        key_input = ""
        if server_key:
            st.success("Gemini AI Connected (Ready to screen)")
        else:
            key_input = st.text_input(
                "Gemini API Key",
                type="password",
                placeholder="Paste your AIza... key here",
                help="Get a free API key from Google AI Studio (aistudio.google.com/apikey).",
            )
            st.caption("Need a key? Create one at [Google AI Studio](https://aistudio.google.com/apikey).")

        model_name = st.selectbox(
            "Gemini model",
            ["gemini-2.5-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-2.5-pro"],
        )

        st.header("Optional User Profile")
        age = st.number_input("Age", min_value=1, max_value=110, value=28)
        sex = st.selectbox("Sex", ["unspecified", "female", "male", "other"])
        diet = st.selectbox("Diet", ["unspecified", "omnivore", "vegetarian", "vegan"])
        symptoms = st.multiselect(
            "Current symptoms (optional)",
            [
                "Severe fatigue",
                "Dizziness / lightheadedness",
                "Shortness of breath",
                "Eye redness / pain / vision changes",
                "Numbness or tingling",
                "Sore tongue / mouth ulcers",
                "Brittle nails or hair loss",
            ],
        )
        severe_or_persistent = st.checkbox("Symptoms are severe or persistent")

    label_to_key = {v: k for k, v in REGION_LABELS.items()}
    api_key = server_key or get_api_key(key_input)

    if mode != "Multi-Region Fusion (Upload 2–4 regions)":
        reg_key = label_to_key[mode]
        st.subheader(f"Paste or Upload {mode} Photo")
        st.caption("Use indirect daylight and avoid flash glare for the best screening result.")

        input_choices = ["Upload photo", "Use webcam"]
        if HAS_PASTE_BUTTON:
            input_choices.insert(0, "Paste from clipboard")
        source = st.radio("Input method", input_choices, horizontal=True)

        pil_input: Image.Image | None = None
        if source == "Paste from clipboard" and HAS_PASTE_BUTTON:
            st.caption("Copy any image (Ctrl+C or right-click → Copy image), then click the button below:")
            paste_res = paste_image_button(label=f"Paste {mode} Image", key=f"paste_{reg_key}")
            if paste_res.image_data is not None:
                pil_input = paste_res.image_data.convert("RGB")
        elif source == "Upload photo":
            uploaded = st.file_uploader(
                f"Drag & drop or browse {mode} image (JPG/PNG)",
                type=["jpg", "jpeg", "png"],
            )
            if uploaded is not None:
                pil_input = Image.open(uploaded).convert("RGB")
        else:
            cam = st.camera_input(f"Capture {mode} photo")
            if cam is not None:
                pil_input = Image.open(cam).convert("RGB")

        if pil_input is not None:
            image_rgb = np.array(pil_input)
            st.image(image_rgb, caption=f"{mode} Photo", width=360)

            if not api_key:
                st.warning(
                    "Please add `GEMINI_API_KEY` in Streamlit Secrets (or paste it in the left sidebar) to analyze this photo."
                )
                return

            try:
                with st.spinner("Analyzing photo with Gemini Vision AI..."):
                    result = analyze_with_gemini(
                        images=[(reg_key, image_rgb)],
                        api_key=api_key,
                        model_name=model_name,
                        age=int(age),
                        sex=sex,
                        diet=diet,
                        symptoms=symptoms,
                        severe_or_persistent=severe_or_persistent,
                    )
                st.subheader("Screening Result")
                display_result(result, reg_key, model_name)
            except Exception as exc:
                st.error(f"Gemini screening failed: {exc}")
    else:
        st.subheader("Upload Photos for Any Combination of Regions")
        cols = st.columns(2)
        uploads = {}
        for idx, (reg_key, reg_label) in enumerate(REGION_LABELS.items()):
            with cols[idx % 2]:
                uploads[reg_key] = st.file_uploader(
                    f"{reg_label} (optional)", type=["jpg", "jpeg", "png"], key=f"up_{reg_key}"
                )

        if any(v is not None for v in uploads.values()):
            if not api_key:
                st.warning(
                    "Please add `GEMINI_API_KEY` in Streamlit Secrets (or paste it in the left sidebar) to analyze these photos."
                )
                return

            gem_images = [
                (reg_key, np.array(Image.open(up_file).convert("RGB")))
                for reg_key, up_file in uploads.items()
                if up_file is not None
            ]
            try:
                with st.spinner(f"Analyzing {len(gem_images)} photo(s) together with Gemini Vision AI..."):
                    result = analyze_with_gemini(
                        images=gem_images,
                        api_key=api_key,
                        model_name=model_name,
                        age=int(age),
                        sex=sex,
                        diet=diet,
                        symptoms=symptoms,
                        severe_or_persistent=severe_or_persistent,
                    )
                st.subheader(f"Combined Screening Result ({len(gem_images)} regions)")
                display_result(result, "multi_region", model_name)
            except Exception as exc:
                st.error(f"Gemini multi-region screening failed: {exc}")

    st.caption(f"Reminder: {DISCLAIMER_TEXT}")
    if HISTORY_CSV.exists():
        st.subheader("Progress Tracking Over Time")
        hist = pd.read_csv(HISTORY_CSV)
        st.dataframe(hist.tail(10), width="stretch")


if __name__ == "__main__":
    main()
