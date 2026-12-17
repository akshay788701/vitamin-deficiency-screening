"""Multimodal Gemini Vision screening module for Eye, Tongue, Nails, and Skin photos."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
from typing import Sequence

import numpy as np
from PIL import Image

from src.inference.doctor_mapper import DISCLAIMER_TEXT, UserProfile


@dataclass
class GeminiScreeningResult:
    """Structured result returned by Gemini multimodal vitamin deficiency screening."""

    status: str  # "likely" | "possible" | "uncertain" | "normal" | "out_of_scope"
    primary_deficiency: str
    suspected_deficiencies: list[str] = field(default_factory=list)
    confidence_percent: float = 0.0
    visual_observations: list[str] = field(default_factory=list)
    summary_message: str = ""
    recommended_blood_tests: list[str] = field(default_factory=list)
    primary_doctor: str = "General Physician"
    secondary_specialists: list[str] = field(default_factory=list)
    urgency_note: str = ""
    doctor_rationale: list[str] = field(default_factory=list)
    disclaimer: str = DISCLAIMER_TEXT
    model_used: str = "gemini-2.5-flash"


REGION_GUIDANCE = {
    "eye_conjunctiva": (
        "Eye (lower palpebral conjunctiva / ocular surface): Check for conjunctival pallor (iron/anemia, B12, folate), "
        "Bitot's spots or foamy white/dry conjunctival patches (Vitamin A deficiency), corneal/scleral changes, or "
        "angular/ocular signs (Vitamin B2/riboflavin). Note if the image is blurry, too dark, or not an eye."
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
    "multi_region": (
        "Multi-region clinical screening across the provided body-part photos (eye, tongue, nails, and/or skin). "
        "Synthesize signs across all uploaded regions together."
    ),
}


def resolve_gemini_api_key(explicit_key: str | None = None) -> str | None:
    """Resolve Gemini API key from explicit input or environment variables."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    return None


def _extract_json_object(raw_text: str) -> dict:
    """Parse JSON from Gemini response, stripping optional markdown fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    return json.loads(cleaned)


def analyze_with_gemini(
    images: Sequence[tuple[str, np.ndarray]],
    api_key: str,
    profile: UserProfile | None = None,
    model_name: str = "gemini-2.5-flash",
) -> GeminiScreeningResult:
    """Send 1 or more (region_key, rgb_array) images to Gemini for vitamin deficiency screening.

    Args:
        images: List of `(region_key, image_rgb_uint8)` tuples.
        api_key: Google Gemini API key.
        profile: Optional `UserProfile` with age, sex, diet, symptoms, and severity.
        model_name: Gemini model ID (default: `gemini-2.5-flash`).
    """
    if not images:
        raise ValueError("At least one image must be provided for Gemini screening.")

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "The 'google-genai' package is not installed. Run: pip install google-genai"
        ) from exc

    profile = profile or UserProfile(region=images[0][0])
    region_keys = [r for r, _ in images]
    guidance_lines = [
        f"- {r}: {REGION_GUIDANCE.get(r, REGION_GUIDANCE['multi_region'])}"
        for r in region_keys
    ]

    profile_lines = []
    if profile.age is not None:
        profile_lines.append(f"Age: {profile.age}")
    if profile.sex:
        profile_lines.append(f"Sex: {profile.sex}")
    if profile.diet:
        profile_lines.append(f"Diet: {profile.diet}")
    if profile.symptoms:
        profile_lines.append(f"Reported symptoms: {', '.join(profile.symptoms)}")
    if profile.severe_or_persistent:
        profile_lines.append("User marked symptoms as severe or persistent.")
    profile_block = "\n".join(profile_lines) if profile_lines else "No extra profile details provided."

    prompt = f"""You are a medical-screening visual assistant (not a diagnostic tool).
Analyze the attached body-part image(s) for visible signs associated with vitamin or mineral deficiencies.

Target region(s) and visual signs to evaluate:
{chr(10).join(guidance_lines)}

User context:
{profile_block}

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
        pil_img = Image.fromarray(img_rgb.astype(np.uint8))
        contents.append(f"Image for region: {reg_key}")
        contents.append(pil_img)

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

    data = _extract_json_object(raw_text)
    status = str(data.get("status", "uncertain")).strip().lower()
    if status not in {"likely", "possible", "uncertain", "normal", "out_of_scope"}:
        status = "uncertain"

    return GeminiScreeningResult(
        status=status,
        primary_deficiency=str(data.get("primary_deficiency", "Undetermined")),
        suspected_deficiencies=[str(x) for x in data.get("suspected_deficiencies", [])],
        confidence_percent=float(data.get("confidence_percent", 0.0)),
        visual_observations=[str(x) for x in data.get("visual_observations", [])],
        summary_message=str(data.get("summary_message", "")),
        recommended_blood_tests=[str(x) for x in data.get("recommended_blood_tests", [])],
        primary_doctor=str(data.get("primary_doctor", "General Physician")),
        secondary_specialists=[str(x) for x in data.get("secondary_specialists", [])],
        urgency_note=str(data.get("urgency_note", "") or ""),
        doctor_rationale=[str(x) for x in data.get("doctor_rationale", [])],
        disclaimer=DISCLAIMER_TEXT,
        model_used=model_name,
    )
