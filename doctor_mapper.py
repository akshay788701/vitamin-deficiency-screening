"""Rule-based doctor recommendation engine refined by optional user profile and symptoms."""

from __future__ import annotations

from dataclasses import dataclass, field

from .thresholds import ScreeningDecision

DISCLAIMER_TEXT = "This is a screening aid, not a diagnosis."


@dataclass
class UserProfile:
    """Optional user-provided context to refine specialist recommendations."""

    age: int | None = None
    sex: str | None = None  # "female", "male", "other"
    diet: str | None = None  # "omnivore", "vegetarian", "vegan", "restricted"
    region: str = "eye_conjunctiva"
    symptoms: list[str] = field(default_factory=list)
    severe_or_persistent: bool = False


@dataclass
class DoctorRecommendation:
    """Structured clinical routing suggestion with rationale and mandatory disclaimer."""

    primary_doctor: str
    secondary_specialists: list[str] = field(default_factory=list)
    urgency_note: str = ""
    rationale: list[str] = field(default_factory=list)
    disclaimer: str = DISCLAIMER_TEXT


def recommend_doctor(
    decision: ScreeningDecision,
    profile: UserProfile | None = None,
) -> DoctorRecommendation:
    """Map screening output + optional user symptoms/demographics to the right specialist."""
    profile = profile or UserProfile()
    symptoms_norm = {s.strip().lower() for s in profile.symptoms}

    eye_symptom_keys = {
        "vision_changes",
        "eye_pain",
        "eye_redness",
        "blurred_vision",
        "photophobia",
    }
    neuro_symptom_keys = {
        "numbness",
        "tingling",
        "balance_problems",
        "pins_and_needles",
        "weakness",
    }
    mouth_symptom_keys = {
        "glossitis",
        "mouth_ulcers",
        "sore_tongue",
        "cracked_lip_corners",
    }
    severe_anemia_keys = {
        "shortness_of_breath",
        "chest_pain",
        "fainting",
        "dizziness",
        "severe_fatigue",
        "palpitations",
    }
    derm_symptom_keys = {"hair_loss", "brittle_nails", "skin_rash", "dry_scaly_skin"}

    secondary: list[str] = []
    rationale: list[str] = []
    urgency_note = ""

    if symptoms_norm & eye_symptom_keys:
        secondary.append("Ophthalmologist")
        rationale.append(
            "Reported eye symptoms (vision changes, pain, or redness) warrant an eye exam by an Ophthalmologist."
        )

    if (symptoms_norm & mouth_symptom_keys) or (
        profile.region == "tongue" and decision.status != "normal"
    ):
        secondary.append("Dentist")
        rationale.append(
            "Tongue or oral mucosal findings (such as glossitis or ulcers) can be evaluated by a Dentist or General Physician."
        )

    detected = decision.detected_deficiencies
    is_severe = profile.severe_or_persistent or bool(symptoms_norm & severe_anemia_keys)

    if decision.status in {"uncertain", "out_of_scope"}:
        primary = "General Physician"
        rationale.append(
            "Because the image result is low-confidence or out of scope, a General Physician should guide blood testing."
        )
    elif len(detected) > 1:
        primary = "General Physician"
        rationale.append(
            "Multiple possible deficiencies were flagged; start with a General Physician for a comprehensive panel."
        )
    elif decision.status == "normal":
        if symptoms_norm & eye_symptom_keys:
            primary = "Ophthalmologist"
        elif symptoms_norm & derm_symptom_keys:
            primary = "Dermatologist"
        elif symptoms_norm & neuro_symptom_keys:
            primary = "Neurologist"
        elif symptoms_norm:
            primary = "General Physician"
            rationale.append(
                "No visible signs were detected in the photo, but consult a General Physician regarding your reported symptoms."
            )
        else:
            primary = "No specialist visit needed"
            rationale.append(
                "No visible deficiency signs detected. Only consult a General Physician if you develop symptoms."
            )
    else:
        finding = decision.primary_finding
        if finding == "iron":
            primary = "General Physician"
            rationale.append(
                "Pallor / possible iron deficiency is initially evaluated by a General Physician with CBC and ferritin tests."
            )
            if is_severe:
                secondary.append("Hematologist")
                rationale.append(
                    "Severe or persistent anemia signs warrant follow-up with a Hematologist."
                )
        elif finding in {"b12", "folate"}:
            primary = "General Physician"
            secondary.append("Hematologist")
            rationale.append(
                "Suspected B12 or folate deficiency is managed by a General Physician or Hematologist."
            )
            if symptoms_norm & neuro_symptom_keys:
                secondary.append("Neurologist")
                rationale.append(
                    "Reported numbness, tingling, or balance problems require evaluation by a Neurologist."
                )
        elif finding == "zinc_biotin":
            primary = "Dermatologist"
            rationale.append(
                "Zinc or biotin signs (or skin/nail changes) are best assessed by a Dermatologist."
            )
        elif finding == "vitamin_a":
            primary = "Ophthalmologist"
            secondary.append("General Physician")
            rationale.append(
                "Possible ocular surface / Bitot's spot signs (Vitamin A) should be examined promptly by an Ophthalmologist."
            )
        else:
            primary = "General Physician"

    if symptoms_norm & derm_symptom_keys and primary != "Dermatologist":
        secondary.append("Dermatologist")

    if profile.diet in {"vegan", "vegetarian"} and (
        "iron" in detected or "b12" in detected
    ):
        rationale.append(
            f"A {profile.diet} diet increases risk of vitamin B12 and iron depletion; ask your clinician to test both."
        )

    if profile.sex == "female" and profile.age is not None and 15 <= profile.age <= 50:
        if "iron" in detected:
            rationale.append(
                "Iron-deficiency anemia is especially common in women of reproductive age; discuss ferritin and menstrual iron loss with your doctor."
            )

    if profile.age is not None and profile.age >= 60:
        rationale.append(
            "In adults aged 60+, clinicians often screen vitamin B12 alongside iron/CBC due to reduced absorption."
        )

    if symptoms_norm & {"chest_pain", "fainting", "shortness_of_breath"}:
        urgency_note = (
            "Seek prompt medical attention if you have chest pain, fainting, or severe shortness of breath."
        )

    clean_secondary: list[str] = []
    for sp in secondary:
        if sp != primary and sp not in clean_secondary:
            clean_secondary.append(sp)

    return DoctorRecommendation(
        primary_doctor=primary,
        secondary_specialists=clean_secondary,
        urgency_note=urgency_note,
        rationale=rationale,
        disclaimer=DISCLAIMER_TEXT,
    )
