"""
FitNaap's own trained model (trained by train_bodym.py on Amazon's BodyM dataset).

Input : body outlines from the two photos + height, weight, gender
Output: chest, waist, hips, shoulder, sleeve in inches

If the outlines look unreliable (arms, loose clothes), the answer comes from a
second trained model that uses height, weight and gender only.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ai import silhouette

_MODELS = Path(__file__).resolve().parent.parent / "models"
_saved = joblib.load(_MODELS / "bodym_model.joblib")
_first_model = joblib.load(_MODELS / "size_model.joblib")
FIRST_MODEL_TARGETS = ("chest", "waist", "hips")


def first_model(height_cm, weight_kg, gender):
    """Our first model (random forest on ANSUR II, no photos). Shown for comparison only."""
    person = pd.DataFrame([{"height_cm": height_cm, "weight_kg": weight_kg,
                            "is_male": int(gender == "male")}])
    values = _first_model.predict(person)[0]
    return {name: round(float(v), 1) for name, v in zip(FIRST_MODEL_TARGETS, values)}


# BodyM measures shoulder and sleeve differently from a darzi (its numbers are smaller).
# Correction = darzi's tape / model's answer. Calibrated on 1 person only: update these
# with the average of several people when more tape measurements are available.
DARZI_CORRECTION = {"shoulder": 18.5 / 14.9, "sleeve": 24.0 / 19.7}


def final_sizes(camera, model):
    """The sizes shown to the user: our trained model, and the camera for length only."""
    sizes = {name: model[name] for name in ("chest", "waist", "hips")}
    for name, factor in DARZI_CORRECTION.items():
        sizes[name] = round(model[name] * factor, 1)
    sizes["length"] = camera["length"]
    return sizes


def estimate(front_mask, side_mask, height_cm, weight_kg, gender):
    """Returns {"chest", "waist", "hips", "shoulder", "sleeve", "used_photos"}.
    Shoulder and sleeve follow BodyM's definition, which is smaller than a darzi's."""
    basic = {"height_cm": height_cm, "weight_kg": weight_kg, "is_male": int(gender == "male")}
    answer = _saved["without_outlines"].predict(pd.DataFrame([basic]))[0]
    used_photos = False

    widths = silhouette.features(front_mask, side_mask, height_cm)
    if widths is not None:
        person = pd.DataFrame([{**basic, **dict(zip(silhouette.NAMES, widths))}])
        with_outlines = _saved["with_outlines"].predict(person)[0]
        if (np.abs(with_outlines - answer) <= _saved["max_gap"]).all():
            answer, used_photos = with_outlines, True

    values = {name: round(float(v), 1) for name, v in zip(_saved["targets"], answer)}
    return {**values, "used_photos": used_photos}
