"""
Export our trained models to models/web_models.json, so the browser version
(index.html on GitHub Pages) can use them without a server.
Run after training:  python export_web_models.py
"""

import json
from pathlib import Path

import joblib

from ai.predict import DARZI_CORRECTION
from ai.silhouette import LEVELS

MODELS = Path(__file__).resolve().parent / "models"


def linear(pipeline):
    """Scaling + ridge regression, combined into one weight per input."""
    scaler, ridge = pipeline[0], pipeline[-1]
    weights = ridge.coef_ / scaler.scale_
    return {"weights": weights.tolist(),
            "intercept": (ridge.intercept_ - weights @ scaler.mean_).tolist()}


def forest(model):
    trees = []
    for estimator in model.estimators_:
        t = estimator.tree_
        # A question: [input number, limit, next if <= limit, next if above].  An answer: [chest, waist, hips]
        trees.append([
            [round(float(v), 2) for v in t.value[i, :, 0]] if t.children_left[i] < 0 else
            [int(t.feature[i]), round(float(t.threshold[i]), 4), int(t.children_left[i]), int(t.children_right[i])]
            for i in range(t.node_count)])
    return trees


def main():
    bodym = joblib.load(MODELS / "bodym_model.joblib")
    data = {
        "targets": bodym["targets"],
        "levels": LEVELS.tolist(),
        "with_outlines": linear(bodym["with_outlines"]),
        "without_outlines": linear(bodym["without_outlines"]),
        "max_gap": bodym["max_gap"].tolist(),
        "darzi_correction": DARZI_CORRECTION,
        "forest": forest(joblib.load(MODELS / "size_model.joblib")),
    }
    out = MODELS / "web_models.json"
    out.write_text(json.dumps(data, separators=(",", ":")))
    print(f"Saved {out.name}: {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
