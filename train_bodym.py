"""
Train FitNaap's outline model on Amazon's BodyM dataset.     Run:  python train_bodym.py

Question: do the photo outlines help, compared with height, weight and gender alone?
Method and inputs are chosen by cross-validation on the training people only.
Each person has several photos, so all photos of one person stay on the same side.
The test sets contain different people and are only used at the end.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ai.silhouette import NAMES

ROOT = Path(__file__).resolve().parent
BASIC = ["height_cm", "weight_kg", "is_male"]
TARGETS = ["chest", "waist", "hips", "shoulder", "sleeve"]


def load(part):
    return pd.read_csv(ROOT / "data" / f"bodym_{part}.csv")


def errors(data, predicted):
    """Average error in inches. Every person counts once, however many photos they have."""
    miss = pd.DataFrame(np.abs(predicted - data[TARGETS].to_numpy()), columns=TARGETS)
    return miss.groupby(data["subject_id"].to_numpy()).mean().mean().round(2).to_dict()


def show(name, result):
    print(f"  {name:44}" + "".join(f"{result.get(t, float('nan')):>10.2f}" for t in TARGETS))


def main():
    train = load("train")
    tests = {"testA": load("testA"), "testB": load("testB")}
    for name, test in tests.items():
        shared = set(train.subject_id) & set(test.subject_id)
        print(f"{name}: {test.subject_id.nunique()} people, {len(shared)} also in training")
        assert not shared, "the test people must be new"
    print(f"train: {len(train)} photo pairs of {train.subject_id.nunique()} people")

    inputs = {"height+weight+gender": BASIC, "plus outlines": BASIC + NAMES}
    methods = {
        "ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 4, 13))),
        "forest": lambda: RandomForestRegressor(n_estimators=150, min_samples_leaf=5,
                                                max_features=0.4, random_state=42, n_jobs=4),
    }
    header = " " * 46 + "".join(f"{t:>10}" for t in TARGETS)

    print("\nCross-validation on training people, average error (inches)\n" + header)
    scores, fitted, held_out = {}, {}, {}
    for input_name, columns in inputs.items():
        for method, make in methods.items():
            predicted = cross_val_predict(make(), train[columns], train[TARGETS],
                                          groups=train["subject_id"], cv=GroupKFold(5))
            key = f"{method}, {input_name}"
            scores[key] = errors(train, predicted)
            held_out[key] = predicted
            fitted[key] = (make().fit(train[columns], train[TARGETS]), columns)
            show(key, scores[key])

    def pick(input_name):
        keys = [k for k in scores if k.endswith(input_name)]
        return min(keys, key=lambda k: np.mean(list(scores[k].values())))

    best, basic = pick("plus outlines"), pick("height+weight+gender")
    print(f"\nBest with outlines: {best}\nBest without: {basic}")

    # Safety rule for the app: the two models normally give similar answers. If they differ
    # more than they did for 99% of the training photos, the outline is probably wrong
    # (arms, loose clothes), so the model without outlines is used instead.
    max_gap = np.quantile(np.abs(held_out[best] - held_out[basic]), 0.99, axis=0)
    print("Largest normal difference (inches):", dict(zip(TARGETS, max_gap.round(1).tolist())))

    report = {"best": best, "cross_validation_error_in": scores, "test_error_in": {}}
    ansur = joblib.load(ROOT / "models" / "size_model.joblib")
    for name, test in tests.items():
        print(f"\n{name}: {test.subject_id.nunique()} new people, average error (inches)\n" + header)
        results = {k: errors(test, m.predict(test[c])) for k, (m, c) in fitted.items()}
        with_outline, without = (fitted[k][0].predict(test[fitted[k][1]]) for k in (best, basic))
        unreliable = (np.abs(with_outline - without) > max_gap).any(axis=1)
        results["best + safety rule (used in the app)"] = errors(
            test, np.where(unreliable[:, None], without, with_outline))
        print(f"  safety rule used on {unreliable.mean():.1%} of photos")
        old = np.full((len(test), len(TARGETS)), np.nan)
        old[:, :3] = ansur.predict(test[BASIC])
        results["first model (ANSUR II)"] = {
            k: v for k, v in errors(test, old).items() if not np.isnan(v)}
        for key, result in results.items():
            show(key, result)
        report["test_error_in"][name] = results

    joblib.dump({"with_outlines": fitted[best][0], "without_outlines": fitted[basic][0],
                 "max_gap": max_gap, "targets": TARGETS},
                ROOT / "models" / "bodym_model.joblib", compress=3)
    (ROOT / "models" / "bodym_accuracy.json").write_text(json.dumps(report, indent=2))
    print("\nSaved models/bodym_model.joblib and models/bodym_accuracy.json")


if __name__ == "__main__":
    main()
