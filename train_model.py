"""
Train FitNaap's own AI model.     Run:  python train_model.py

Input :  height, weight, gender
Output:  chest, waist, hips
Data  :  ANSUR II, real measurements of about 6,000 adults (US Army personnel)
         https://www.openlab.psu.edu/ansur2/

Steps:
1. Load the data and hide 20% of the people (the test set).
2. Compare models on the other 80% with 5-fold cross-validation.
3. Train the best one on that 80% and test it once on the hidden 20%.
4. Save the model and its accuracy in models/.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split

ROOT = Path(__file__).resolve().parent
FEATURES = ["height_cm", "weight_kg", "is_male"]
TARGETS = ["chest", "waist", "hips"]  # inches
MM_PER_INCH = 25.4


def load_data():
    tables = []
    for filename, is_male in (("ansur2_male.csv", 1), ("ansur2_female.csv", 0)):
        raw = pd.read_csv(ROOT / "data" / filename, encoding="latin-1")
        tables.append(pd.DataFrame({
            "height_cm": raw["stature"] / 10,        # the file is in millimetres
            "weight_kg": raw["weightkg"] / 10,       # the file is in kg x 10
            "is_male": is_male,
            "chest": raw["chestcircumference"] / MM_PER_INCH,
            "waist": raw["waistcircumference"] / MM_PER_INCH,
            "hips": raw["buttockcircumference"] / MM_PER_INCH,
        }))
    return pd.concat(tables, ignore_index=True)


def main():
    data = load_data()
    print(f"People: {len(data)}  (men {int(data.is_male.sum())}, women {int((data.is_male == 0).sum())})")

    train, test = train_test_split(data, test_size=0.2, random_state=42, stratify=data["is_male"])

    models = {
        "Always guess the average": DummyRegressor(),
        "Linear regression": LinearRegression(),
        "Random forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=10, random_state=42, n_jobs=4),
    }
    print("\nAverage error in 5-fold cross-validation (inches):")
    cv_error = {}
    for name, model in models.items():
        scores = cross_val_score(model, train[FEATURES], train[TARGETS], cv=5,
                                 scoring="neg_mean_absolute_error")
        cv_error[name] = round(float(-scores.mean()), 3)
        print(f"  {name:26} {cv_error[name]:.3f}")

    best = min(cv_error, key=cv_error.get)
    model = models[best].fit(train[FEATURES], train[TARGETS])
    predicted = model.predict(test[FEATURES])

    print(f"\nBest model: {best}\nResults on {len(test)} people it has never seen:")
    results = {}
    for i, name in enumerate(TARGETS):
        real, guess = test[name].to_numpy(), predicted[:, i]
        results[name] = {
            "average_error_in": round(float(mean_absolute_error(real, guess)), 2),
            "within_2_in_percent": round(float((np.abs(real - guess) <= 2).mean() * 100), 1),
            "r2": round(float(r2_score(real, guess)), 3),
        }
        r = results[name]
        print(f"  {name:6} average error {r['average_error_in']} in | "
              f"within 2 in: {r['within_2_in_percent']}% | R2 {r['r2']}")

    joblib.dump(model, ROOT / "models" / "size_model.joblib", compress=3)
    (ROOT / "models" / "accuracy.json").write_text(json.dumps({
        "best_model": best, "trained_on": len(train), "tested_on": len(test),
        "cross_validation_error_in": cv_error, "test_results": results}, indent=2))
    print("\nSaved models/size_model.joblib and models/accuracy.json")


if __name__ == "__main__":
    main()
