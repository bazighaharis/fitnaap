"""
Turn one part of BodyM into a table: one row per photo pair.
Run:  python bodym_features.py <folder> train|testA|testB
Writes data/bodym_<part>.csv
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import pandas as pd

from ai import silhouette

CM_PER_INCH = 2.54
TARGETS = {"chest": "chest", "waist": "waist", "hips": "hip",
           "shoulder": "shoulder-breadth", "sleeve": "arm-length"}


def main():
    folder, part = Path(sys.argv[1]) / sys.argv[2], sys.argv[2]
    people = pd.read_csv(folder / "hwg_metadata.csv").merge(
        pd.read_csv(folder / "measurements.csv"), on="subject_id", validate="one_to_one")
    pairs = pd.read_csv(folder / "subject_to_photo_map.csv").merge(people, on="subject_id")

    def one(row):
        name = f"{row['photo_id']}.png"
        front = cv2.imread(str(folder / "mask" / name), cv2.IMREAD_GRAYSCALE)
        side = cv2.imread(str(folder / "mask_left" / name), cv2.IMREAD_GRAYSCALE)
        if front is None or side is None:
            return None
        widths = silhouette.features(front > 127, side > 127, row["height_cm"])
        if widths is None:
            return None
        return {"subject_id": row["subject_id"], "height_cm": row["height_cm"],
                "weight_kg": row["weight_kg"], "is_male": int(row["gender"] == "male"),
                **{k: round(v, 2) for k, v in zip(silhouette.NAMES, widths)},
                **{k: round(row[col] / CM_PER_INCH, 2) for k, col in TARGETS.items()}}

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(one, pairs.to_dict("records")))
    table = pd.DataFrame([r for r in rows if r])
    out = Path(__file__).resolve().parent / "data" / f"bodym_{part}.csv"
    table.to_csv(out, index=False)
    print(f"{part}: {len(table)} photo pairs of {table.subject_id.nunique()} people "
          f"({len(rows) - len(table)} unusable) -> {out.name}")


if __name__ == "__main__":
    main()
