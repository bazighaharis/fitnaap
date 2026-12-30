"""
Brand size matching with pandas.

Each brand's size chart lives in data/brand_sizes.csv as a table:
brand, size, chest_min, chest_max  (inches)

We read the table and pick the size whose chest range fits the user.
"""

from pathlib import Path

import pandas as pd

CHART_FILE = Path(__file__).resolve().parent.parent / "data" / "brand_sizes.csv"


def load_charts():
    return pd.read_csv(CHART_FILE)


def brands():
    return sorted(load_charts()["brand"].unique())


def recommend(brand, chest):
    """Return (size, note) for one brand."""
    chart = load_charts()
    chart = chart[chart["brand"] == brand].sort_values("chest_min")
    if chart.empty:
        return None, "No size chart for this brand yet."

    fits = chart[(chart["chest_min"] <= chest) & (chart["chest_max"] >= chest)]
    if not fits.empty:
        return fits.iloc[0]["size"], "Fits your chest measurement."

    if chest < chart.iloc[0]["chest_min"]:
        return chart.iloc[0]["size"], "Smallest size available; it may be a little loose."
    return chart.iloc[-1]["size"], "Largest size available; it may be a little tight."
