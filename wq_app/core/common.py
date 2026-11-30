"""Shared helpers: paths, constants, JSON conversion, cluster descriptions."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

STATE_FIPS = {
    1: "Alabama", 2: "Alaska", 4: "Arizona", 5: "Arkansas", 6: "California",
    8: "Colorado", 9: "Connecticut", 10: "Delaware", 11: "District of Columbia",
    12: "Florida", 13: "Georgia", 15: "Hawaii", 16: "Idaho", 17: "Illinois",
    18: "Indiana", 19: "Iowa", 20: "Kansas", 21: "Kentucky", 22: "Louisiana",
    23: "Maine", 24: "Maryland", 25: "Massachusetts", 26: "Michigan",
    27: "Minnesota", 28: "Mississippi", 29: "Missouri", 30: "Montana",
    31: "Nebraska", 32: "Nevada", 33: "New Hampshire", 34: "New Jersey",
    35: "New Mexico", 36: "New York", 37: "North Carolina", 38: "North Dakota",
    39: "Ohio", 40: "Oklahoma", 41: "Oregon", 42: "Pennsylvania",
    44: "Rhode Island", 45: "South Carolina", 46: "South Dakota",
    47: "Tennessee", 48: "Texas", 49: "Utah", 50: "Vermont", 51: "Virginia",
    53: "Washington", 54: "West Virginia", 55: "Wisconsin", 56: "Wyoming",
}


def missing(v):
    """True for None / NaN."""
    return v is None or bool(pd.isna(v))


def to_py(o):
    """Make numpy / pandas objects JSON-serialisable."""
    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_py(o.tolist())
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if np.isnan(f) else f
    return o


def reference_stats(df, columns):
    """min / 1st pct / median / 99th pct / max of each column (for UI defaults)."""
    out = {}
    for c in columns:
        s = df[c].dropna()
        out[c] = {"min": s.min(), "p01": s.quantile(0.01), "median": s.median(),
                  "p99": s.quantile(0.99), "max": s.max(), "n": int(len(s))}
    return to_py(out)


def describe_cluster(profile, overall, labels, ph_name="pH", temp_name=None, units=None):
    """Plain-English description of a cluster from its median values.

    profile / overall: dict parameter -> median value (cluster / all samples).
    labels: parameter -> readable name used in the text.
    """
    parts = []
    units = units or {}
    for p, label in labels.items():
        v, o = profile.get(p), overall.get(p)
        if v is None or o is None or pd.isna(v) or pd.isna(o):
            continue
        if p == ph_name:
            if v - o >= 0.4:
                parts.append(f"more alkaline (pH {v:.1f})")
            elif o - v >= 0.4:
                parts.append(f"more acidic (pH {v:.1f})")
        elif p == temp_name:
            if v - o >= 3:
                parts.append(f"warmer ({v:.0f} °C)")
            elif o - v >= 3:
                parts.append(f"cooler ({v:.0f} °C)")
        else:
            ratio = (v + 1) / (o + 1)
            if ratio >= 2:
                parts.append(f"high {label} ({v:,.0f} {units.get(p, '')})".replace(" )", ")"))
            elif ratio <= 0.5:
                parts.append(f"low {label} ({v:,.0f} {units.get(p, '')})".replace(" )", ")"))
    if not parts:
        return "Close to the overall median for every clustering parameter."
    text = ", ".join(parts)
    return text[0].upper() + text[1:] + "."


def align_labels(new, old):
    """Map re-fitted cluster numbers onto the stored numbering (majority overlap)."""
    both = pd.DataFrame({"new": new, "old": old}).dropna()
    return {int(n): int(g["old"].mode().iloc[0]) for n, g in both.groupby("new")}
