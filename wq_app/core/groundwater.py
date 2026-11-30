"""Groundwater logic, ported from water_quality_simple.ipynb.

Nothing here imports Streamlit, so the same functions are used by
prepare_data.py (offline training) and by the app (prediction).
"""
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .common import STATE_FIPS, missing, to_py

RANDOM_STATE = 42
QUALITY_ORDER = ["Acceptable", "Marginal", "Exceeds"]
FEATURES = ["pH", "log_SC", "Temp_C", "log_depth", "log_hole_depth", "lat", "lon"]
RAW_INPUTS = ["pH", "SC", "Temp_C", "well_depth_ft", "hole_depth_ft", "lat", "lon"]
CLUSTER_COLS = ["pH", "SC", "Cl", "SO4", "Ca", "Alk"]

# (acceptable up to, marginal up to) - taste / acceptability limits, not health limits
LIMITS = {"TDS": (600, 1000), "Cl": (200, 250), "SO4": (250, 500)}
PH_LIMITS = ((6.5, 8.5), (6.0, 9.5))
LABELS = {"pH": "pH", "SC": "Specific conductivity", "Temp_C": "Temperature",
          "well_depth_ft": "Well depth", "hole_depth_ft": "Hole depth",
          "lat": "Latitude", "lon": "Longitude"}


# --------------------------------------------------------------------------
# Rule-based check (identical to the notebook)
# --------------------------------------------------------------------------
def score(x, ok, bad):
    if missing(x):
        return np.nan
    if x <= ok:
        return 0
    return 1 if x <= bad else 2


def ph_score(x):
    if missing(x):
        return np.nan
    if PH_LIMITS[0][0] <= x <= PH_LIMITS[0][1]:
        return 0
    return 1 if PH_LIMITS[1][0] <= x <= PH_LIMITS[1][1] else 2


def rule_check(ph, tds, cl, so4, min_measured=3):
    """Returns (class, [parameters that exceed])."""
    scores = {"pH": ph_score(ph),
              "TDS": score(tds, *LIMITS["TDS"]),
              "Cl": score(cl, *LIMITS["Cl"]),
              "SO4": score(so4, *LIMITS["SO4"])}
    s = pd.Series(scores, dtype=float)
    exceeding = list(s[s == 2].index)
    if s.max() == 2:
        return "Exceeds", exceeding
    if s.notna().sum() < min_measured:
        return "Not enough data", exceeding
    return ("Marginal" if s.max() == 1 else "Acceptable"), exceeding


def rule_table(ph, tds, cl, so4):
    """Per-parameter breakdown for display."""
    names = {0: "Acceptable", 1: "Marginal", 2: "Exceeds"}
    rows = [("pH", "", ph, "6.5 – 8.5", "6.0 – 9.5", ph_score(ph))]
    for key, label, unit, v in [("TDS", "TDS", "mg/L", tds),
                                ("Cl", "Chloride", "mg/L", cl),
                                ("SO4", "Sulfate", "mg/L", so4)]:
        ok, bad = LIMITS[key]
        rows.append((label, unit, v, f"≤ {ok:,}", f"≤ {bad:,}", score(v, ok, bad)))
    out = []
    for name, unit, v, ok, bad, sc in rows:
        out.append({"Parameter": name if not unit else f"{name} ({unit})",
                    "Your value": None if missing(v) else float(v),
                    "Acceptable": ok, "Marginal up to": bad,
                    "Status": "Not measured" if pd.isna(sc) else names[int(sc)]})
    return out


# --------------------------------------------------------------------------
# Data preparation (identical cleaning steps to the notebook)
# --------------------------------------------------------------------------
USECOLS = ["ActivityIdentifier", "ActivityStartDate", "MonitoringLocationName",
           "MonitoringLocationIdentifier", "HUCEightDigitCode", "StateCode",
           "LatitudeMeasure", "LongitudeMeasure",
           "WellDepthMeasure/MeasureValue", "WellHoleDepthMeasure/MeasureValue",
           "pH", "SC", "Temp_C", "TDS", "Cl", "SO4", "Ca", "Alk"]


def prepare_samples(csv_path):
    """Raw USGS file -> one clean row per sample with the `quality` label."""
    df = pd.read_csv(csv_path, usecols=USECOLS, low_memory=False)
    df = df.drop_duplicates("ActivityIdentifier").drop(columns="ActivityIdentifier")
    df = df.rename(columns={
        "LatitudeMeasure": "lat", "LongitudeMeasure": "lon",
        "HUCEightDigitCode": "watershed", "MonitoringLocationIdentifier": "site",
        "MonitoringLocationName": "site_name", "ActivityStartDate": "date",
        "WellDepthMeasure/MeasureValue": "well_depth_ft",
        "WellHoleDepthMeasure/MeasureValue": "hole_depth_ft"})
    df["state"] = df["StateCode"].map(lambda c: STATE_FIPS.get(int(c)) if pd.notna(c) else None)
    df = df.drop(columns="StateCode")

    # impossible values only (extreme brines are real and are kept)
    df.loc[~df["pH"].between(0, 14), "pH"] = np.nan
    df.loc[~df["Temp_C"].between(-2, 100), "Temp_C"] = np.nan

    res = [rule_check(p, t, c, s) for p, t, c, s in zip(df.pH, df.TDS, df.Cl, df.SO4)]
    df["quality"] = [r[0] for r in res]
    df["exceeding"] = [", ".join(r[1]) for r in res]
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# Machine-learning model
# --------------------------------------------------------------------------
def _make_model(m):
    # fill missing values (median, with "was missing" flags), scale, classify
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         StandardScaler(), m)


def _candidates():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "KNN": KNeighborsClassifier(15),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced",
                                                random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(200, min_samples_leaf=3,
                                                class_weight="balanced",
                                                random_state=RANDOM_STATE),
    }


def _model_frame(df):
    data = df[df["quality"].isin(QUALITY_ORDER)].dropna(subset=["pH", "SC"]).copy()
    data["log_SC"] = np.log10(data["SC"] + 1)
    data["log_depth"] = np.log10(data["well_depth_ft"] + 1)
    data["log_hole_depth"] = np.log10(data["hole_depth_ft"] + 1)
    return data


def train_quality_model(df, full_report=True):
    """Fit the notebook's model. Returns (bundle, metrics).

    full_report=False skips cross-validation of the other models (used by the
    in-app fallback, which only needs the final fitted pipeline).
    """
    data = _model_frame(df)
    X, y, groups = data[FEATURES], data["quality"], data["watershed"]

    train_i, test_i = next(GroupShuffleSplit(test_size=0.2, random_state=RANDOM_STATE)
                           .split(X, y, groups))
    X_train, X_test = X.iloc[train_i], X.iloc[test_i]
    y_train, y_test = y.iloc[train_i], y.iloc[test_i]
    g_train = groups.iloc[train_i]

    candidates = _candidates()
    if full_report:
        cv_f1 = {n: float(cross_val_score(_make_model(m), X_train, y_train, groups=g_train,
                                          cv=GroupKFold(5), scoring="f1_macro").mean())
                 for n, m in candidates.items()}
        best = max(cv_f1, key=cv_f1.get)
    else:
        cv_f1, best = {}, "Random Forest"

    model = _make_model(candidates[best]).fit(X_train, y_train)
    ranges = data[RAW_INPUTS].quantile([0.01, 0.99])
    bundle = {"model": model, "features": FEATURES, "best": best,
              "ranges": {c: (float(ranges[c].iloc[0]), float(ranges[c].iloc[1]))
                         for c in RAW_INPUTS},
              "sklearn_version": sklearn.__version__}
    if not full_report:
        return bundle, {}

    pred = model.predict(X_test)
    metrics = {
        "best_model": best, "cv_f1": cv_f1,
        "n_samples": len(data), "n_watersheds": int(groups.nunique()),
        "class_counts": y.value_counts().to_dict(),
        "missing_pct": (X.isna().mean() * 100).round(1).to_dict(),
        "report": classification_report(y_test, pred, output_dict=True),
        "train_f1": f1_score(y_train, model.predict(X_train), average="macro"),
        "test_f1": f1_score(y_test, pred, average="macro"),
        "test_accuracy": float((pred == y_test.values).mean()),
        "roc_auc": roc_auc_score(y_test, model.predict_proba(X_test),
                                 multi_class="ovr", labels=model.classes_),
        "confusion": {"labels": QUALITY_ORDER,
                      "matrix": confusion_matrix(y_test, pred, labels=QUALITY_ORDER)},
    }

    # feature importance (Random Forest / Decision Tree only)
    try:
        names = model[:-1].get_feature_names_out()
        imp = model[-1].feature_importances_
        metrics["importance"] = dict(zip(names, imp))
    except Exception:
        metrics["importance"] = {}

    # rules vs machine learning on test samples that have TDS (notebook section 5)
    test = data.iloc[test_i]
    test = test[test["TDS"].notna()]
    rule = np.array([rule_check(p, t, None, None, min_measured=0)[0]
                     for p, t in zip(test.pH, test.TDS)])
    ml = model.predict(test[FEATURES])
    truth = test["quality"].values
    metrics["rule_vs_ml"] = {
        "n": len(test),
        "rule_accuracy": float((rule == truth).mean()), "rule_f1": f1_score(truth, rule, average="macro"),
        "ml_accuracy": float((ml == truth).mean()), "ml_f1": f1_score(truth, ml, average="macro"),
        "agreement": float((rule == ml).mean()),
    }
    return bundle, to_py(metrics)


# --------------------------------------------------------------------------
# Clustering (K-Means on pH, SC, Cl, SO4, Ca, Alk; log scale; standardised)
# --------------------------------------------------------------------------
def _cluster_matrix(df):
    Z = df[CLUSTER_COLS].astype(float).copy()
    Z[CLUSTER_COLS[1:]] = np.log10(Z[CLUSTER_COLS[1:]] + 1)
    return Z


def fit_clusters(df, full_report=True):
    """Returns (cluster_bundle, df_with_cluster_columns, metrics)."""
    df = df.drop(columns=["cluster", "PC1", "PC2"], errors="ignore")
    c = df.dropna(subset=CLUSTER_COLS).copy()
    scaler = StandardScaler().fit(_cluster_matrix(c))
    Z = scaler.transform(_cluster_matrix(c))
    pca = PCA(2).fit(Z)

    sil = {}
    for k in range(2, 7):
        lab = KMeans(k, n_init=10, random_state=RANDOM_STATE).fit_predict(Z)
        sil[k] = float(silhouette_score(Z, lab, sample_size=3000, random_state=RANDOM_STATE))
    k = max(sil, key=sil.get)
    km = KMeans(k, n_init=10, random_state=RANDOM_STATE).fit(Z)

    bundle = {"scaler": scaler, "pca": pca, "kmeans": km, "k": k,
              "sklearn_version": sklearn.__version__}
    p = pca.transform(Z)
    c["cluster"] = km.labels_
    c["PC1"], c["PC2"] = p[:, 0], p[:, 1]
    out = df.join(c[["cluster", "PC1", "PC2"]])

    metrics = {"silhouette": sil, "k": k, "n_clustered": len(c),
               "pca_variance": pca.explained_variance_ratio_}
    return bundle, out, to_py(metrics)


def _relabel(cb, label):
    """Apply the optional label map created when clusters are re-fitted at run time."""
    return cb.get("label_map", {}).get(label, label)


def assign_cluster(cb, ph, sc, cl, so4, ca, alk):
    """Cluster + PCA position of a single sample, or None if a value is missing."""
    vals = [ph, sc, cl, so4, ca, alk]
    if any(missing(v) for v in vals):
        return None
    row = pd.DataFrame([vals], columns=CLUSTER_COLS, dtype=float)
    Z = cb["scaler"].transform(_cluster_matrix(row))
    p = cb["pca"].transform(Z)[0]
    return {"cluster": _relabel(cb, int(cb["kmeans"].predict(Z)[0])), "PC1": float(p[0]), "PC2": float(p[1])}


# --------------------------------------------------------------------------
# Prediction for one new sample (port of check_water)
# --------------------------------------------------------------------------
def predict_sample(bundle, ph=None, sc=None, temp=None, tds=None, cl=None, so4=None,
                   well_depth_ft=None, hole_depth_ft=None, lat=None, lon=None):
    """Rule result + ML result, reported separately, with warnings.

    Units: SC uS/cm (25 C), temp C, tds/cl/so4 mg/L, depths feet, lat/lon degrees.
    """
    rule, exceeding = rule_check(ph, tds, cl, so4)
    out = {"rule": rule, "exceeding": exceeding, "ml": None, "probabilities": None,
           "warnings": [], "not_given": []}
    if missing(ph) or missing(sc):
        out["warnings"].append("The machine-learning model needs pH and specific conductivity.")
        return out

    inputs = {"pH": ph, "SC": sc, "Temp_C": temp, "well_depth_ft": well_depth_ft,
              "hole_depth_ft": hole_depth_ft, "lat": lat, "lon": lon}
    out["not_given"] = [k for k, v in inputs.items() if missing(v)]
    for name, v in inputs.items():
        lo, hi = bundle["ranges"][name]
        if not missing(v) and not lo <= v <= hi:
            out["warnings"].append(
                f"{LABELS[name]} = {v:g} is outside the typical training range "
                f"({lo:g} – {hi:g}); the prediction is less reliable.")

    def nan(v):
        return np.nan if missing(v) else float(v)

    row = {"pH": float(ph), "log_SC": np.log10(float(sc) + 1), "Temp_C": nan(temp),
           "log_depth": np.log10(nan(well_depth_ft) + 1),
           "log_hole_depth": np.log10(nan(hole_depth_ft) + 1),
           "lat": nan(lat), "lon": nan(lon)}
    x = pd.DataFrame([row])[bundle["features"]]
    prob = bundle["model"].predict_proba(x)[0]
    classes = list(bundle["model"].classes_)
    out["ml"] = classes[int(np.argmax(prob))]
    out["probabilities"] = {c: float(p) for c, p in zip(classes, prob)}
    return out
