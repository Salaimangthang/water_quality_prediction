"""Surface-water logic, ported from water_quality_surface_refactored.ipynb.

Nothing here imports Streamlit (used by prepare_data.py and by the app).
"""
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             silhouette_score)
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit,
                                     StratifiedGroupKFold, cross_val_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .common import missing, to_py

RANDOM_STATE = 42
FEATURES = ["pH", "log_SC", "Temp"]
TARGETS = ["low_DO", "high_turbidity"]
NUMERIC = ["pH", "Temp", "SC", "TDS", "Salinity", "ORP", "DO", "Turbidity"]
N_CLUSTERS = 3          # chosen in the notebook from the silhouette scores
DO_LIMIT = 5.0          # mg/L: below this = low dissolved oxygen
TURBIDITY_LIMIT = 5.0   # NTU: above this = high turbidity
PH_RANGE = (6.5, 8.5)
TDS_LIMIT = 600.0

USECOLS = ["ActivityIdentifier", "OrganizationIdentifier",
           "MonitoringLocationIdentifier", "ActivityStartDate",
           "ActivityLocation/LatitudeMeasure", "ActivityLocation/LongitudeMeasure",
           "CharacteristicName", "ResultMeasureValue", "ResultMeasure/MeasureUnitCode"]

# column: (name in the file, {accepted unit: factor to convert to target unit})
PARAMETERS = {
    "pH":        ("pH", {"": 1, "std units": 1, "mole/l": 1}),
    "Temp":      ("Temperature, water", {"deg c": 1, "deg": 1, "": 1}),
    "SC":        ("Specific conductance", {"us/cm @25c": 1, "us/cm": 1, "ms/cm": 1000}),
    "TDS":       ("Total dissolved solids", {"mg/l": 1, "ppm": 1, "g/l": 1000}),
    "Salinity":  ("Salinity", {"ppt": 1, "ppth": 1, "pss": 1}),
    "ORP":       ("Oxidation reduction potential (ORP)", {"mv": 1}),
    "DO":        ("Dissolved oxygen (DO)", {"mg/l": 1, "ppm": 1}),
    "Turbidity": ("Turbidity", {"fnu": 1, "ntu": 1, "ntru": 1}),
}


# --------------------------------------------------------------------------
# Data preparation
# --------------------------------------------------------------------------
def prepare_samples(csv_path):
    """Water Quality Portal long file -> one row per sample (wide)."""
    raw = pd.read_csv(csv_path, usecols=USECOLS, low_memory=False)
    long = raw.rename(columns={"ResultMeasureValue": "value",
                               "ResultMeasure/MeasureUnitCode": "unit"})
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    long["unit"] = long["unit"].fillna("").astype(str).str.lower()

    cols = {}
    for name, (characteristic, factors) in PARAMETERS.items():
        sub = long[long["CharacteristicName"] == characteristic]
        sub = sub[sub["unit"].isin(factors.keys())].copy()
        sub["value"] = sub["value"] * sub["unit"].map(factors)
        cols[name] = sub.groupby("ActivityIdentifier")["value"].median()
    wide = pd.DataFrame(cols)

    info = raw.drop_duplicates("ActivityIdentifier").set_index("ActivityIdentifier")
    info = info.rename(columns={"MonitoringLocationIdentifier": "station",
                                "OrganizationIdentifier": "org",
                                "ActivityLocation/LatitudeMeasure": "lat",
                                "ActivityLocation/LongitudeMeasure": "lon",
                                "ActivityStartDate": "date"})
    wide = wide.join(info[["station", "org", "lat", "lon", "date"]])

    # physically impossible values -> NaN (extreme but possible values are kept)
    wide.loc[~wide["pH"].between(0, 14), "pH"] = np.nan
    wide.loc[~wide["Temp"].between(-2, 50), "Temp"] = np.nan
    wide.loc[wide["SC"] <= 0, "SC"] = np.nan
    wide.loc[~wide["DO"].between(0, 25), "DO"] = np.nan
    wide.loc[wide["Turbidity"] < 0, "Turbidity"] = np.nan
    wide.loc[wide["TDS"] < 0, "TDS"] = np.nan

    wide["low_DO"] = (wide["DO"] < DO_LIMIT).astype(float)
    wide.loc[wide["DO"].isna(), "low_DO"] = np.nan
    wide["high_turbidity"] = (wide["Turbidity"] > TURBIDITY_LIMIT).astype(float)
    wide.loc[wide["Turbidity"].isna(), "high_turbidity"] = np.nan
    wide["log_SC"] = np.log10(wide["SC"] + 1)
    return wide.drop(columns="ORP")  # only ~300 values: unusable (as in notebook)


# --------------------------------------------------------------------------
# Clustering (PCA + K-Means on pH, log SC, Temp)
# --------------------------------------------------------------------------
def fit_clusters(wide):
    """Returns (cluster_bundle, wide_with_cluster_columns, metrics)."""
    wide = wide.drop(columns=["cluster", "PC1", "PC2"], errors="ignore")
    complete = wide.dropna(subset=FEATURES).copy()
    scaler = StandardScaler().fit(complete[FEATURES])
    Z = scaler.transform(complete[FEATURES])
    pca = PCA(random_state=RANDOM_STATE).fit(Z)
    comps = pca.transform(Z)

    sil, inertia = {}, {}
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Z)
        inertia[k] = float(km.inertia_)
        sil[k] = float(silhouette_score(Z, km.labels_, sample_size=5000,
                                        random_state=RANDOM_STATE))
    km = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=RANDOM_STATE).fit(Z)

    complete["cluster"] = km.labels_
    complete["PC1"], complete["PC2"] = comps[:, 0], comps[:, 1]
    out = wide.join(complete[["cluster", "PC1", "PC2"]])

    bundle = {"scaler": scaler, "pca": pca, "kmeans": km, "k": N_CLUSTERS,
              "sklearn_version": sklearn.__version__}
    metrics = {"silhouette": sil, "inertia": inertia, "k": N_CLUSTERS,
               "n_clustered": len(complete),
               "pca_variance": pca.explained_variance_ratio_,
               "pca_loadings": pd.DataFrame(pca.components_.T, index=FEATURES,
                                            columns=["PC1", "PC2", "PC3"]).to_dict()}
    return bundle, out, to_py(metrics)


def _relabel(cb, label):
    """Apply the optional label map created when clusters are re-fitted at run time."""
    return cb.get("label_map", {}).get(label, label)


def assign_cluster(cb, ph, sc, temp):
    if any(missing(v) for v in (ph, sc, temp)):
        return None
    row = pd.DataFrame([[float(ph), np.log10(float(sc) + 1), float(temp)]], columns=FEATURES)
    Z = cb["scaler"].transform(row)
    p = cb["pca"].transform(Z)[0]
    return {"cluster": _relabel(cb, int(cb["kmeans"].predict(Z)[0])), "PC1": float(p[0]), "PC2": float(p[1])}


# --------------------------------------------------------------------------
# Station table for the map
# --------------------------------------------------------------------------
def station_table(wide):
    w = wide.dropna(subset=["lat", "lon"])

    def dominant(s):
        s = s.dropna()
        return float(s.mode().iloc[0]) if len(s) else np.nan

    g = w.groupby("station")
    st = g.agg(lat=("lat", "first"), lon=("lon", "first"), n_samples=("pH", "size"),
               low_DO=("low_DO", "mean"), high_turbidity=("high_turbidity", "mean"),
               pH=("pH", "median"), SC=("SC", "median"), Temp=("Temp", "median"),
               DO=("DO", "median"), Turbidity=("Turbidity", "median"))
    st["cluster"] = g["cluster"].agg(dominant)
    return st.reset_index()


# --------------------------------------------------------------------------
# Machine-learning models
# --------------------------------------------------------------------------
def _candidates():
    def pipe(m):
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m)
    return {
        "Logistic Regression": pipe(LogisticRegression(max_iter=1000, class_weight="balanced")),
        "KNN": pipe(KNeighborsClassifier(n_neighbors=15)),
        "Decision Tree": pipe(DecisionTreeClassifier(max_depth=6, class_weight="balanced",
                                                     random_state=RANDOM_STATE)),
        "Random Forest": pipe(RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                                     class_weight="balanced",
                                                     random_state=RANDOM_STATE, n_jobs=-1)),
    }


def _split(wide):
    data, train, test = {}, {}, {}
    for t in TARGETS:
        data[t] = wide.dropna(subset=["pH", "SC", t]).copy()
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
                      .split(data[t], groups=data[t]["station"]))
        train[t], test[t] = data[t].iloc[tr], data[t].iloc[te]
    return data, train, test


def train_models(wide, full_report=True):
    """Fit the notebook's two risk models. Returns (bundle, metrics)."""
    models = _candidates()
    data, train, test = _split(wide)
    ranges = {n: (float(wide[n].quantile(0.01)), float(wide[n].quantile(0.99)))
              for n in FEATURES}
    base_rate = {t: float(data[t][t].mean()) for t in TARGETS}

    best_name, cv_auc = {}, {}
    if full_report:
        for t in TARGETS:
            cv_auc[t] = {n: float(cross_val_score(
                clone(m), train[t][FEATURES], train[t][t], groups=train[t]["station"],
                cv=StratifiedGroupKFold(n_splits=5), scoring="roc_auc").mean())
                for n, m in models.items()}
            best_name[t] = max(cv_auc[t], key=cv_auc[t].get)
    else:
        best_name = {t: "Random Forest" for t in TARGETS}

    fitted, rows, best_fitted = {}, [], {}
    for t in TARGETS:
        fitted[t] = {}
        for n, m in models.items():
            if not full_report and n != best_name[t]:
                continue
            f = clone(m).fit(train[t][FEATURES], train[t][t])
            fitted[t][n] = f
            if full_report:
                Xte, yte = test[t][FEATURES], test[t][t]
                yp, pr = f.predict(Xte), f.predict_proba(Xte)[:, 1]
                rows.append({"target": t, "model": n, "cv_auc": cv_auc[t][n],
                             "accuracy": accuracy_score(yte, yp),
                             "precision": precision_score(yte, yp, zero_division=0),
                             "recall": recall_score(yte, yp), "f1": f1_score(yte, yp),
                             "test_auc": roc_auc_score(yte, pr)})
        best_fitted[t] = fitted[t][best_name[t]]

    bundle = {"models": best_fitted, "features": FEATURES, "ranges": ranges,
              "best": best_name, "base_rate": base_rate,
              "sklearn_version": sklearn.__version__}
    if not full_report:
        return bundle, {}

    metrics = {"results": rows, "best_model": best_name, "base_rate": base_rate,
               "sizes": {t: {"samples": len(data[t]), "stations": int(data[t]["station"].nunique()),
                             "train": len(train[t]), "test": len(test[t])} for t in TARGETS},
               "confusion": {}, "importance": {}, "repeat_auc": {}, "org_auc": {},
               "feature_sets": {}}

    for t in TARGETS:
        best = best_fitted[t]
        yp = best.predict(test[t][FEATURES])
        metrics["confusion"][t] = confusion_matrix(test[t][t], yp)

        rf = best[-1]
        metrics["importance"][t] = dict(zip(FEATURES, rf.feature_importances_))

        # 10 repeated station splits
        aucs = []
        for tr, te in GroupShuffleSplit(n_splits=10, test_size=0.2,
                                        random_state=RANDOM_STATE).split(data[t], groups=data[t]["station"]):
            m = clone(models[best_name[t]]).fit(data[t].iloc[tr][FEATURES], data[t].iloc[tr][t])
            aucs.append(roc_auc_score(data[t].iloc[te][t],
                                      m.predict_proba(data[t].iloc[te][FEATURES])[:, 1]))
        metrics["repeat_auc"][t] = {"mean": float(np.mean(aucs)), "min": float(min(aucs)),
                                    "max": float(max(aucs))}

        # strictest test: whole organisations held out
        s = cross_val_score(clone(models[best_name[t]]), data[t][FEATURES], data[t][t],
                            groups=data[t]["org"], cv=GroupKFold(n_splits=5),
                            scoring="roc_auc", error_score=np.nan)
        metrics["org_auc"][t] = {"folds": [float(v) for v in s], "mean": float(np.nanmean(s))}

    return bundle, to_py(metrics)


# --------------------------------------------------------------------------
# Prediction for one new sample (port of check_surface_water)
# --------------------------------------------------------------------------
def predict_sample(bundle, ph=None, sc=None, temp=None, tds=None):
    """Units: SC uS/cm (25 C), temperature C, TDS mg/L."""
    result = {"rule_flags": [], "risks": {}, "warnings": [], "temp_missing": False}
    if not missing(ph) and not PH_RANGE[0] <= ph <= PH_RANGE[1]:
        result["rule_flags"].append(f"pH {ph:g} is outside the acceptable range 6.5 – 8.5")
    if not missing(tds) and tds > TDS_LIMIT:
        result["rule_flags"].append(f"TDS {tds:,.0f} mg/L is above 600 mg/L")

    if missing(ph) or missing(sc):
        result["warnings"].append("The models need pH and specific conductivity.")
        return result
    if missing(temp):
        result["temp_missing"] = True

    row = {"pH": float(ph), "log_SC": np.log10(float(sc) + 1),
           "Temp": np.nan if missing(temp) else float(temp)}
    labels = {"pH": "pH", "log_SC": "Specific conductivity", "Temp": "Temperature"}
    for n in bundle["features"]:
        lo, hi = bundle["ranges"][n]
        if not np.isnan(row[n]) and not lo <= row[n] <= hi:
            result["warnings"].append(
                f"{labels[n]} is outside the range seen for 98% of the training samples, "
                "so the risk estimate is less reliable.")

    x = pd.DataFrame([row])[bundle["features"]]
    for t, m in bundle["models"].items():
        result["risks"][t] = float(m.predict_proba(x)[0, 1])
    return result
