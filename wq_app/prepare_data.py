"""One-time preparation script (run locally, NOT on Streamlit Cloud).

Reads the two large raw files, reproduces the notebooks' cleaning, labelling,
model training and clustering, and writes small files used by the app:

    data/groundwater_samples.csv.gz   data/surface_samples.csv.gz
    data/surface_stations.csv.gz      data/reference.json
    models/groundwater_model.joblib   models/groundwater_clusters.joblib
    models/surface_model.joblib       models/surface_clusters.joblib
    models/groundwater_metrics.json   models/surface_metrics.json

Usage:
    python prepare_data.py --groundwater All_GWQ_Data_1_61km_From_OW.csv \
                           --surface resultphyschem.csv
"""
import argparse
import json
import time

import joblib

from core import groundwater as gw
from core import surface as sw
from core.common import DATA_DIR, MODEL_DIR, reference_stats, to_py


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_groundwater(path):
    log("Groundwater: reading and labelling samples ...")
    df = gw.prepare_samples(path)
    log(f"  {len(df):,} samples; quality counts: {df['quality'].value_counts().to_dict()}")

    log("Groundwater: training classifiers (group-aware CV) ...")
    bundle, metrics = gw.train_quality_model(df)
    log(f"  best = {metrics['best_model']}, test F1 = {metrics['test_f1']:.3f}, "
        f"ROC-AUC = {metrics['roc_auc']:.3f}")

    log("Groundwater: K-Means + PCA ...")
    cbundle, df, cmetrics = gw.fit_clusters(df)
    log(f"  chosen k = {cmetrics['k']}, silhouette = {cmetrics['silhouette']}")

    metrics["clusters"] = cmetrics
    df.to_csv(DATA_DIR / "groundwater_samples.csv.gz", index=False, float_format="%.6g")
    joblib.dump(bundle, MODEL_DIR / "groundwater_model.joblib", compress=3)
    joblib.dump(cbundle, MODEL_DIR / "groundwater_clusters.joblib", compress=3)
    (MODEL_DIR / "groundwater_metrics.json").write_text(json.dumps(to_py(metrics), indent=1))
    return reference_stats(df, ["pH", "SC", "Temp_C", "TDS", "Cl", "SO4", "Ca", "Alk",
                                "well_depth_ft", "hole_depth_ft", "lat", "lon"])


def build_surface(path):
    log("Surface: reading long file and pivoting to one row per sample ...")
    wide = sw.prepare_samples(path)
    log(f"  {len(wide):,} samples")

    log("Surface: PCA + K-Means ...")
    cbundle, wide, cmetrics = sw.fit_clusters(wide)
    log(f"  silhouette = {cmetrics['silhouette']}")

    log("Surface: training risk models (station-grouped CV) ...")
    bundle, metrics = sw.train_models(wide)
    for r in metrics["results"]:
        if r["model"] == metrics["best_model"][r["target"]]:
            log(f"  {r['target']}: {r['model']} test AUC = {r['test_auc']:.3f}")
    metrics["clusters"] = cmetrics

    stations = sw.station_table(wide)
    log(f"  {len(stations)} stations with coordinates")

    wide.reset_index().to_csv(DATA_DIR / "surface_samples.csv.gz", index=False, float_format="%.6g")
    stations.to_csv(DATA_DIR / "surface_stations.csv.gz", index=False, float_format="%.6g")
    joblib.dump(bundle, MODEL_DIR / "surface_model.joblib", compress=3)
    joblib.dump(cbundle, MODEL_DIR / "surface_clusters.joblib", compress=3)
    metrics["n_stations_total"] = int(wide["station"].nunique())
    metrics["n_stations_mapped"] = len(stations)
    (MODEL_DIR / "surface_metrics.json").write_text(json.dumps(to_py(metrics), indent=1))
    return reference_stats(wide, ["pH", "SC", "Temp", "TDS", "Salinity", "DO", "Turbidity"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--groundwater", default="All_GWQ_Data_1_61km_From_OW.csv")
    ap.add_argument("--surface", default="resultphyschem.csv")
    args = ap.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    ref = {"groundwater": build_groundwater(args.groundwater),
           "surface": build_surface(args.surface)}
    (DATA_DIR / "reference.json").write_text(json.dumps(ref, indent=1))
    log("Done.")
