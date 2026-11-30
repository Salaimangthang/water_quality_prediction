"""Cached loading of data, models and metrics for the Streamlit app.

Models were trained offline by prepare_data.py. If the saved model files cannot
be loaded (for example a different scikit-learn version on the server), they are
re-trained from the processed data with the same code and random seeds.
"""
import json

import joblib
import pandas as pd
import sklearn
import streamlit as st

from . import groundwater as gw
from . import surface as sw
from .common import DATA_DIR, MODEL_DIR, align_labels


def _load_or_rebuild(filename, rebuild):
    path = MODEL_DIR / filename
    try:
        obj = joblib.load(path)
        if obj.get("sklearn_version") != sklearn.__version__:
            raise RuntimeError("scikit-learn version differs from the training environment")
        return obj
    except Exception:
        return rebuild()


@st.cache_data(show_spinner=False)
def reference():
    return json.loads((DATA_DIR / "reference.json").read_text())


@st.cache_data(show_spinner=False)
def metrics(kind):
    return json.loads((MODEL_DIR / f"{kind}_metrics.json").read_text())


# ---------------------------- groundwater ---------------------------------
@st.cache_data(show_spinner="Loading groundwater data ...")
def gw_samples():
    return pd.read_csv(DATA_DIR / "groundwater_samples.csv.gz", low_memory=False)


@st.cache_resource(show_spinner="Preparing groundwater model ...")
def gw_model():
    return _load_or_rebuild("groundwater_model.joblib",
                            lambda: gw.train_quality_model(gw_samples(), full_report=False)[0])


@st.cache_resource(show_spinner="Preparing groundwater clusters ...")
def gw_clusters():
    def rebuild():
        samples = gw_samples()
        bundle, out, _ = gw.fit_clusters(samples)
        bundle["label_map"] = align_labels(out["cluster"], samples["cluster"])
        return bundle
    return _load_or_rebuild("groundwater_clusters.joblib", rebuild)


# ------------------------------ surface -----------------------------------
@st.cache_data(show_spinner="Loading surface-water data ...")
def sw_samples():
    return pd.read_csv(DATA_DIR / "surface_samples.csv.gz", low_memory=False)


@st.cache_data(show_spinner=False)
def sw_stations():
    return pd.read_csv(DATA_DIR / "surface_stations.csv.gz")


@st.cache_resource(show_spinner="Preparing surface-water models ...")
def sw_model():
    return _load_or_rebuild("surface_model.joblib",
                            lambda: sw.train_models(sw_samples(), full_report=False)[0])


@st.cache_resource(show_spinner="Preparing surface-water clusters ...")
def sw_clusters():
    def rebuild():
        samples = sw_samples()
        bundle, out, _ = sw.fit_clusters(samples)
        bundle["label_map"] = align_labels(out["cluster"].values, samples["cluster"].values)
        return bundle
    return _load_or_rebuild("surface_clusters.joblib", rebuild)
