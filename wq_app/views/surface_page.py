"""Page 1 - Surface Water Quality Testing and Prediction."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import loader, ui
from core import surface as sw
from core.common import describe_cluster

ui.inject_css()
ui.page_header(
    "Surface Water Quality Testing and Prediction",
    "California rivers, streams and lakes · USGS / Water Quality Portal samples, 2010–2025")

ref = loader.reference()["surface"]
met = loader.metrics("surface")
samples = loader.sw_samples()
stations = loader.sw_stations()
bundle = loader.sw_model()
cbundle = loader.sw_clusters()
K = cbundle["k"]
best_auc = {r["target"]: r["test_auc"] for r in met["results"]
            if r["model"] == met["best_model"][r["target"]]}
FEATURE_NAMES = {"log_SC": "Conductivity (log)", "pH": "pH", "Temp": "Temperature"}

RISK_LABELS = {"low_DO": "Low dissolved oxygen (< 5 mg/L)",
               "high_turbidity": "High turbidity (> 5 NTU)"}
RISK_SHORT = {"low_DO": "Low dissolved oxygen", "high_turbidity": "High turbidity"}
# illustrative cut-offs used only to word the result (the model outputs probabilities)
RISK_CUTS = {"low_DO": (0.20, 0.50), "high_turbidity": (0.35, 0.65)}
RISK_TEXT = {
    "low_DO": {
        "Low": "Samples with similar pH, conductivity and temperature rarely had oxygen below 5 mg/L.",
        "Moderate": "Some samples with similar readings had oxygen below 5 mg/L. Measuring dissolved oxygen directly is advisable.",
        "High": "Many samples with similar readings had oxygen below 5 mg/L, a level that stresses fish and other aquatic life. Measure dissolved oxygen directly."},
    "high_turbidity": {
        "Low": "Samples with similar readings were usually clear (≤ 5 NTU).",
        "Moderate": "Samples with similar readings were sometimes cloudy. Check turbidity directly.",
        "High": "Most samples with similar readings were cloudy (> 5 NTU). Water may look murky; check turbidity directly."},
}
LEVEL_COLORS = {"Low": "#2e7d32", "Moderate": "#f9a825", "High": "#c62828"}


def level(target, p):
    lo, hi = RISK_CUTS[target]
    return "Low" if p < lo else ("Moderate" if p < hi else "High")


def validate(ph, sc, temp, tds, lat, lon):
    errors, warns = [], []
    if ph is None:
        errors.append("pH is required.")
    if sc is None:
        errors.append("Specific conductivity is required.")
    if temp is None:
        errors.append("Temperature is required (the default is the dataset median).")
    if (lat is None) != (lon is None):
        errors.append("Enter both latitude and longitude for the map pin, or leave both empty.")
    if tds is not None and sc:
        ratio = tds / sc
        if not 0.3 <= ratio <= 1.2:
            warns.append(f"TDS / conductivity ratio is {ratio:.2f}; freshwater is normally about "
                         "0.5 – 0.9. Check that both readings use the right units.")
    if lat is not None and lon is not None and not (32.3 <= lat <= 42.1 and -124.6 <= lon <= -114.0):
        warns.append("The location is outside California, where all training stations are.")
    return errors, warns


tab_test, tab_map, tab_cluster, tab_data = st.tabs(
    ["Test a sample", "Map", "Clustering", "Data and model"])

# ============================================================== TEST A SAMPLE
with tab_test:
    st.markdown(
        "Enter readings from a field tester. The original notebook's Random Forest models "
        "estimate the **probability** that the sample has **low dissolved oxygen** or "
        "**high turbidity**, two things a basic tester cannot measure.")
    col_in, col_out = st.columns([1, 1.3], gap="large")

    with col_in:
        with st.form("sw_form"):
            st.subheader("Tester readings")
            ph = ui.number_field("pH", "", "sw_ph", 0, 14, ref["pH"]["median"], 0.1, "%.2f",
                                 help="Acceptable range for drinking water: 6.5 – 8.5. "
                                      f"Dataset: {ref['pH']['min']:.1f} – {ref['pH']['max']:.1f}, "
                                      f"median {ref['pH']['median']:.2f}.")
            sc = ui.number_field("Specific conductivity", "µS/cm at 25 °C", "sw_sc",
                                 max(ref["SC"]["min"], 0.05), ref["SC"]["max"],
                                 ref["SC"]["median"], 10.0, "%.1f",
                                 help="Total dissolved ions. Fresh rivers are typically 50 – 500; "
                                      f"seawater is about 50,000. Dataset median {ref['SC']['median']:.0f}.")
            temp = ui.number_field("Water temperature", "°C", "sw_temp", -2, 50,
                                   ref["Temp"]["median"], 0.5, "%.1f",
                                   help=f"Dataset median {ref['Temp']['median']:.1f} °C.")
            st.subheader("Optional")
            tds = ui.number_field("Total dissolved solids (TDS)", "mg/L", "sw_tds", 0,
                                  ref["TDS"]["max"], None, 10.0, "%.1f",
                                  help="Only used for the guideline check (limit 600 mg/L); "
                                       "it is not a model input.")
            c1, c2 = st.columns(2)
            with c1:
                lat = ui.number_field("Latitude", "°N", "sw_lat", 32.0, 42.5, None, 0.01, "%.4f")
            with c2:
                lon = ui.number_field("Longitude", "°E", "sw_lon", -125.0, -114.0, None, 0.01, "%.4f")
            st.caption("Latitude / longitude only place a pin on the map. The models do not use them.")
            go_btn = st.form_submit_button("Run prediction", type="primary")

    if go_btn:
        errors, warns = validate(ph, sc, temp, tds, lat, lon)
        if errors:
            st.session_state["sw_result"] = {"errors": errors}
        else:
            res = sw.predict_sample(bundle, ph=ph, sc=sc, temp=temp, tds=tds)
            st.session_state["sw_result"] = {
                "errors": [], "input_warnings": warns, "res": res,
                "cluster": sw.assign_cluster(cbundle, ph, sc, temp),
                "inputs": {"pH": ph, "SC": sc, "Temp": temp, "TDS": tds},
                "point": None if lat is None else {"lat": lat, "lon": lon}}

    state = st.session_state.get("sw_result")
    with col_out:
        if state is None:
            st.info("Set the readings on the left and press **Run prediction**.")
        elif state["errors"]:
            for e in state["errors"]:
                st.error(e)
        else:
            res, inp = state["res"], state["inputs"]
            for w in state["input_warnings"] + res["warnings"]:
                st.warning(w)

            st.subheader("Prediction")
            r1, r2 = st.columns(2)
            for col, t in zip((r1, r2), sw.TARGETS):
                p = res["risks"][t]
                lv = level(t, p)
                with col:
                    ui.card(RISK_SHORT[t], f"{p * 100:.0f}% · {lv}", LEVEL_COLORS[lv],
                            f"Dataset average: {met['base_rate'][t] * 100:.0f}%.")
            for t in sw.TARGETS:
                lv = level(t, res["risks"][t])
                st.markdown(f"**{RISK_LABELS[t]}:** {RISK_TEXT[t][lv]}")

            fig = go.Figure()
            names = [RISK_SHORT[t] for t in sw.TARGETS]
            fig.add_bar(name="Your sample", x=names, y=[res["risks"][t] * 100 for t in sw.TARGETS],
                        marker_color=ui.USER_COLOR)
            fig.add_bar(name="Dataset average", x=names,
                        y=[met["base_rate"][t] * 100 for t in sw.TARGETS], marker_color="#9aa0a6")
            fig.update_layout(barmode="group", height=260, yaxis_title="Probability (%)",
                              yaxis_range=[0, 100], margin=dict(l=0, r=0, t=10, b=0),
                              legend=dict(orientation="h", y=1.15))
            st.plotly_chart(fig)

            st.subheader("Guideline check (pH and TDS)")
            if res["rule_flags"]:
                ui.card("Acceptability limits", "Flag raised", "#c62828",
                        "<br>".join(res["rule_flags"]))
            else:
                checked = "pH" + (" and TDS" if inp["TDS"] is not None else "")
                ui.card("Acceptability limits", "No flags", "#2e7d32",
                        f"{checked} within the taste / acceptability limits "
                        "(pH 6.5 – 8.5, TDS ≤ 600 mg/L).")
            st.caption("These are acceptability values, not health limits, and say nothing "
                       "about bacteria, nutrients, metals or pesticides.")

            cl = state["cluster"]
            if cl is not None:
                st.subheader("Cluster membership")
                st.markdown(f"Your sample falls in **Cluster {cl['cluster']}** "
                            "(see the Clustering tab for what the clusters mean).")

            st.subheader("Your readings compared with the dataset")
            rows = []
            for key, label, unit in [("pH", "pH", ""), ("SC", "Conductivity", "µS/cm"),
                                     ("Temp", "Temperature", "°C"), ("TDS", "TDS", "mg/L")]:
                v = inp[key]
                if v is None:
                    continue
                pct = ui.percentile_of(samples[key], v)
                rows.append({"Parameter": f"{label} ({unit})" if unit else label,
                             "Your value": f"{v:,.2f}",
                             "Dataset median": f"{ref[key]['median']:,.2f}",
                             "Percentile": f"{pct:.0f}%"})
            st.dataframe(pd.DataFrame(rows), hide_index=True)

            org = met["org_auc"]
            st.warning(
                "**How much to trust this.** On stations the model had never seen, the oxygen model "
                f"scored ROC-AUC {best_auc['low_DO']:.2f} and the turbidity model "
                f"{best_auc['high_turbidity']:.2f}. When whole organisations were held "
                f"out (the closest test to using a tester at a new site) the scores fell to "
                f"{org['low_DO']['mean']:.2f} and {org['high_turbidity']['mean']:.2f}; 0.50 is "
                "guessing. Treat the percentages as indicative only.")

# ===================================================================== MAP
with tab_map:
    st.markdown("Each point is a monitoring station in California. Colour shows how its samples "
                "differ in quality. Click a point for details.")
    options = {
        "Share of samples with low dissolved oxygen (< 5 mg/L)": ("low_DO", False),
        "Share of samples with high turbidity (> 5 NTU)": ("high_turbidity", False),
        "Median pH": ("pH", False),
        "Median conductivity (µS/cm, log colour)": ("SC_log", True)}
    m1, m2 = st.columns([2, 1])
    with m1:
        choice = st.selectbox("Colour stations by", list(options), key="sw_map_choice")
    with m2:
        min_n = st.slider("Minimum samples per station", 1, 20, 1, key="sw_map_min")
    col, is_log = options[choice]

    d = stations[stations["n_samples"] >= min_n].copy()
    d["SC_log"] = np.log10(d["SC"] + 1)
    d["Station"] = d["station"]
    state = st.session_state.get("sw_result")
    pin = None
    if state and not state["errors"] and state.get("point"):
        res = state["res"]
        pin = dict(state["point"], text="Your sample<br>" + "<br>".join(
            f"{RISK_SHORT[t]}: {res['risks'][t] * 100:.0f}%" for t in sw.TARGETS))

    fig = ui.sample_map(
        d, col, hover_name="Station", colorbar_title=("log10 SC" if is_log else None),
        hover={"n_samples": True, "pH": ":.2f", "SC": ":,.0f", "Temp": ":.1f",
               "low_DO": ":.0%", "high_turbidity": ":.0%", "SC_log": False,
               "Station": False},
        user_point=pin)
    if fig is None:
        st.info("No stations match the filter.")
    else:
        st.plotly_chart(fig)
    st.caption(f"{met['n_stations_mapped']} of {met['n_stations_total']} stations have coordinates. "
               "USGS stations carry no coordinates in this file, so they are not shown.")
    if pin is None:
        st.caption("Enter a latitude and longitude on the *Test a sample* tab to add your own pin.")

    with st.expander("Stations with the highest share of low-oxygen samples (≥ 5 samples)"):
        top = (stations[stations["n_samples"] >= 5]
               .sort_values("low_DO", ascending=False).head(15)
               [["station", "n_samples", "low_DO", "high_turbidity", "pH", "SC", "Temp"]]
               .rename(columns={"station": "Station", "n_samples": "Samples",
                                "low_DO": "Low DO share", "high_turbidity": "High turbidity share"}))
        top["Low DO share"] = (top["Low DO share"] * 100).round(0).astype(int).astype(str) + "%"
        top["High turbidity share"] = (top["High turbidity share"] * 100).round(0).astype(int).astype(str) + "%"
        st.dataframe(top.round(2), hide_index=True)

# ============================================================== CLUSTERING
with tab_cluster:
    cm = met["clusters"]
    st.markdown(
        "The notebook groups samples with **K-Means** on three tester readings (pH, log conductivity, "
        f"temperature), standardised. **{K} clusters** were chosen because k = {K} had the best "
        "silhouette score. Clustering is exploratory: it describes the data and is not used by the "
        "risk models.")

    clustered = samples.dropna(subset=["cluster"]).copy()
    clustered["cluster"] = clustered["cluster"].astype(int)
    overall = clustered[["pH", "SC", "Temp"]].median().to_dict()

    rows = []
    for c, g in clustered.groupby("cluster"):
        prof = g[["pH", "SC", "Temp"]].median().to_dict()
        rows.append({"Cluster": c, "Samples": len(g), "pH": prof["pH"], "Conductivity (µS/cm)": prof["SC"],
                     "Temp (°C)": prof["Temp"],
                     "Low DO share": g["low_DO"].mean(), "High turbidity share": g["high_turbidity"].mean(),
                     "Description": describe_cluster(
                         prof, overall, {"pH": "pH", "SC": "conductivity", "Temp": "temperature"},
                         temp_name="Temp", units={"SC": "µS/cm"})})
    prof_df = pd.DataFrame(rows)
    show = prof_df.copy()
    for c in ["pH", "Temp (°C)"]:
        show[c] = show[c].round(1)
    show["Conductivity (µS/cm)"] = show["Conductivity (µS/cm)"].round(0).map("{:,.0f}".format)
    for c in ["Low DO share", "High turbidity share"]:
        show[c] = (show[c] * 100).round(0).astype(int).astype(str) + "%"
    st.subheader("Cluster characteristics")
    st.dataframe(show, hide_index=True)

    k1, k2, k3 = st.columns(3)
    k1.metric("Samples clustered", f"{cm['n_clustered']:,}")
    k2.metric("Clusters (k)", K)
    k3.metric("Silhouette score", f"{cm['silhouette'][str(K)]:.3f}")

    state = st.session_state.get("sw_result")
    user_cl = state["cluster"] if state and not state["errors"] else None
    if user_cl:
        st.success(f"Your submitted sample belongs to **Cluster {user_cl['cluster']}** "
                   "(blue star in the plot below).")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Cluster space (PCA)")
        st.plotly_chart(ui.pca_scatter(samples, K, user_point=user_cl))
        ev = cm["pca_variance"]
        st.caption(f"PC1 explains {ev[0] * 100:.0f}% and PC2 {ev[1] * 100:.0f}% of the variance. "
                   "PCA is used only to draw the clusters in two dimensions.")
    with right:
        st.subheader("Compare clusters")
        pcol = st.selectbox("Parameter", ["pH", "SC", "Temp", "DO", "Turbidity", "TDS"],
                            format_func=lambda c: {"SC": "Conductivity (µS/cm)", "Temp": "Temperature (°C)",
                                                   "DO": "Dissolved oxygen (mg/L)",
                                                   "Turbidity": "Turbidity (NTU)",
                                                   "TDS": "TDS (mg/L)"}.get(c, c), key="sw_box")
        use_log = st.checkbox("Log scale", value=pcol in ("SC", "Turbidity", "TDS"),
                              key=f"sw_box_log_{pcol}")
        st.plotly_chart(ui.box_by_cluster(clustered, pcol, K, log=use_log))

    st.subheader("Clusters on the map")
    picked = st.multiselect("Clusters to show", list(range(K)), default=list(range(K)),
                            format_func=lambda c: f"Cluster {c}", key="sw_cl_pick")
    cs = stations.dropna(subset=["cluster"]).copy()
    cs["cluster"] = cs["cluster"].astype(int)
    cs = cs[cs["cluster"].isin(picked)]
    cs["Cluster"] = cs["cluster"].astype(str)
    cs["Station"] = cs["station"]
    fig = ui.sample_map(cs.sort_values("Cluster"), "Cluster", discrete_map=ui.cluster_color_map(K),
                        hover_name="Station",
                        hover={"n_samples": True, "pH": ":.2f", "SC": ":,.0f", "Temp": ":.1f",
                               "Cluster": False, "Station": False})
    if fig is None:
        st.info("Select at least one cluster.")
    else:
        st.plotly_chart(fig)
        st.caption("Each station is coloured by its most common cluster across its samples.")

    with st.expander("How the number of clusters was chosen"):
        st.plotly_chart(ui.silhouette_chart(cm["silhouette"], K))
        st.caption("Higher silhouette = better separated clusters.")

# =========================================================== DATA AND MODEL
with tab_data:
    st.subheader("Parameter distributions")
    dcols = {"pH": ("pH", False, 1.0), "SC": ("Conductivity (µS/cm)", True, 1.0),
             "Temp": ("Temperature (°C)", False, 1.0), "DO": ("Dissolved oxygen (mg/L)", False, 1.0),
             "Turbidity": ("Turbidity (NTU)", True, 0.1), "TDS": ("TDS (mg/L)", True, 1.0),
             "Salinity": ("Salinity (ppt)", True, 1.0)}
    dsel = st.selectbox("Parameter", list(dcols), format_func=lambda k: dcols[k][0], key="sw_dist")
    lbl, is_log, off = dcols[dsel]
    state = st.session_state.get("sw_result")
    mv = state["inputs"].get(dsel) if state and not state["errors"] else None
    st.plotly_chart(ui.histogram(samples[dsel], lbl, log=is_log, offset=off, marker_value=mv))
    if is_log:
        st.caption("Shown on a log10 scale because values span several orders of magnitude.")

    st.subheader("Correlation between parameters")
    st.plotly_chart(ui.correlation_heatmap(samples, ["pH", "Temp", "SC", "TDS", "Salinity", "DO", "Turbidity"]))
    st.caption("Spearman rank correlation. Conductivity, TDS and salinity move together (all measure "
               "dissolved salts); pH and temperature link to oxygen and turbidity more weakly.")

    st.subheader("Model performance")
    st.markdown("Four classifiers were compared with cross-validation that keeps each station's samples "
                "together. The best by cross-validation (Random Forest for both targets) is used above.")
    res_df = pd.DataFrame(met["results"])
    res_df["target"] = res_df["target"].map(RISK_SHORT)
    fig = px.bar(res_df, x="model", y="test_auc", color="target", barmode="group", height=330,
                 labels={"test_auc": "ROC-AUC on unseen stations", "model": "", "target": ""})
    fig.add_hline(y=0.5, line_dash="dash", line_color="grey", annotation_text="guessing")
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig)
    tbl = res_df.rename(columns={"target": "Target", "model": "Model", "cv_auc": "CV AUC",
                                 "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
                                 "f1": "F1", "test_auc": "Test AUC"}).round(3)
    st.dataframe(tbl, hide_index=True)

    st.markdown("**Stricter tests (best model)**")
    strict = pd.DataFrame([{
        "Target": RISK_SHORT[t],
        "Unseen stations (ROC-AUC)": f"{best_auc[t]:.2f}",
        "10 repeated station splits": f"{met['repeat_auc'][t]['mean']:.2f} "
                                      f"({met['repeat_auc'][t]['min']:.2f} – {met['repeat_auc'][t]['max']:.2f})",
        "Whole organisations held out": f"{met['org_auc'][t]['mean']:.2f}"} for t in sw.TARGETS])
    st.dataframe(strict, hide_index=True)

    cA, cB = st.columns(2)
    for col, t in zip((cA, cB), sw.TARGETS):
        with col:
            st.plotly_chart(ui.confusion_figure(met["confusion"][t], ["No", "Yes"], RISK_SHORT[t]))
    iA, iB = st.columns(2)
    for col, t in zip((iA, iB), sw.TARGETS):
        with col:
            st.plotly_chart(ui.importance_bars(
                {FEATURE_NAMES[k]: v for k, v in met["importance"][t].items()}, f"Feature importance: {RISK_SHORT[t]}"))

    sz = met["sizes"]
    st.caption(
        f"Training data: {sz['low_DO']['samples']:,} samples with an oxygen value "
        f"({sz['low_DO']['stations']} stations) and {sz['high_turbidity']['samples']:,} with a "
        f"turbidity value ({sz['high_turbidity']['stations']} stations). Targets: dissolved oxygen "
        "< 5 mg/L and turbidity > 5 NTU. Adding TDS or salinity did not improve the models.")
