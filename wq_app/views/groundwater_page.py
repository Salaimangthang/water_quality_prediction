"""Page 2 - Groundwater Quality Testing and Prediction."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from core import groundwater as gw
from core import loader, ui
from core.common import describe_cluster

ui.inject_css()
ui.page_header(
    "Groundwater Quality Testing and Prediction",
    "USGS groundwater samples taken within 1.61 km (1 mile) of oil and gas wells, United States")

ref = loader.reference()["groundwater"]
met = loader.metrics("groundwater")
samples = loader.gw_samples()
bundle = loader.gw_model()
cbundle = loader.gw_clusters()
K = cbundle["k"]
ORDER = gw.QUALITY_ORDER
FEATURE_NAMES = {"pH": "pH", "log_SC": "Conductivity (log)", "Temp_C": "Temperature",
                 "log_depth": "Well depth (log)", "log_hole_depth": "Hole depth (log)",
                 "lat": "Latitude", "lon": "Longitude",
                 "missingindicator_Temp_C": "Temperature missing?",
                 "missingindicator_log_depth": "Well depth missing?",
                 "missingindicator_log_hole_depth": "Hole depth missing?"}

INTERPRETATION = {
    "Acceptable": "pH and the dissolved-solids indicators are inside the taste / acceptability "
                  "limits (pH 6.5 – 8.5, TDS ≤ 600, chloride ≤ 200, sulfate ≤ 250 mg/L).",
    "Marginal": "At least one indicator is in the marginal band: pH 6.0 – 6.5 or 8.5 – 9.5, "
                "TDS 600 – 1,000, chloride 200 – 250 or sulfate 250 – 500 mg/L. The water may taste "
                "noticeably mineral or salty.",
    "Exceeds": "At least one indicator is beyond the marginal band: pH outside 6.0 – 9.5, TDS above "
               "1,000, chloride above 250 or sulfate above 500 mg/L. In this dataset this is typical "
               "of salty, mineral-rich or acidic water.",
    "Not enough data": "Fewer than 3 of pH, TDS, chloride and sulfate were entered, and none "
                       "exceeds its limit, so the rule check cannot classify the sample.",
}


def validate(ph, sc, tds, cl, so4, ca, lat, lon):
    errors, warns = [], []
    if ph is None:
        errors.append("pH is required.")
    if sc is None:
        errors.append("Specific conductivity is required.")
    if (lat is None) != (lon is None):
        errors.append("Enter both latitude and longitude, or leave both empty.")
    if tds is not None and sc:
        ratio = tds / sc if sc > 0 else np.inf
        if not 0.3 <= ratio <= 1.5:
            warns.append(f"TDS / conductivity ratio is {ratio:.2f}; it is normally about 0.5 – 1.0. "
                         "Check the units of both readings.")
    if tds is not None and cl is not None and so4 is not None and cl + so4 > 1.05 * tds:
        warns.append("Chloride + sulfate is larger than TDS, which is not physically consistent.")
    if tds is not None and ca is not None and ca > 1.05 * tds:
        warns.append("Calcium is larger than TDS, which is not physically consistent.")
    return errors, warns


tab_test, tab_map, tab_cluster, tab_data = st.tabs(
    ["Test a sample", "Map", "Clustering", "Data and model"])

# ============================================================== TEST A SAMPLE
with tab_test:
    st.markdown(
        "Enter a groundwater sample. You get two results side by side: a **rule-based class** from "
        "laboratory values, and a **machine-learning class** (Random Forest) that works from field-tester "
        "readings. Only **pH** and **conductivity** are required.")
    col_in, col_out = st.columns([1, 1.3], gap="large")

    with col_in:
        with st.form("gw_form"):
            st.subheader("Field-tester readings")
            ph = ui.number_field("pH", "", "gw_ph", 0, 14, ref["pH"]["median"], 0.1, "%.2f",
                                 help="Acceptable range: 6.5 – 8.5. Dataset median "
                                      f"{ref['pH']['median']:.1f}, range {ref['pH']['min']:.1f} – {ref['pH']['max']:.1f}.")
            sc = ui.number_field("Specific conductivity", "µS/cm at 25 °C", "gw_sc", 0,
                                 ref["SC"]["max"], ref["SC"]["median"], 10.0, "%.1f",
                                 help="Dissolved ions. Fresh groundwater is often 200 – 1,000; oilfield "
                                      f"brine can exceed 100,000. Dataset median {ref['SC']['median']:.0f}.")
            temp = ui.number_field("Water temperature", "°C", "gw_temp", ref["Temp_C"]["min"],
                                   ref["Temp_C"]["max"], None, 0.5, "%.1f",
                                   help=f"Optional. Dataset median {ref['Temp_C']['median']:.1f} °C. "
                                        "If left empty the model treats it as not measured.")

            with st.expander("Laboratory measurements (optional)"):
                st.caption("Used by the rule check (TDS, chloride, sulfate) and, together with "
                           "calcium and alkalinity, to assign a cluster. They are **not** model inputs.")
                tds = ui.number_field("Total dissolved solids (TDS)", "mg/L", "gw_tds", 0,
                                      ref["TDS"]["max"], None, 10.0, "%.1f",
                                      help=f"Acceptable ≤ 600 mg/L. Dataset median {ref['TDS']['median']:.0f}.")
                cl = ui.number_field("Chloride (Cl)", "mg/L", "gw_cl", 0, ref["Cl"]["max"],
                                     None, 5.0, "%.1f",
                                     help=f"Acceptable ≤ 200 mg/L. Dataset median {ref['Cl']['median']:.0f}.")
                so4 = ui.number_field("Sulfate (SO₄)", "mg/L", "gw_so4", 0, ref["SO4"]["max"],
                                      None, 5.0, "%.1f",
                                      help=f"Acceptable ≤ 250 mg/L. Dataset median {ref['SO4']['median']:.0f}.")
                ca = ui.number_field("Calcium (Ca)", "mg/L", "gw_ca", 0, ref["Ca"]["max"],
                                     None, 5.0, "%.1f", help=f"Dataset median {ref['Ca']['median']:.0f}.")
                alk = ui.number_field("Alkalinity (Alk)", "mg/L as CaCO₃", "gw_alk", 0,
                                      ref["Alk"]["max"], None, 5.0, "%.1f",
                                      help=f"Dataset median {ref['Alk']['median']:.0f}.")

            with st.expander("Well and location (optional)"):
                st.caption("These slightly improve the prediction on unseen watersheds. "
                           "Empty fields are filled with the training median.")
                wd = ui.number_field("Well depth", "ft", "gw_wd", 0, ref["well_depth_ft"]["max"],
                                     None, 10.0, "%.1f",
                                     help=f"Dataset median {ref['well_depth_ft']['median']:.0f} ft.")
                hd = ui.number_field("Hole depth", "ft", "gw_hd", 0, ref["hole_depth_ft"]["max"],
                                     None, 10.0, "%.1f",
                                     help=f"Dataset median {ref['hole_depth_ft']['median']:.0f} ft.")
                c1, c2 = st.columns(2)
                with c1:
                    lat = ui.number_field("Latitude", "°N", "gw_lat", ref["lat"]["min"], ref["lat"]["max"],
                                          None, 0.01, "%.4f")
                with c2:
                    lon = ui.number_field("Longitude", "°E", "gw_lon", ref["lon"]["min"], ref["lon"]["max"],
                                          None, 0.01, "%.4f")
            go_btn = st.form_submit_button("Run prediction", type="primary")

        with st.expander("Example samples to try"):
            st.markdown(
                "| Sample | pH | SC | TDS | Cl | SO₄ |\n|---|---|---|---|---|---|\n"
                "| Fresh | 7.4 | 640 | 410 | 20 | 40 |\n"
                "| Marginal | 7.8 | 1,500 | 900 | 150 | 300 |\n"
                "| Acidic, sulfate-rich | 6.1 | 2,800 | 1,900 | 5 | 1,500 |\n"
                "| Brine | 6.8 | 150,000 | 100,000 | 60,000 | 500 |")

    if go_btn:
        errors, warns = validate(ph, sc, tds, cl, so4, ca, lat, lon)
        if errors:
            st.session_state["gw_result"] = {"errors": errors}
        else:
            res = gw.predict_sample(bundle, ph=ph, sc=sc, temp=temp, tds=tds, cl=cl, so4=so4,
                                    well_depth_ft=wd, hole_depth_ft=hd, lat=lat, lon=lon)
            st.session_state["gw_result"] = {
                "errors": [], "input_warnings": warns, "res": res,
                "cluster": gw.assign_cluster(cbundle, ph, sc, cl, so4, ca, alk),
                "inputs": {"pH": ph, "SC": sc, "Temp_C": temp, "TDS": tds, "Cl": cl, "SO4": so4,
                           "Ca": ca, "Alk": alk, "well_depth_ft": wd, "hole_depth_ft": hd},
                "point": None if lat is None else {"lat": lat, "lon": lon},
                "rule_rows": gw.rule_table(ph, tds, cl, so4)}

    state = st.session_state.get("gw_result")
    with col_out:
        if state is None:
            st.info("Set the values on the left and press **Run prediction**.")
        elif state["errors"]:
            for e in state["errors"]:
                st.error(e)
        else:
            res, inp = state["res"], state["inputs"]
            for w in state["input_warnings"] + res["warnings"]:
                st.warning(w)

            st.subheader("Prediction")
            a, b = st.columns(2)
            with a:
                rule = res["rule"]
                body = ("Exceeds: " + ", ".join(res["exceeding"])) if res["exceeding"] else \
                    "Based on pH, TDS, chloride and sulfate."
                ui.card("Rule-based check", rule, ui.QUALITY_COLORS[rule], body)
            with b:
                ml = res["ml"]
                conf = res["probabilities"][ml] * 100
                ui.card("Machine-learning prediction", ml, ui.QUALITY_COLORS[ml],
                        f"Model probability {conf:.0f}%. Uses pH, conductivity, temperature, "
                        "well depth and location.")

            st.plotly_chart(ui.probability_bars(res["probabilities"], ORDER))

            st.markdown(f"**What the machine-learning result means.** {INTERPRETATION[ml]}")
            if rule == "Not enough data":
                st.markdown("**Rule check.** " + INTERPRETATION[rule] +
                            " The machine-learning estimate fills that gap.")
            elif rule == ml:
                st.markdown("**Agreement.** The rule check and the machine-learning model give the same class.")
            else:
                st.markdown(f"**Disagreement.** The rule check says *{rule}* and the model says *{ml}*. "
                            "The rule check uses your measured laboratory values directly, so prefer it "
                            "when it has all four indicators; the model is only an estimate from "
                            "tester-type inputs.")

            st.subheader("Rule check by parameter")
            rt = pd.DataFrame(state["rule_rows"])
            rt["Your value"] = rt["Your value"].map(lambda v: "—" if pd.isna(v) else f"{v:,.2f}")
            st.dataframe(rt, hide_index=True)

            cl_res = state["cluster"]
            st.subheader("Cluster membership")
            if cl_res is None:
                st.caption("Enter pH, conductivity, chloride, sulfate, calcium and alkalinity to assign "
                           "the sample to a cluster.")
            else:
                st.markdown(f"Your sample falls in **Cluster {cl_res['cluster']}** "
                            "(see the Clustering tab).")

            st.subheader("Your values compared with the dataset")
            rows = []
            labels = {"pH": "pH", "SC": "Conductivity (µS/cm)", "Temp_C": "Temperature (°C)",
                      "TDS": "TDS (mg/L)", "Cl": "Chloride (mg/L)", "SO4": "Sulfate (mg/L)",
                      "Ca": "Calcium (mg/L)", "Alk": "Alkalinity (mg/L)",
                      "well_depth_ft": "Well depth (ft)", "hole_depth_ft": "Hole depth (ft)"}
            for k, lab in labels.items():
                v = inp[k]
                if v is None:
                    continue
                rows.append({"Parameter": lab, "Your value": f"{v:,.2f}",
                             "Dataset median": f"{ref[k]['median']:,.2f}",
                             "Percentile": f"{ui.percentile_of(samples[k], v):.0f}%"})
            st.dataframe(pd.DataFrame(rows), hide_index=True)

            if res["not_given"]:
                names = ", ".join(gw.LABELS[n].lower() for n in res["not_given"])
                st.caption(f"Not entered (treated as missing by the model, as in training): {names}.")
            st.caption("The classes are based on taste / acceptability limits, not health limits. "
                       "Nothing here says water is safe to drink: nitrate, bacteria, metals and "
                       "other contaminants were not measured.")

# ===================================================================== MAP
with tab_map:
    st.markdown("Each point is a sampled well. Samples are classed with the same rule check used in the "
                "notebook (pH, TDS, chloride, sulfate). Positions are approximate; most were read from maps.")
    labelled = samples[samples["quality"].isin(ORDER)].copy()

    f1, f2 = st.columns(2)
    with f1:
        q_sel = st.multiselect("Quality classes", ORDER, default=ORDER, key="gw_map_q")
    with f2:
        states = sorted(labelled["state"].dropna().unique())
        s_sel = st.multiselect("States (empty = all)", states, key="gw_map_s")
    g1, g2 = st.columns(2)
    with g1:
        color_opts = {"Quality class": "quality", "pH": "pH",
                      "Conductivity (log µS/cm)": "log_SC", "Chloride (log mg/L)": "log_Cl",
                      "Sulfate (log mg/L)": "log_SO4", "TDS (log mg/L)": "log_TDS"}
        color_label = st.selectbox("Colour points by", list(color_opts), key="gw_map_color")
    with g2:
        max_pts = st.slider("Maximum points shown", 500, 10000, 5000, 500, key="gw_map_n")

    d = labelled[labelled["quality"].isin(q_sel)]
    if s_sel:
        d = d[d["state"].isin(s_sel)]
    n_available = len(d)
    if n_available > max_pts:
        d = d.sample(max_pts, random_state=42)
    d = d.copy()
    for src, name in [("SC", "log_SC"), ("Cl", "log_Cl"), ("SO4", "log_SO4"), ("TDS", "log_TDS")]:
        d[name] = np.log10(d[src] + 1)
    d["Quality"] = d["quality"]
    d["Site"] = d["site"]
    d["Exceeds"] = d["exceeding"].fillna("").replace("", "—")

    state = st.session_state.get("gw_result")
    pin = None
    if state and not state["errors"] and state.get("point"):
        r = state["res"]
        pin = dict(state["point"], text=f"Your sample<br>Rule: {r['rule']}<br>Model: {r['ml']}")

    color_col = color_opts[color_label]
    hover = {"state": True, "date": True, "pH": ":.2f", "SC": ":,.0f", "TDS": ":,.0f",
             "Cl": ":,.0f", "SO4": ":,.0f", "Exceeds": True, "Quality": False, "Site": False,
             "log_SC": False, "log_Cl": False, "log_SO4": False, "log_TDS": False}
    if color_col == "quality":
        d["quality"] = pd.Categorical(d["quality"], categories=ORDER, ordered=True)
        fig = ui.sample_map(d.sort_values("quality"), "Quality", hover_name="site_name",
                            discrete_map={k: ui.QUALITY_COLORS[k] for k in ORDER},
                            category_order={"Quality": ORDER}, hover=hover, user_point=pin)
    else:
        fig = ui.sample_map(d, color_col, hover_name="site_name", hover=hover,
                            colorbar_title=color_label, user_point=pin)
    if fig is None:
        st.info("No samples match the filters.")
    else:
        st.plotly_chart(fig)
        st.caption(f"Showing {len(d):,} of {n_available:,} matching samples"
                   + (" (random subset)." if n_available > max_pts else "."))
    if pin is None:
        st.caption("Enter a latitude and longitude on the *Test a sample* tab to add your own pin.")

    st.subheader("Quality by state")
    by_state = labelled[labelled["state"].notna()]
    top_states = by_state["state"].value_counts().head(15).index
    sub = by_state[by_state["state"].isin(top_states)]
    order_states = (sub.assign(ex=sub["quality"].eq("Exceeds")).groupby("state")["ex"].mean()
                    .sort_values(ascending=False).index)
    fig = ui.stacked_share(sub.assign(state=pd.Categorical(sub["state"], order_states, ordered=True)),
                           "state", "quality", ORDER, ui.QUALITY_COLORS, label=str)
    st.plotly_chart(fig)
    st.caption("The 15 states with the most labelled samples, sorted by share of *Exceeds*.")

# ============================================================== CLUSTERING
with tab_cluster:
    cm = met["clusters"]
    st.markdown(
        "The notebook groups samples with **K-Means** on six chemistry parameters (pH and the log of "
        f"conductivity, chloride, sulfate, calcium and alkalinity), standardised. **{K} clusters** "
        "were chosen by the best silhouette score. Clustering is exploratory; the cluster number is not "
        "used as a model feature because it is built from the same chemistry that defines the quality class.")

    clustered = samples.dropna(subset=["cluster"]).copy()
    clustered["cluster"] = clustered["cluster"].astype(int)
    overall = clustered[gw.CLUSTER_COLS].median().to_dict()
    qlab = clustered[clustered["quality"].isin(ORDER)]

    rows = []
    for c, g in clustered.groupby("cluster"):
        prof = g[gw.CLUSTER_COLS].median().to_dict()
        row = {"Cluster": c, "Samples": len(g), "pH": prof["pH"], "SC (µS/cm)": prof["SC"],
               "Cl (mg/L)": prof["Cl"], "SO₄ (mg/L)": prof["SO4"], "Ca (mg/L)": prof["Ca"],
               "Alk (mg/L)": prof["Alk"]}
        qshare = qlab[qlab["cluster"] == c]["quality"].value_counts(normalize=True)
        for q in ORDER:
            row[f"% {q}"] = qshare.get(q, 0) * 100
        row["Description"] = describe_cluster(
            prof, overall, {"pH": "pH", "SC": "conductivity", "Cl": "chloride", "SO4": "sulfate",
                            "Ca": "calcium", "Alk": "alkalinity"},
            units={"SC": "µS/cm", "Cl": "mg/L", "SO4": "mg/L", "Ca": "mg/L", "Alk": "mg/L"})
        rows.append(row)
    prof_df = pd.DataFrame(rows)
    show = prof_df.copy()
    show["pH"] = show["pH"].round(1)
    for c in ["SC (µS/cm)", "Cl (mg/L)", "SO₄ (mg/L)", "Ca (mg/L)", "Alk (mg/L)"]:
        show[c] = show[c].map("{:,.0f}".format)
    for q in ORDER:
        show[f"% {q}"] = show[f"% {q}"].round(0).astype(int).astype(str) + "%"
    st.subheader("Cluster characteristics (medians)")
    st.dataframe(show, hide_index=True)

    k1, k2, k3 = st.columns(3)
    k1.metric("Samples clustered", f"{cm['n_clustered']:,}")
    k2.metric("Clusters (k)", K)
    k3.metric("Silhouette score", f"{cm['silhouette'][str(K)]:.3f}")

    state = st.session_state.get("gw_result")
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
        names = {"pH": "pH", "SC": "Conductivity (µS/cm)", "Cl": "Chloride (mg/L)",
                 "SO4": "Sulfate (mg/L)", "Ca": "Calcium (mg/L)", "Alk": "Alkalinity (mg/L)",
                 "TDS": "TDS (mg/L)"}
        pcol = st.selectbox("Parameter", list(names), format_func=names.get, key="gw_box")
        use_log = st.checkbox("Log scale", value=pcol != "pH", key=f"gw_box_log_{pcol}")
        st.plotly_chart(ui.box_by_cluster(clustered, pcol, K, log=use_log))

    st.subheader("Quality class within each cluster")
    st.plotly_chart(ui.stacked_share(qlab, "cluster", "quality", ORDER, ui.QUALITY_COLORS))

    st.subheader("Clusters on the map")
    h1, h2 = st.columns(2)
    with h1:
        picked = st.multiselect("Clusters to show", list(range(K)), default=list(range(K)),
                                format_func=lambda c: f"Cluster {c}", key="gw_cl_pick")
    with h2:
        cmax = st.slider("Maximum points shown", 500, 8000, 4000, 500, key="gw_cl_n")
    cd = clustered[clustered["cluster"].isin(picked)]
    if len(cd) > cmax:
        cd = cd.sample(cmax, random_state=42)
    cd = cd.assign(Cluster=cd["cluster"].astype(str)).sort_values("Cluster")
    fig = ui.sample_map(cd, "Cluster", discrete_map=ui.cluster_color_map(K), hover_name="site_name",
                        hover={"state": True, "pH": ":.2f", "SC": ":,.0f", "Cl": ":,.0f",
                               "SO4": ":,.0f", "quality": True, "Cluster": False})
    if fig is None:
        st.info("Select at least one cluster.")
    else:
        st.plotly_chart(fig)
        st.caption(f"Showing {len(cd):,} of {int(clustered['cluster'].isin(picked).sum()):,} samples.")

    with st.expander("How the number of clusters was chosen"):
        st.plotly_chart(ui.silhouette_chart(cm["silhouette"], K))
        st.caption("Higher silhouette = better separated clusters.")

# =========================================================== DATA AND MODEL
with tab_data:
    st.subheader("Parameter distributions")
    dcols = {"pH": ("pH", False), "SC": ("Conductivity (µS/cm)", True), "Temp_C": ("Temperature (°C)", False),
             "TDS": ("TDS (mg/L)", True), "Cl": ("Chloride (mg/L)", True), "SO4": ("Sulfate (mg/L)", True),
             "Ca": ("Calcium (mg/L)", True), "Alk": ("Alkalinity (mg/L)", True),
             "well_depth_ft": ("Well depth (ft)", True), "hole_depth_ft": ("Hole depth (ft)", True)}
    dsel = st.selectbox("Parameter", list(dcols), format_func=lambda k: dcols[k][0], key="gw_dist")
    lbl, is_log = dcols[dsel]
    state = st.session_state.get("gw_result")
    mv = state["inputs"].get(dsel) if state and not state["errors"] else None
    st.plotly_chart(ui.histogram(samples[dsel], lbl, log=is_log, marker_value=mv))
    if is_log:
        st.caption("Shown on a log10 scale: values range from fresh water to oilfield brine "
                   "(chloride up to 270,000 mg/L). Extreme values are real and were kept.")

    st.subheader("Correlation between parameters")
    st.plotly_chart(ui.correlation_heatmap(samples, ["SC", "TDS", "Cl", "SO4", "Ca", "Alk", "pH", "Temp_C"]))
    st.caption("Spearman rank correlation. Conductivity, TDS, chloride, sulfate and calcium rise together "
               "(mineral content), which is why conductivity helps predict the quality class.")

    st.subheader("Model performance")
    st.markdown(
        f"Target: `quality` (Acceptable / Marginal / Exceeds), built from the rule check. "
        f"{met['n_samples']:,} labelled samples from {met['n_watersheds']} watersheds. The data were split "
        "**by watershed** so the test set contains unseen watersheds, a stricter and more honest test.")
    cv = pd.DataFrame({"Model": list(met["cv_f1"]), "CV macro-F1": list(met["cv_f1"].values())})
    fig = px.bar(cv, x="Model", y="CV macro-F1", height=300, range_y=[0, 1])
    fig.update_traces(marker_color=[ui.USER_COLOR if m == met["best_model"] else "#9aa0a6" for m in cv["Model"]])
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig)
    st.caption(f"Best by cross-validation: **{met['best_model']}** (blue).")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test macro-F1", f"{met['test_f1']:.2f}")
    m2.metric("Test accuracy", f"{met['test_accuracy']:.2f}")
    m3.metric("ROC-AUC", f"{met['roc_auc']:.3f}")
    m4.metric("Train macro-F1", f"{met['train_f1']:.2f}")

    rep = pd.DataFrame({k: v for k, v in met["report"].items() if isinstance(v, dict)}).T.loc[ORDER + ["macro avg"], ["precision", "recall", "f1-score", "support"]]
    rep["support"] = rep["support"].astype(int)
    st.dataframe(rep.round(2).rename_axis("Class").reset_index(), hide_index=True)

    cA, cB = st.columns(2)
    with cA:
        st.plotly_chart(ui.confusion_figure(met["confusion"]["matrix"], met["confusion"]["labels"],
                                            "Confusion matrix (unseen watersheds)"))
    with cB:
        st.plotly_chart(ui.importance_bars({FEATURE_NAMES.get(k, k): v for k, v in met["importance"].items()},
                                           "Feature importance"))

    rv = met["rule_vs_ml"]
    st.markdown("**Rule check vs machine learning** (test samples that have TDS, "
                f"n = {rv['n']:,}).")
    st.dataframe(pd.DataFrame([
        {"Method": "Rule (pH + TDS only)", "Accuracy": f"{rv['rule_accuracy']:.3f}", "Macro-F1": f"{rv['rule_f1']:.3f}"},
        {"Method": "Machine learning (pH, SC, temperature, site)", "Accuracy": f"{rv['ml_accuracy']:.3f}",
         "Macro-F1": f"{rv['ml_f1']:.3f}"}]), hide_index=True)
    st.caption(f"The two agree on {rv['agreement'] * 100:.0f}% of samples. The rule scores higher because TDS is "
               "part of the reference label. It misses every problem caused only by chloride or sulfate, "
               "which a tester cannot measure; the model catches about half of the chloride cases. "
               "The model is most useful when TDS is unknown.")
    st.caption("Limits: labels are taste limits, not health limits. The data contain no nitrate, bacteria, "
               "metals or turbidity. Wells are near oil and gas fields, so the model should not be used "
               "for other water types or regions. Probabilities are not calibrated.")
