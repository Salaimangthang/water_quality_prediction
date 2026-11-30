"""Shared Streamlit UI helpers: inputs, result cards, charts and maps."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

QUALITY_COLORS = {"Acceptable": "#2e7d32", "Marginal": "#f9a825",
                  "Exceeds": "#c62828", "Not enough data": "#607d8b"}
CLUSTER_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]
USER_COLOR = "#0b5fff"


def cluster_color_map(n):
    return {str(i): CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i in range(n)}


# ----------------------------------------------------------------- styling
def inject_css():
    st.markdown("""
    <style>
    .block-container {padding-top: 2rem; max-width: 1250px;}
    .wq-card {border-left: 6px solid var(--c, #607d8b); padding: 0.9rem 1.1rem;
              border-radius: 6px; background: rgba(128,128,128,0.08); margin-bottom: 0.6rem;}
    .wq-card .wq-title {font-size: 0.8rem; letter-spacing: .04em; text-transform: uppercase; opacity: .7;}
    .wq-card .wq-head {font-size: 1.6rem; font-weight: 700; color: var(--c, inherit); line-height: 1.2;}
    .wq-card .wq-body {font-size: 0.93rem; margin-top: .3rem;}
    .wq-note {font-size: 0.85rem; opacity: .75;}
    </style>""", unsafe_allow_html=True)


def page_header(title, subtitle):
    st.title(title)
    st.caption(subtitle)


def card(title, headline, color, body=""):
    st.markdown(f"""<div class="wq-card" style="--c:{color}">
        <div class="wq-title">{title}</div>
        <div class="wq-head">{headline}</div>
        <div class="wq-body">{body}</div></div>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ inputs
def number_field(label, unit, key, lo, hi, default=None, step=1.0, fmt="%.2f", help=None):
    """Number input bounded by the range seen in the dataset.

    default=None gives an empty (optional) field.
    """
    full = f"{label} ({unit})" if unit else label
    return st.number_input(
        full, min_value=float(lo), max_value=float(hi),
        value=None if default is None else float(default),
        step=float(step), format=fmt, help=help, key=key,
        placeholder="optional" if default is None else None)


def percentile_of(series, value):
    s = series.dropna()
    if len(s) == 0 or value is None or pd.isna(value):
        return None
    return float((s <= value).mean() * 100)


# -------------------------------------------------------------------- maps
def _zoom(lat, lon):
    span = max(lat.max() - lat.min(), (lon.max() - lon.min()) * 0.8, 0.01)
    return float(np.clip(np.log2(360 / span) - 0.6, 2, 12))


def sample_map(df, color, *, discrete_map=None, category_order=None, hover=None,
               hover_name=None, colorbar_title=None, user_point=None, height=620):
    """Interactive tile map (no API token needed).

    df needs lat / lon. discrete_map -> categorical colouring, otherwise a
    continuous colour scale. user_point = dict(lat, lon, text) adds a blue pin.
    """
    d = df.dropna(subset=["lat", "lon"])
    if d.empty:
        return None
    hover_data = {"lat": False, "lon": False}
    hover_data.update(hover or {})
    common = dict(lat="lat", lon="lon", hover_name=hover_name, hover_data=hover_data,
                  zoom=_zoom(d["lat"], d["lon"]),
                  center={"lat": float(d["lat"].mean()), "lon": float(d["lon"].mean())},
                  height=height, map_style="carto-positron")
    if discrete_map is not None:
        fig = px.scatter_map(d, color=color, color_discrete_map=discrete_map,
                             category_orders=category_order, **common)
    else:
        fig = px.scatter_map(d, color=color, color_continuous_scale="Viridis", **common)
        if colorbar_title:
            fig.update_layout(coloraxis_colorbar=dict(title=colorbar_title))
    fig.update_traces(marker=dict(size=7, opacity=0.8))
    if user_point is not None:
        fig.add_trace(go.Scattermap(
            lat=[user_point["lat"]], lon=[user_point["lon"]], mode="markers",
            marker=dict(size=18, color=USER_COLOR), name="Your sample",
            text=[user_point.get("text", "Your sample")], hoverinfo="text"))
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0),
                      legend=dict(orientation="h", y=1.02, x=0, title_text=""))
    return fig


# ------------------------------------------------------------------ charts
def pca_scatter(df, n_clusters, user_point=None, max_points=6000):
    d = df.dropna(subset=["cluster", "PC1", "PC2"])
    if len(d) > max_points:
        d = d.sample(max_points, random_state=42)
    d = d.assign(Cluster=d["cluster"].astype(int).astype(str)).sort_values("Cluster")
    fig = px.scatter(d, x="PC1", y="PC2", color="Cluster",
                     color_discrete_map=cluster_color_map(n_clusters), opacity=0.6, height=450)
    fig.update_traces(marker=dict(size=5))
    if user_point is not None:
        fig.add_trace(go.Scatter(x=[user_point["PC1"]], y=[user_point["PC2"]], mode="markers",
                                 marker=dict(size=18, color=USER_COLOR, symbol="star",
                                             line=dict(width=1, color="white")),
                                 name="Your sample"))
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
    return fig


def histogram(series, label, log=False, offset=1.0, marker_value=None, nbins=40):
    s = series.dropna().astype(float)
    xs = np.log10(s + offset) if log else s
    fig = px.histogram(x=xs, nbins=nbins, height=340)
    fig.update_layout(xaxis_title=f"log10({label})" if log else label,
                      yaxis_title="Samples", margin=dict(l=0, r=0, t=10, b=0),
                      showlegend=False, bargap=0.03)
    if marker_value is not None and not pd.isna(marker_value):
        mv = np.log10(marker_value + offset) if log else marker_value
        fig.add_vline(x=float(mv), line_dash="dash", line_color=USER_COLOR,
                      annotation_text="Your sample", annotation_position="top")
    return fig


def correlation_heatmap(df, columns):
    corr = df[columns].corr(method="spearman")
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                    zmin=-1, zmax=1, aspect="auto", height=430)
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), coloraxis_colorbar=dict(title="ρ"))
    return fig


def probability_bars(probs, order):
    labels = [c for c in order if c in probs]
    vals = [probs[c] * 100 for c in labels]
    fig = go.Figure(go.Bar(
        x=vals, y=labels, orientation="h",
        marker_color=[QUALITY_COLORS[c] for c in labels],
        text=[f"{v:.0f}%" for v in vals], textposition="outside"))
    fig.update_layout(height=170, margin=dict(l=0, r=30, t=5, b=0),
                      xaxis=dict(range=[0, 110], title="Model probability (%)"),
                      yaxis=dict(autorange="reversed"))
    return fig


def confusion_figure(matrix, labels, title=None):
    fig = px.imshow(np.array(matrix), x=labels, y=labels, text_auto=True,
                    color_continuous_scale="Blues", aspect="auto", height=330,
                    labels=dict(x="Predicted", y="Actual", color="Samples"))
    fig.update_layout(margin=dict(l=0, r=0, t=30 if title else 10, b=0), title=title)
    fig.update_coloraxes(showscale=False)
    return fig


def importance_bars(importance, title=None):
    imp = pd.Series(importance).sort_values()
    fig = px.bar(x=imp.values, y=imp.index, orientation="h", height=300)
    fig.update_layout(xaxis_title="Relative importance", yaxis_title="",
                      margin=dict(l=0, r=0, t=30 if title else 10, b=0), title=title)
    return fig


def silhouette_chart(sil, chosen):
    ks = sorted(int(k) for k in sil)
    vals = [sil[str(k)] if str(k) in sil else sil[k] for k in ks]
    fig = go.Figure(go.Scatter(
        x=ks, y=vals, mode="lines+markers",
        marker=dict(size=[14 if k == chosen else 8 for k in ks],
                    color=[USER_COLOR if k == chosen else "#9aa0a6" for k in ks])))
    fig.update_layout(height=280, xaxis=dict(title="Number of clusters (k)", dtick=1),
                      yaxis_title="Silhouette score", margin=dict(l=0, r=0, t=10, b=0))
    return fig


def box_by_cluster(df, column, n_clusters, log=False):
    d = df.dropna(subset=["cluster", column])
    d = d.assign(Cluster=d["cluster"].astype(int).astype(str)).sort_values("Cluster")
    fig = px.box(d, x="Cluster", y=column, color="Cluster",
                 color_discrete_map=cluster_color_map(n_clusters), log_y=log, height=380)
    fig.update_layout(showlegend=False, margin=dict(l=0, r=0, t=10, b=0))
    return fig


def stacked_share(df, group, category, order, colors, title=None, label=None):
    """100% stacked bars: share of `category` within each `group`."""
    ct = pd.crosstab(df[group], df[category], normalize="index") * 100
    label = label or (lambda i: f"Cluster {int(i)}")
    fig = go.Figure()
    for cat in order:
        if cat in ct.columns:
            fig.add_bar(x=[label(i) for i in ct.index], y=ct[cat],
                        name=cat, marker_color=colors[cat])
    fig.update_layout(barmode="stack", height=320, yaxis_title="% of samples",
                      margin=dict(l=0, r=0, t=30 if title else 10, b=0), title=title,
                      legend=dict(orientation="h", y=-0.2))
    return fig
