"""Page 3 - About the Developer."""
import streamlit as st

from core import ui

# ---- EDIT THESE PLACEHOLDERS -------------------------------------------------
DEVELOPER = {
    "Name": "Peter Ling Mang",
    "Email": "peterlingmang@parami.edu.mm / peterlingmang@gmail.com",
    "University": "Parami University",
    "Class Year": "[Class of 2027]",
    "Project Title": "Interactive Water Quality Prediction and Analysis Web Application",
}
# ------------------------------------------------------------------------------

ui.inject_css()
ui.page_header("About the Developer", "Academic project profile")

st.subheader(DEVELOPER["Name"])
for label in ["Email", "University", "Class Year", "Project Title"]:
    c1, c2 = st.columns([1, 3])
    c1.markdown(f"**{label}**")
    c2.markdown(DEVELOPER[label])

st.divider()
st.subheader("About this project")
st.markdown(
    "This web application turns two machine-learning notebooks into an interactive tool for exploring "
    "water quality. Users can enter measurements from a field tester, obtain a prediction, explore "
    "sampling locations on a map and inspect the clusters found in the data.")

a, b = st.columns(2, gap="large")
with a:
    st.markdown("**Surface water** (California)")
    st.markdown(
        "- Data: USGS / Water Quality Portal samples, 2010 – 2025\n"
        "- Inputs: pH, specific conductivity, temperature\n"
        "- Models: Random Forest estimates the probability of low dissolved oxygen (< 5 mg/L) and "
        "high turbidity (> 5 NTU)\n"
        "- Clustering: K-Means with PCA (3 clusters)")
with b:
    st.markdown("**Groundwater** (United States)")
    st.markdown(
        "- Data: USGS groundwater samples within 1.61 km of oil and gas wells\n"
        "- Inputs: pH, conductivity, temperature, optional laboratory values and well details\n"
        "- Models: rule-based acceptability check and a Random Forest classifier "
        "(Acceptable / Marginal / Exceeds)\n"
        "- Clustering: K-Means with PCA (2 clusters)")

st.subheader("Methods in brief")
st.markdown(
    "- Samples were reduced to one row each; impossible values were removed and extreme but real "
    "values kept.\n"
    "- Models were validated on **unseen stations or watersheds**, not random rows, to avoid "
    "over-optimistic results.\n"
    "- Several classifiers were compared by group-aware cross-validation; the best was kept.\n"
    "- Models were trained offline; the app loads them and does not retrain on each visit.")

st.subheader("Limitations")
st.warning(
    "Quality classes use **taste and acceptability limits**, not health limits. Results are indicative, "
    "are not validated for new regions or organisations, and must not be used to decide whether water "
    "is safe to drink. Bacteria, nutrients, metals and pesticides are not covered.")

st.subheader("Technology")
st.markdown("Python · Streamlit · scikit-learn · pandas · Plotly. Data: U.S. Geological Survey / "
            "Water Quality Portal.")
