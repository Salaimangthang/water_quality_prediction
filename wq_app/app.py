"""Water Quality Prediction and Analysis - Streamlit entry point.

Run locally:   streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="Water Quality Prediction and Analysis",
                   page_icon=":material/water_drop:", layout="wide")

pages = [
    st.Page("views/surface_page.py", title="Surface Water", icon=":material/waves:",
            url_path="surface-water", default=True),
    st.Page("views/groundwater_page.py", title="Groundwater", icon=":material/water_drop:",
            url_path="groundwater"),
    st.Page("views/about_page.py", title="About the Developer", icon=":material/school:",
            url_path="about"),
]
st.navigation(pages).run()
