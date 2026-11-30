# Water Quality Prediction and Analysis 

An interactive Streamlit web app for testing and exploring water quality, built from two
machine-learning projects: surface water (California) and groundwater (United States).

Live app: [StreamlitApp](https://waterqualityprediction-project.streamlit.app/)

## Features
- Surface water: enter pH, conductivity and temperature to estimate the probability of low
  dissolved oxygen and high turbidity.
- Groundwater: enter pH and conductivity (plus optional lab values) to get a rule-based class
  and a Random Forest class (Acceptable / Marginal / Exceeds).
- Interactive maps of sampling locations, coloured by quality or chemistry.
- K-Means clustering with PCA plots and cluster maps.
- Supporting charts: distributions, correlations, model performance.

## Data
- Surface water: USGS / Water Quality Portal, California, 2010–2025.
- Groundwater: USGS samples within 1.61 km of oil and gas wells.

The raw CSVs are not included (too large). data/ holds compact processed versions.

## Methods
- Cleaning to one row per sample; impossible values removed, extreme real values kept.
- Classifiers compared with group-aware cross-validation (by station or watershed).
- Best model: Random Forest. Clustering: K-Means (k = 3 surface, k = 2 groundwater).

## Limitations
Quality classes use taste and acceptability limits, not health limits. Results are indicative
only and must not be used to decide whether water is safe to drink. Surface-water risk models
generalise poorly to new organisations (ROC-AUC about 0.5–0.6).

## Run locallypip install -r requirements.txt
streamlit run app.py

## Project structureapp.py          entry point
views/          the three pages
core/           model, data and plotting logic
data/, models/  processed data and trained models
prepare_data.py regenerates data/ and models/ from the raw CSVs

## Author
Peter Ling Mang · Parami University · Class of 2027 · peterlingmang@parami.edu.mm/peterlingmang@gmail.com
