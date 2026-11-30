# Water Quality Prediction and Analysis (Streamlit)

Interactive web app built from two notebooks: **Surface Water** (California) and **Groundwater**
(US, near oil and gas wells). Each page lets users enter parameters, get a prediction, explore a map
and inspect K-Means clusters. A third page is an editable developer profile.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repository (all files, including `data/` and `models/`; about 15 MB).
2. On share.streamlit.io choose **New app**, select the repo, branch, and set **Main file path** to `app.py`.
3. Deploy. No secrets or raw data are needed.

The two raw CSV files (62 MB and 134 MB) are **not** needed by the app and are excluded by `.gitignore`.

## Project layout
```
app.py                     entry point and navigation (3 pages)
views/surface_page.py      Page 1  surface water
views/groundwater_page.py  Page 2  groundwater
views/about_page.py        Page 3  developer profile  <- edit the DEVELOPER dict at the top
core/groundwater.py        notebook logic: cleaning, rules, Random Forest, K-Means, prediction
core/surface.py            notebook logic: pivot, targets, models, K-Means, prediction
core/loader.py             cached loading of data and models (retrains if scikit-learn differs)
core/ui.py                 shared widgets, charts, maps
prepare_data.py            one-time script: raw CSVs -> data/ and models/
data/                      compact processed samples (csv.gz) and reference ranges
models/                    trained models, cluster models, metrics (json)
```

## Regenerating data and models
```bash
python prepare_data.py --groundwater All_GWQ_Data_1_61km_From_OW.csv --surface resultphyschem.csv
```
This repeats the notebooks' cleaning, labelling, cross-validation, model fitting and clustering
(same seeds and splits) and rewrites `data/` and `models/`.

## What each page contains
| Tab | Surface water | Groundwater |
|---|---|---|
| Test a sample | pH, conductivity, temperature (+ optional TDS) -> probability of low DO and high turbidity, guideline check, cluster | pH, conductivity (+ optional temperature, TDS, Cl, SO4, Ca, Alk, well depth, location) -> rule class, ML class with probabilities, per-parameter table, cluster |
| Map | Stations coloured by low-DO share, turbidity share, pH or conductivity; your sample as a pin | Sampled wells by quality class or chemistry, state/class filters, quality by state; your sample as a pin |
| Clustering | K-Means (k=3) profile, PCA plot, parameter box plots, cluster map | K-Means (k=2) profile, PCA plot, quality share per cluster, cluster map |
| Data and model | Distributions, correlation, model comparison, strict tests, feature importance | Same, plus rule-vs-ML comparison |

## Notes
- Input limits come from the dataset (minimum/maximum); values outside the 1st-99th percentile
  of the training data trigger a warning because the models cannot extrapolate.
- Quality classes are **taste/acceptability limits**, not health limits. The surface-water risk
  models score ROC-AUC 0.64 / 0.56 when whole organisations are held out; the app says so next to
  every prediction.
- The groundwater notebook has no water-quality index, so its rule-based classification and ML
  classification are the supported results.
