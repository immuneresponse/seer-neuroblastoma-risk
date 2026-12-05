# Pediatric Neuroblastoma ML Risk Stratification (SEER 2000–2022)

Interactive GitHub Pages web application and reproducible survival modeling pipeline for pediatric neuroblastoma using Surveillance, Epidemiology, and End Results (SEER) registry data (2000–2022, ICD-O-3 `9500/3`).

- **Study**: *AI-Based Prediction Model and Precise Risk Stratification in Pediatric Neuroblastoma: A SEER Database Analysis* (J. Song, C. Kim, M. Rossip, H. Ku, A. Freiberg — ESMO 2025, `1737eP`)
- **Companion Web Interface**: [`https://neuroblastoma.netlify.app/`](https://neuroblastoma.netlify.app/)
- **Client-Side Architecture**: Precomputed exact LightGBM, Random Forest, Logistic Regression, and TreeSHAP bundle (`data/model_bundle.js`) enabling zero-latency browser inference with no external server required.

> **NCI SEER Data Use Agreement (DUA) Notice**: Per SEER DUA terms prohibiting public redistribution of individual-level case listings, raw case data (`SEER_NBS.csv`) are excluded via `.gitignore`, and sub-cell counts `< 11` are suppressed in all exported tables.

## Summary of Model & Survival Analysis

- **Cohort Curation**: `3,313` SEER records (`2000–2022`) deduplicated to `3,284` unique patients (`3,272` with valid survival months; `2,507` with `≥60`-month follow-up or `≤60`-month event for binary 5-year classification).
- **Stage Harmonization (`94.3%` Complete)**: Sequential unification of `Combined Summary Stage (2004+)`, `Summary Stage 2000`, and `SEER Historic Stage A` (`100.0%` concordance across `557` overlapping cases).
- **Overall & Subgroup Survival (`N = 3,272`)**:
  - **Overall**: `76.7%` 5-year OS (`78.8%` 5-year cause-specific survival)
  - **Era Progress (`p = 0.0005` OS)**: `72.9%` (`2000–2007`) → `78.1%` (`2008–2014`) → `80.4%` (`2015–2022`)
  - **Age**: `<1y: 91.0%` · `1–4y: 70.7%` · `5–9y: 59.5%` · `10–14y: 57.3%` · `15–19y: 41.0%`
  - **Primary Site**: `Head/Neck (extracranial): 93.3%` · `Thoracic: 91.8%` · `Abdominal/Pelvic: 77.7%` · `Adrenal: 71.5%`
  - **Sex**: `Female: 77.9%` vs `Male: 75.7%`
  - **Race/Ethnicity**: `NH White: 78.9%` · `Hispanic: 76.0%` · `NH Asian/PI: 74.6%` · `NH Black: 68.7%`
- **Diagnosis-Time LightGBM + TreeSHAP Performance** (`n = 2,507`, 75/25 stratified split):
  - **5-Fold CV ROC AUC**: `0.771 ± 0.022` | **Hold-Out Test ROC AUC (`n = 627`)**: `0.789`
  - **Single-Feature Ablation (Test AUC)**: Stage-only `0.702` · Age-only `0.685` · Site-only `0.629`
  - **Average Precision**: `0.909` | **Brier Score**: `0.157` | **Harrell's C-index**: `0.737` (Test) / `0.719` (Full)
  - **Time-Horizon Test AUCs**: `0.669` (`12m`) · `0.774` (`36m`) · `0.789` (`60m`)
  - **Sensitivity Analyses**: `AUC = 0.798` excluding CNS neuroblastoma (`ICCC 62.9`, `N = 3,171`); `AUC = 0.775` for ages `0–14y` (`N = 3,250`); `AUC = 0.789` with full 11-variable clinical+treatment model
  - **Risk Tertile 5-Year KM OS (`n = 627` Test)**: Low `93.9%` · Intermediate `78.4%` · High `47.7%` (`p = 4.43e-32`)
  - **Multivariable Cox PH**: ML survival score remains independently prognostic (`HR = 0.710`, 95% CI `0.586–0.859`, `p = 0.00044` per `+10%` predicted survival)
  - **Decision Curve Analysis**: Positive net benefit above `Treat-All` and `Stage-Only` across `10%–55%` mortality thresholds.

## Repository Structure

- `index.html`, `assets/style.css`, `assets/app.js` — Client-side interactive risk calculator, TreeSHAP waterfall, Kaplan–Meier plotter, ROC/calibration/DCA visualizations, literature context, and Table 1.
- `data/model_bundle.json` & `data/model_bundle.js` — Precomputed cohort summaries, validation curves, and exact 1,000-profile model predictions and TreeSHAP attributions (`max additivity error <= 7.1e-15`).
- `scripts/train_and_export.py` — End-to-end reproducible Python pipeline.

## Reproducing Locally

Place an authorized SEER export at `SEER_NBS.csv` and run:

```bash
python scripts/train_and_export.py
python3 -m http.server 8000
```

*Disclaimer: For epidemiological research and educational use only. SEER does not include MYCN amplification, 11q aberration, DNA ploidy, or Shimada histology required for clinical INRG treatment assignment.*
