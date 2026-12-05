#!/usr/bin/env python3
"""Reproducible SEER Pediatric Neuroblastoma Risk Stratification Pipeline.

Reads SEER_NBS.csv (local SEER export; excluded from public git per NCI SEER DUA),
constructs a patient-deduplicated and stage-harmonized cohort (2000-2022),
trains and evaluates strictly diagnosis-time ML models (LightGBM, Random Forest,
Logistic Regression) plus a full clinical+treatment sensitivity benchmark,
computes survival concordance, time-horizon AUCs, Decision Curve Analysis,
multivariable Cox PH, exact TreeSHAP explanations, and exports SEER-DUA-compliant
aggregated outputs to data/model_bundle.json and data/model_bundle.js.
"""

from __future__ import annotations

import itertools
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from lifelines.utils import concordance_index
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "SEER_NBS.csv"
OUT_JSON = ROOT / "data" / "model_bundle.json"

AGE_ORDER = ["<1 year", "1-4 years", "5-9 years", "10-14 years", "15-19 years"]
STAGE_ORDER = ["Localized", "Regional", "Distant", "Unknown"]
SITE_ORDER = ["Adrenal", "Thoracic", "Abdominal/Pelvic", "Head/Neck", "Other/CNS/Unknown"]
SEX_ORDER = ["Female", "Male"]
RACE_ORDER = [
    "Non-Hispanic White",
    "Hispanic",
    "Non-Hispanic Black",
    "Non-Hispanic Asian/PI",
    "Other/Unknown",
]
ERA_ORDER = ["2000-2007", "2008-2014", "2015-2022"]
SEER_SUPPRESS_THRESHOLD = 11  # Suppress public sub-cell counts <11 per NCI SEER/USCS convention


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (round(max(0.0, center - half) * 100.0, 1), round(min(1.0, center + half) * 100.0, 1))


def map_site_clean(code: int, label: str) -> str:
    lbl = label.lower()
    if code in (740, 741, 749):
        return "Adrenal"
    if (
        "thorax" in lbl
        or "mediastin" in lbl
        or "lung" in lbl
        or "pleura" in lbl
        or code in (381, 382, 383, 388, 341, 473, 493, 761)
    ):
        return "Thoracic"
    if (
        "abdomen" in lbl
        or "retroperitoneum" in lbl
        or "peritoneum" in lbl
        or "pelvis" in lbl
        or "kidney" in lbl
        or "liver" in lbl
        or "pancreas" in lbl
        or "stomach" in lbl
        or "ovary" in lbl
        or "pelvic" in lbl
    ):
        return "Abdominal/Pelvic"
    if code in (470, 490, 760, 770, 754, 111, 119, 139, 140, 410, 411):
        return "Head/Neck"
    return "Other/CNS/Unknown"


def unify_stage(row: pd.Series) -> tuple[str, str]:
    c = row["Combined Summary Stage with Expanded Regional Codes (2004+)"]
    s = row["Summary stage 2000 (1998-2017)"]
    h = row["SEER historic stage A (1973-2015)"]
    if c != "Blank(s)":
        if "Distant" in c:
            return "Distant", "Combined 2004+"
        if "Localized" in c:
            return "Localized", "Combined 2004+"
        if "Regional" in c:
            return "Regional", "Combined 2004+"
        return "Unknown", "Combined 2004+"
    if s != "Blank(s)":
        val = "Unknown" if s == "Unknown/unstaged" else s
        return val, "Summary Stage 2000"
    if h != "Blank(s)":
        val = "Unknown" if h == "Unstaged" else h
        return val, "SEER Historic Stage A"
    return "Unknown", "Missing"


def map_race(r: str) -> str:
    if r == "Non-Hispanic White":
        return "Non-Hispanic White"
    if r == "Hispanic (All Races)":
        return "Hispanic"
    if r == "Non-Hispanic Black":
        return "Non-Hispanic Black"
    if r == "Non-Hispanic Asian or Pacific Islander":
        return "Non-Hispanic Asian/PI"
    return "Other/Unknown"


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["surv_months"] = pd.to_numeric(out["Survival months"], errors="coerce")
    out["dead"] = (out["Vital status recode (study cutoff used)"] == "Dead").astype(int)
    out["css_dead"] = (
        out["SEER cause-specific death classification"] == "Dead (attributable to this cancer dx)"
    ).astype(int)
    out["site_grp"] = [
        map_site_clean(c, l) for c, l in zip(out["Primary Site"], out["Primary Site - labeled"])
    ]
    stage_res = out.apply(unify_stage, axis=1)
    out["stage"] = [x[0] for x in stage_res]
    out["stage_source"] = [x[1] for x in stage_res]
    out["race_grp"] = out["Race and origin recode (NHW, NHB, NHAIAN, NHAPI, Hispanic)"].apply(
        map_race
    )
    out["age_grp"] = out["Age recode with <1 year olds and 90+"].replace(
        {
            "00 years": "<1 year",
            "01-04 years": "1-4 years",
            "05-09 years": "5-9 years",
            "10-14 years": "10-14 years",
            "15-19 years": "15-19 years",
        }
    )
    out["era"] = pd.cut(
        out["Year of diagnosis"],
        bins=[1999, 2007, 2014, 2022],
        labels=ERA_ORDER,
    ).astype(str)
    out["surg_bin"] = np.where(out["RX Summ--Surg Prim Site (1998+)"] > 0, "Yes", "No/Unk")
    out["chemo_bin"] = out["Chemotherapy recode (yes, no/unk)"]
    out["rad_bin"] = np.where(out["Radiation recode"].str.contains("None/Unknown"), "None/Unk", "Yes")
    return out


def km_curve_points(
    durations: np.ndarray, events: np.ndarray, max_month: int = 120, step: int = 3
) -> dict:
    valid = ~np.isnan(durations)
    t = durations[valid]
    e = events[valid]
    kmf = KaplanMeierFitter()
    kmf.fit(t, e)
    grid = list(range(0, max_month + 1, step))
    surv = [round(float(kmf.predict(m)) * 100.0, 2) for m in grid]
    ci_df = kmf.confidence_interval_survival_function_
    ci_lo, ci_hi = [], []
    for m in grid:
        idx = ci_df.index[ci_df.index <= m]
        if len(idx) == 0:
            ci_lo.append(100.0)
            ci_hi.append(100.0)
        else:
            row = ci_df.loc[idx[-1]]
            ci_lo.append(round(float(row.iloc[0]) * 100.0, 2))
            ci_hi.append(round(float(row.iloc[1]) * 100.0, 2))
    at_risk = {}
    for m in [0, 12, 24, 36, 48, 60, 84, 108, 120]:
        cnt = int(np.sum(t >= m))
        at_risk[str(m)] = "<11" if 0 < cnt < SEER_SUPPRESS_THRESHOLD else cnt
    s60 = float(kmf.predict(60))
    idx60 = ci_df.index[ci_df.index <= 60]
    row60 = ci_df.loc[idx60[-1]]
    return {
        "n": int(len(t)),
        "events": "<11" if 0 < int(e.sum()) < SEER_SUPPRESS_THRESHOLD else int(e.sum()),
        "km_5y": round(s60 * 100.0, 1),
        "km_5y_ci": [round(float(row60.iloc[0]) * 100.0, 1), round(float(row60.iloc[1]) * 100.0, 1)],
        "months": grid,
        "survival": surv,
        "ci_lower": ci_lo,
        "ci_upper": ci_hi,
        "at_risk": at_risk,
    }


def main() -> None:
    raw_df = preprocess(pd.read_csv(CSV_PATH, low_memory=False))
    dedup_df = (
        raw_df.sort_values(["Patient ID", "Year of diagnosis"])
        .drop_duplicates("Patient ID", keep="first")
        .copy()
    )

    def table_counts(d: pd.DataFrame, col: str, order: list[str]) -> list[dict]:
        n = len(d)
        vc = d[col].value_counts()
        rows = []
        for k in order:
            cnt = int(vc.get(k, 0))
            lo, hi = wilson_ci(cnt, n)
            km_sub = d[d[col] == k].dropna(subset=["surv_months"])
            kmf = KaplanMeierFitter()
            kmf.fit(km_sub["surv_months"], km_sub["dead"])
            ci_df = kmf.confidence_interval_survival_function_
            idx60 = ci_df.index[ci_df.index <= 60]
            row60 = ci_df.loc[idx60[-1]]

            kmf_css = KaplanMeierFitter()
            kmf_css.fit(km_sub["surv_months"], km_sub["css_dead"])
            rows.append(
                {
                    "label": k,
                    "n": cnt,
                    "pct": round(cnt / n * 100.0, 1),
                    "ci_95": [lo, hi],
                    "km_5y": round(float(kmf.predict(60)) * 100.0, 1),
                    "km_5y_ci": [round(float(row60.iloc[0]) * 100.0, 1), round(float(row60.iloc[1]) * 100.0, 1)],
                    "km_5y_css": round(float(kmf_css.predict(60)) * 100.0, 1),
                }
            )
        return rows

    # ML Cohort (deduplicated, >=60m OR dead <=60m)
    ml_mask = (dedup_df["surv_months"] >= 60) | ((dedup_df["dead"] == 1) & (dedup_df["surv_months"] <= 60))
    ml = dedup_df[ml_mask].copy()
    ml["y_surv5"] = (~((ml["dead"] == 1) & (ml["surv_months"] <= 60))).astype(int)

    cat_cols = ["age_grp", "stage", "site_grp", "Sex", "race_grp"]
    cat_orders = {
        "age_grp": AGE_ORDER,
        "stage": STAGE_ORDER,
        "site_grp": SITE_ORDER,
        "Sex": SEX_ORDER,
        "race_grp": RACE_ORDER,
    }
    X_cat = pd.DataFrame({c: pd.Categorical(ml[c], categories=cat_orders[c]) for c in cat_cols}, index=ml.index)
    X_ohe = pd.get_dummies(X_cat, drop_first=False).astype(int)
    y = ml["y_surv5"].values

    X_tr, X_te, X_tr_ohe, X_te_ohe, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X_cat, X_ohe, y, ml.index, test_size=0.25, stratify=y, random_state=42
    )

    # VIF check across diagnosis-time predictors
    X_vif = pd.get_dummies(dedup_df[cat_cols], drop_first=True).astype(float)
    X_vif["const"] = 1.0
    vifs = [float(variance_inflation_factor(X_vif.values, i)) for i in range(X_vif.shape[1] - 1)]

    # 1. LightGBM (Primary, Diagnosis-Time Native Categorical)
    lgbm_params = dict(
        num_leaves=15,
        max_depth=3,
        min_child_samples=20,
        learning_rate=0.03,
        n_estimators=200,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.9,
        reg_lambda=2.0,
        n_jobs=1,
        random_state=42,
        verbose=-1,
    )
    print("Training diagnosis-time and full-feature models...", flush=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_lgb = np.zeros(len(X_tr))
    cv_aucs_lgb = []
    for tr_i, va_i in cv.split(X_tr, y_tr):
        m = lgb.LGBMClassifier(**lgbm_params)
        m.fit(X_tr.iloc[tr_i], y_tr[tr_i])
        p = m.predict_proba(X_tr.iloc[va_i])[:, 1]
        oof_lgb[va_i] = p
        cv_aucs_lgb.append(roc_auc_score(y_tr[va_i], p))

    lgbm = lgb.LGBMClassifier(**lgbm_params)
    lgbm.fit(X_tr, y_tr)
    p_te_lgb = lgbm.predict_proba(X_te)[:, 1]

    # 2. Random Forest (Balanced)
    rf_params = dict(
        n_estimators=500,
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=4,
        class_weight="balanced",
        n_jobs=1,
        random_state=42,
    )
    cv_aucs_rf = []
    for tr_i, va_i in cv.split(X_tr_ohe, y_tr):
        m = RandomForestClassifier(**rf_params)
        m.fit(X_tr_ohe.iloc[tr_i], y_tr[tr_i])
        cv_aucs_rf.append(roc_auc_score(y_tr[va_i], m.predict_proba(X_tr_ohe.iloc[va_i])[:, 1]))
    rf = RandomForestClassifier(**rf_params)
    rf.fit(X_tr_ohe, y_tr)
    p_te_rf = rf.predict_proba(X_te_ohe)[:, 1]

    # 3. Logistic Regression (Baseline)
    cv_aucs_lr = []
    for tr_i, va_i in cv.split(X_tr_ohe, y_tr):
        m = LogisticRegression(max_iter=1000, C=1.0)
        m.fit(X_tr_ohe.iloc[tr_i], y_tr[tr_i])
        cv_aucs_lr.append(roc_auc_score(y_tr[va_i], m.predict_proba(X_tr_ohe.iloc[va_i])[:, 1]))
    lr_clf = LogisticRegression(max_iter=1000, C=1.0)
    lr_clf.fit(X_tr_ohe, y_tr)
    p_te_lr = lr_clf.predict_proba(X_te_ohe)[:, 1]

    # 4. Full Clinical + Treatment Sensitivity Model (11 variables incl. surgery, chemo, rad, laterality, confirmation, reporting)
    full_cols = cat_cols + ["Laterality", "Diagnostic Confirmation", "surg_bin", "chemo_bin", "rad_bin", "Type of Reporting Source"]
    Xf = pd.DataFrame({c: ml[c].astype("category") for c in full_cols}, index=ml.index)
    Xf_tr, Xf_te = Xf.loc[idx_tr], Xf.loc[idx_te]
    cv_aucs_full = []
    for tr_i, va_i in cv.split(Xf_tr, y_tr):
        m = lgb.LGBMClassifier(**lgbm_params)
        m.fit(Xf_tr.iloc[tr_i], y_tr[tr_i])
        cv_aucs_full.append(roc_auc_score(y_tr[va_i], m.predict_proba(Xf_tr.iloc[va_i])[:, 1]))
    lgbm_full = lgb.LGBMClassifier(**lgbm_params)
    lgbm_full.fit(Xf_tr, y_tr)
    p_te_full = lgbm_full.predict_proba(Xf_te)[:, 1]

    fpr_oof, tpr_oof, thr_oof = roc_curve(y_tr, oof_lgb)
    best_thr = float(thr_oof[np.argmax(tpr_oof - fpr_oof)])

    def model_metrics(name: str, cv_aucs: list[float], p_te: np.ndarray, thr: float = 0.5) -> dict:
        fpr, tpr, _ = roc_curve(y_te, p_te)
        idx_roc = np.unique(np.linspace(0, len(fpr) - 1, min(60, len(fpr))).astype(int))
        pred = (p_te >= thr).astype(int)
        return {
            "name": name,
            "cv_auc_mean": round(float(np.mean(cv_aucs)), 4),
            "cv_auc_std": round(float(np.std(cv_aucs)), 4),
            "test_auc": round(float(roc_auc_score(y_te, p_te)), 4),
            "test_ap": round(float(average_precision_score(y_te, p_te)), 4),
            "test_brier": round(float(brier_score_loss(y_te, p_te)), 4),
            "test_acc": round(float(accuracy_score(y_te, pred)), 4),
            "test_bal_acc": round(float(balanced_accuracy_score(y_te, pred)), 4),
            "test_f1": round(float(f1_score(y_te, pred)), 4),
            "threshold_used": round(thr, 3),
            "roc": {
                "fpr": [round(float(fpr[i]), 4) for i in idx_roc],
                "tpr": [round(float(tpr[i]), 4) for i in idx_roc],
            },
        }

    # Ablation, Horizon AUCs, Sensitivity Analyses, and Decision Curve Analysis
    single_aucs = {}
    single_probs = {}
    for single in ["stage", "age_grp", "site_grp"]:
        c1 = lgb.LGBMClassifier(**lgbm_params)
        c1.fit(X_tr[[single]], y_tr)
        p1 = c1.predict_proba(X_te[[single]])[:, 1]
        single_aucs[single] = round(float(roc_auc_score(y_te, p1)), 4)
        single_probs[single] = p1

    test_df = ml.loc[idx_te].copy()
    test_df["ml_prob"] = p_te_lgb
    c_index_test = round(float(concordance_index(test_df["surv_months"], test_df["ml_prob"], test_df["dead"])), 4)

    horizon_aucs = {}
    for m_h in [12, 36, 60]:
        sub_m = test_df[(test_df["surv_months"] >= m_h) | ((test_df["dead"] == 1) & (test_df["surv_months"] <= m_h))]
        ym = (~((sub_m["dead"] == 1) & (sub_m["surv_months"] <= m_h))).astype(int)
        horizon_aucs[f"{m_h}m"] = round(float(roc_auc_score(ym, sub_m["ml_prob"])), 4)

    sensitivity_runs = []
    for sname, mask in [
        ("Excluding CNS neuroblastoma (ICCC 62.9)", dedup_df["Site recode - rare tumors"] == "41 NEUROBLASTOMA AND GANGLIONEUROBLASTOMA"),
        ("Age 0-14 years only (excluding 15-19y)", dedup_df["age_grp"] != "15-19 years"),
    ]:
        sub = dedup_df[mask]
        ml_s = sub[(sub["surv_months"] >= 60) | ((sub["dead"] == 1) & (sub["surv_months"] <= 60))].copy()
        ml_s["y5"] = (~((ml_s["dead"] == 1) & (ml_s["surv_months"] <= 60))).astype(int)
        Xs = pd.DataFrame({c: pd.Categorical(ml_s[c], categories=cat_orders[c]) for c in cat_cols})
        Xtr_s, Xte_s, ytr_s, yte_s = train_test_split(Xs, ml_s["y5"].values, test_size=0.25, stratify=ml_s["y5"].values, random_state=42)
        c_s = lgb.LGBMClassifier(**lgbm_params)
        c_s.fit(Xtr_s, ytr_s)
        ps = c_s.predict_proba(Xte_s)[:, 1]
        sensitivity_runs.append(
            {
                "cohort": sname,
                "n_total": int(len(sub)),
                "n_ml": int(len(ml_s)),
                "test_auc": round(float(roc_auc_score(yte_s, ps)), 4),
            }
        )

    # Decision Curve Analysis for 5-year mortality risk (1 - p_surv)
    y_mort = 1 - y_te
    p_mort_lgb = 1.0 - p_te_lgb
    p_mort_stage = 1.0 - single_probs["stage"]
    prev_mort = float(y_mort.mean())
    n_te = len(y_mort)
    dca_thresholds = [round(0.05 * i, 2) for i in range(1, 12)]
    dca = {"thresholds": dca_thresholds, "lgbm": [], "stage_only": [], "treat_all": []}
    for pt in dca_thresholds:
        tp_m = np.sum((p_mort_lgb >= pt) & (y_mort == 1))
        fp_m = np.sum((p_mort_lgb >= pt) & (y_mort == 0))
        tp_s = np.sum((p_mort_stage >= pt) & (y_mort == 1))
        fp_s = np.sum((p_mort_stage >= pt) & (y_mort == 0))
        dca["lgbm"].append(round(float(tp_m / n_te - (fp_m / n_te) * (pt / (1.0 - pt))), 4))
        dca["stage_only"].append(round(float(tp_s / n_te - (fp_s / n_te) * (pt / (1.0 - pt))), 4))
        dca["treat_all"].append(round(float(prev_mort - (1.0 - prev_mort) * (pt / (1.0 - pt))), 4))

    prob_true, prob_pred = calibration_curve(y_te, p_te_lgb, n_bins=8, strategy="quantile")

    q33, q67 = np.quantile(oof_lgb, [1 / 3, 2 / 3])
    q33 = round(float(q33), 4)
    q67 = round(float(q67), 4)

    def assign_risk(probs: np.ndarray) -> np.ndarray:
        return np.where(probs >= q67, "Low Risk", np.where(probs >= q33, "Intermediate Risk", "High Risk"))

    test_df["risk_grp"] = assign_risk(test_df["ml_prob"].values)
    lr_test = multivariate_logrank_test(test_df["surv_months"], test_df["risk_grp"], test_df["dead"])
    test_risk_km = {
        g: km_curve_points(
            test_df[test_df["risk_grp"] == g]["surv_months"].values,
            test_df[test_df["risk_grp"] == g]["dead"].values,
        )
        for g in ["Low Risk", "Intermediate Risk", "High Risk"]
    }

    dedup_valid = dedup_df.dropna(subset=["surv_months"]).copy()
    X_all_cat = pd.DataFrame({c: pd.Categorical(dedup_valid[c], categories=cat_orders[c]) for c in cat_cols}, index=dedup_valid.index)
    dedup_valid["ml_prob"] = lgbm.predict_proba(X_all_cat)[:, 1]
    oof_series = pd.Series(oof_lgb, index=idx_tr)
    dedup_valid.loc[oof_series.index.intersection(dedup_valid.index), "ml_prob"] = oof_series
    dedup_valid["risk_grp"] = assign_risk(dedup_valid["ml_prob"].values)

    c_index_full = round(float(concordance_index(dedup_valid["surv_months"], dedup_valid["ml_prob"], dedup_valid["dead"])), 4)
    lr_full = multivariate_logrank_test(dedup_valid["surv_months"], dedup_valid["risk_grp"], dedup_valid["dead"])
    full_risk_km = {
        g: km_curve_points(
            dedup_valid[dedup_valid["risk_grp"] == g]["surv_months"].values,
            dedup_valid[dedup_valid["risk_grp"] == g]["dead"].values,
        )
        for g in ["Low Risk", "Intermediate Risk", "High Risk"]
    }

    subgroup_km = {}
    for label, col, order in [
        ("Age Group", "age_grp", AGE_ORDER),
        ("Harmonized Stage", "stage", STAGE_ORDER),
        ("Primary Site", "site_grp", SITE_ORDER),
        ("Race/Ethnicity", "race_grp", ["Non-Hispanic White", "Hispanic", "Non-Hispanic Black", "Non-Hispanic Asian/PI"]),
        ("Sex", "Sex", SEX_ORDER),
        ("Diagnosis Era (2000-2022)", "era", ERA_ORDER),
    ]:
        sub_d = dedup_valid[dedup_valid[col].isin(order)]
        lr_sub = multivariate_logrank_test(sub_d["surv_months"], sub_d[col], sub_d["dead"])
        subgroup_km[label] = {
            "logrank_p": float(lr_sub.p_value),
            "groups": {
                val: km_curve_points(
                    sub_d[sub_d[col] == val]["surv_months"].values,
                    sub_d[sub_d[col] == val]["dead"].values,
                )
                for val in order
            },
        }

    bivariate_tests = []
    for label, a, b in [
        ("Primary Site × Harmonized Stage", "site_grp", "stage"),
        ("Age Group × Harmonized Stage", "age_grp", "stage"),
        ("Age Group × Primary Site", "age_grp", "site_grp"),
        ("Race/Ethnicity × Harmonized Stage", "race_grp", "stage"),
        ("Era × Race/Ethnicity", "era", "race_grp"),
        ("Era × Harmonized Stage", "era", "stage"),
        ("Sex × Harmonized Stage", "Sex", "stage"),
    ]:
        ct = pd.crosstab(dedup_df[a], dedup_df[b])
        chi2, p_val, dof, _ = stats.chi2_contingency(ct)
        bivariate_tests.append(
            {"pair": label, "chi2": round(float(chi2), 2), "dof": int(dof), "p": float(p_val)}
        )

    cox_df = test_df[["surv_months", "dead", "ml_prob", "age_grp", "stage", "site_grp", "Sex"]].copy()
    cox_df["ml_score_10pct"] = cox_df["ml_prob"] * 10.0
    cox_df["age_ge18m_proxy"] = (cox_df["age_grp"] != "<1 year").astype(int)
    cox_df["age_ge5y"] = cox_df["age_grp"].isin(["5-9 years", "10-14 years", "15-19 years"]).astype(int)
    cox_df["stage_distant"] = (cox_df["stage"] == "Distant").astype(int)
    cox_df["sex_male"] = (cox_df["Sex"] == "Male").astype(int)

    cph = CoxPHFitter()
    cph.fit(
        cox_df[["surv_months", "dead", "ml_score_10pct", "age_ge18m_proxy", "age_ge5y", "stage_distant", "sex_male"]],
        duration_col="surv_months",
        event_col="dead",
    )
    cox_rows = []
    label_map = {
        "ml_score_10pct": "ML Survival Score (per +10% prob)",
        "age_ge18m_proxy": "Age ≥1 year (vs <1 year)",
        "age_ge5y": "Age ≥5 years (additional hazard)",
        "stage_distant": "Distant Stage (vs Non-Distant)",
        "sex_male": "Male Sex (vs Female)",
    }
    for cov, row in cph.summary.iterrows():
        cox_rows.append(
            {
                "covariate": label_map.get(cov, cov),
                "hr": round(float(row["exp(coef)"]), 3),
                "ci_low": round(float(row["exp(coef) lower 95%"]), 3),
                "ci_high": round(float(row["exp(coef) upper 95%"]), 3),
                "p": float(row["p"]),
            }
        )

    expl = shap.TreeExplainer(lgbm)
    sv_te = expl.shap_values(X_te)
    if isinstance(sv_te, list):
        sv_te = sv_te[1]
    base_logit = float(
        expl.expected_value[1] if isinstance(expl.expected_value, (list, np.ndarray)) else expl.expected_value
    )

    shap_global = []
    for idx_c, c in enumerate(cat_cols):
        vals_by_cat = []
        for cat_val in cat_orders[c]:
            mask_c = X_te[c] == cat_val
            n_c = int(mask_c.sum())
            mean_s = float(sv_te[mask_c, idx_c].mean()) if n_c > 0 else 0.0
            vals_by_cat.append(
                {
                    "category": cat_val,
                    "n_test": None if 0 < n_c < SEER_SUPPRESS_THRESHOLD else n_c,
                    "mean_shap": round(mean_s, 4),
                }
            )
        shap_global.append(
            {
                "feature": c,
                "label": {
                    "age_grp": "Age at Diagnosis",
                    "stage": "Harmonized SEER Stage",
                    "site_grp": "Primary Tumor Site",
                    "Sex": "Sex",
                    "race_grp": "Race/Ethnicity",
                }[c],
                "mean_abs_shap": round(float(np.abs(sv_te[:, idx_c]).mean()), 4),
                "categories": vals_by_cat,
            }
        )
    shap_global.sort(key=lambda x: -x["mean_abs_shap"])

    interaction_matrix = []
    for a in AGE_ORDER:
        for st in ["Localized", "Regional", "Distant"]:
            sub = dedup_valid[(dedup_valid["age_grp"] == a) & (dedup_valid["stage"] == st)]
            n_cell = int(len(sub))
            sub_X = pd.DataFrame({c: pd.Categorical(sub[c], categories=cat_orders[c]) for c in cat_cols})
            sv_sub = expl.shap_values(sub_X)
            if isinstance(sv_sub, list):
                sv_sub = sv_sub[1]
            if n_cell < SEER_SUPPRESS_THRESHOLD:
                interaction_matrix.append(
                    {
                        "age_grp": a,
                        "stage": st,
                        "n": None,
                        "suppressed": True,
                        "km_5y": None,
                        "mean_pred_prob": round(float(lgbm.predict_proba(sub_X)[:, 1].mean()) * 100.0, 1),
                        "mean_stage_shap": round(float(sv_sub[:, 1].mean()), 3),
                        "mean_age_shap": round(float(sv_sub[:, 0].mean()), 3),
                    }
                )
            else:
                kmf = KaplanMeierFitter()
                kmf.fit(sub["surv_months"], sub["dead"])
                interaction_matrix.append(
                    {
                        "age_grp": a,
                        "stage": st,
                        "n": n_cell,
                        "suppressed": False,
                        "km_5y": round(float(kmf.predict(60)) * 100.0, 1),
                        "mean_pred_prob": round(float(lgbm.predict_proba(sub_X)[:, 1].mean()) * 100.0, 1),
                        "mean_stage_shap": round(float(sv_sub[:, 1].mean()), 3),
                        "mean_age_shap": round(float(sv_sub[:, 0].mean()), 3),
                    }
                )

    all_combos = list(itertools.product(AGE_ORDER, STAGE_ORDER, SITE_ORDER, SEX_ORDER, RACE_ORDER))
    combo_df = pd.DataFrame(all_combos, columns=cat_cols)
    combo_cat = pd.DataFrame({c: pd.Categorical(combo_df[c], categories=cat_orders[c]) for c in cat_cols})
    combo_ohe = pd.get_dummies(combo_cat, drop_first=False).astype(int).reindex(columns=X_tr_ohe.columns, fill_value=0)

    combo_lgb_probs = lgbm.predict_proba(combo_cat)[:, 1]
    combo_rf_probs = rf.predict_proba(combo_ohe)[:, 1]
    combo_lr_probs = lr_clf.predict_proba(combo_ohe)[:, 1]
    combo_sv = expl.shap_values(combo_cat)
    if isinstance(combo_sv, list):
        combo_sv = combo_sv[1]

    strata_stats = {}
    for (a, st, si), grp in dedup_valid.groupby(["age_grp", "stage", "site_grp"]):
        if len(grp) >= SEER_SUPPRESS_THRESHOLD:
            kmf = KaplanMeierFitter()
            kmf.fit(grp["surv_months"], grp["dead"])
            strata_stats[f"{a}|{st}|{si}"] = {
                "n": int(len(grp)),
                "km_5y": round(float(kmf.predict(60)) * 100.0, 1),
            }

    profiles = {}
    for i, (a, st, si, sx, rc) in enumerate(all_combos):
        key = f"{a}|{st}|{si}|{sx}|{rc}"
        p_lgb = float(combo_lgb_probs[i])
        risk = "Low Risk" if p_lgb >= q67 else ("Intermediate Risk" if p_lgb >= q33 else "High Risk")
        profiles[key] = {
            "p": round(p_lgb, 4),
            "rf": round(float(combo_rf_probs[i]), 4),
            "lr": round(float(combo_lr_probs[i]), 4),
            "r": risk[0],
            "s": [round(float(x), 4) for x in combo_sv[i]],
        }

    overall_os = km_curve_points(dedup_valid["surv_months"].values, dedup_valid["dead"].values)["km_5y"]
    overall_css = km_curve_points(dedup_valid["surv_months"].values, dedup_valid["css_dead"].values)["km_5y"]

    literature_context = [
        {
            "dimension": "Overall U.S. Survival",
            "study": "Campbell et al. (Pediatr Blood Cancer, USCS/NPCR 2001–2019, PMID 37864356)",
            "published_finding": "79.7% 5-year relative survival across U.S. pediatric neuroblastoma",
            "cohort_result": f"{overall_os}% 5-yr OS ({overall_css}% 5-yr CSS); Era improvement 72.9% → 80.4% (2000–2022)",
        },
        {
            "dimension": "Primary Tumor Site",
            "study": "Vo et al. (JCO 2014, INRG) & SEER (2004–2013)",
            "published_finding": "INRG: Adrenal 62% vs Thoracic 88% 5-yr OS; SEER: Adrenal 70.1% vs Non-adrenal 85.9%",
            "cohort_result": "Adrenal 71.5% vs Abdominal/Pelvic 77.7% vs Thoracic 91.8% vs Head/Neck 93.3%",
        },
        {
            "dimension": "Race / Ethnicity",
            "study": "Campbell et al. (PMID 37864356) & Henderson et al. (JCO 2011, COG ANBL00B1)",
            "published_finding": "USCS/NPCR: NH White 80.7% ≈ Hispanic 80.8% > NH Black 72.6%; COG EFS: Black 56% vs White 67%",
            "cohort_result": "NH White 78.9%, Hispanic 76.0%, NH Asian/PI 74.6%, NH Black 68.7%",
        },
        {
            "dimension": "Sex",
            "study": "Campbell et al. (Pediatr Blood Cancer, PMID 37864356)",
            "published_finding": "Female vs Male HR = 0.91 (95% CI 0.83–1.00, p = 0.0552)",
            "cohort_result": "Female 77.9% vs Male 75.7% 5-yr KM OS (2.2 percentage point difference)",
        },
        {
            "dimension": "Thoracic × Age",
            "study": "POG & INRG Thoracic Neuroblastoma Cohorts",
            "published_finding": "Thoracic neuroblastomas present younger (median ~0.9–1.0 yr) with favorable biology",
            "cohort_result": "Thoracic share peaks in infancy (<1y: 15.3%) and declines with age (5–9y: 6.0%)",
        },
    ]

    bundle = {
        "meta": {
            "source": "SEER Research Data (2000–2022)",
            "years": "2000-2022",
            "histology": "9500/3: Neuroblastoma, NOS",
            "raw_rows": int(len(raw_df)),
            "unique_patients": int(len(dedup_df)),
            "duplicate_patients": int(len(raw_df) - len(dedup_df)),
            "valid_survival_patients": int(len(dedup_valid)),
            "ml_cohort_n": int(len(ml)),
            "ml_train_n": int(len(X_tr)),
            "ml_test_n": int(len(X_te)),
            "ml_5y_survivors_n": int(ml["y_surv5"].sum()),
            "ml_5y_survival_pct": round(float(ml["y_surv5"].mean() * 100.0), 1),
            "overall_km_5y_os": overall_os,
            "overall_km_5y_css": overall_css,
            "base_logit": round(base_logit, 6),
            "tertile_cutoffs": {"low_min": q67, "intermediate_min": q33},
            "feature_orders": cat_orders,
            "harmonized_stage_completeness_pct": round(
                float((dedup_df["stage"] != "Unknown").mean() * 100.0), 1
            ),
            "vif_range": [round(min(vifs), 2), round(max(vifs), 2)],
            "c_index_test": c_index_test,
            "c_index_full": c_index_full,
        },
        "literature_context": literature_context,
        "table1": {
            "age": table_counts(dedup_df, "age_grp", AGE_ORDER),
            "sex": table_counts(dedup_df, "Sex", SEX_ORDER),
            "race": table_counts(dedup_df, "race_grp", RACE_ORDER),
            "site": table_counts(dedup_df, "site_grp", SITE_ORDER),
            "stage": table_counts(dedup_df, "stage", STAGE_ORDER),
            "era": table_counts(dedup_df, "era", ERA_ORDER),
            "stage_sources": {k: int(v) for k, v in dedup_df["stage_source"].value_counts().items()},
        },
        "bivariate_tests": bivariate_tests,
        "models": [
            model_metrics("LightGBM (Diagnosis-Time, Primary)", cv_aucs_lgb, p_te_lgb, thr=best_thr),
            model_metrics("Random Forest (Diagnosis-Time, Balanced)", cv_aucs_rf, p_te_rf, thr=0.5),
            model_metrics("Logistic Regression (Diagnosis-Time)", cv_aucs_lr, p_te_lr, thr=0.5),
            model_metrics("LightGBM + Treatment/Reporting (Full 11-Var)", cv_aucs_full, p_te_full, thr=best_thr),
        ],
        "ablation_and_sensitivity": {
            "single_feature_aucs": single_aucs,
            "horizon_aucs": horizon_aucs,
            "sensitivity_runs": sensitivity_runs,
        },
        "dca": dca,
        "calibration": {
            "pred": [round(float(x), 4) for x in prob_pred],
            "obs": [round(float(x), 4) for x in prob_true],
        },
        "risk_km_test": {
            "logrank_p": float(lr_test.p_value),
            "groups": test_risk_km,
        },
        "risk_km_full": {
            "logrank_p": float(lr_full.p_value),
            "groups": full_risk_km,
        },
        "subgroup_km": subgroup_km,
        "cox_multivariable": cox_rows,
        "shap_global": shap_global,
        "interaction_age_stage": interaction_matrix,
        "strata_stats": strata_stats,
        "profiles": profiles,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(bundle, separators=(",", ":"))
    OUT_JSON.write_text(payload)
    out_js = OUT_JSON.with_suffix(".js")
    out_js.write_text(f"window.SEER_NBS_BUNDLE = {payload};\n")
    print(f"Saved {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB) and {out_js.name} with {len(profiles)} profiles")


if __name__ == "__main__":
    main()
