"""Phase 3 (Issue #11, Owner: Harold) — Peer Audit, Post-EO 39 Sensitivity, Residual Analysis & Pipeline Diagram.

Delivers all technical components of Issue #11:
1. Automated peer-audit of the Phase 2–3 modeling pipeline & notebooks (`03` and `04`) verifying
   strict zero-leakage, 4-week embargo compliance, equal 12-config budgets, and exact metric parity.
2. Post-EO 39 training sensitivity check comparing Full training (`origin >= 2023-09-18`) vs.
   Post-EO 39 training (`origin >= 2023-11-06`, excluding all origins whose lags or targets overlap
   the Sept 5 – Oct 4, 2023 EO No. 39 price ceiling window) across `Base` and `Base+AllShocks` for
   ARIMAX+Fourier, Random Forest, and Gradient Boosting, plus ARIMAX coefficient stability.
3. Out-of-sample error & residual diagnostics (bias, skewness, Ljung-Box, Shapiro-Wilk, worst-miss
   weeks) with multi-panel 300 DPI plots overlaid with typhoon windows and policy/market context.
4. Publication-ready 300 DPI CRISP-DM & Zero-Leakage Pipeline diagram for Section III of the paper.
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from datetime import date
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.models.ablation import (
    ABLATION_AUDIT_JSON_PATH,
    ABLATION_SUMMARY_PATH,
    FAMILY_LABELS,
    HYPERPARAM_TUNING_PATH,
    MASTER_CSV_PATH,
    MODEL_FAMILIES,
    TEST_PREDICTIONS_PATH,
    _fit_predict_arimax,
    _fit_predict_ml,
    _to_date,
)
from src.models.walk_forward import (
    ABLATION_VARIANTS,
    FORECAST_HORIZON_WEEKS,
    INNER_CV_SPLITS,
    INNER_CV_VAL_SIZE,
    RANDOM_SEEDS,
    compute_mase_denominator,
    evaluate_forecasts,
    hln_dm_test,
    iter_inner_expanding_cv,
    iter_walk_forward_origins,
)
from src.utils.leakage import is_training_origin_allowed, target_week_for_origin

REPO_ROOT = Path(__file__).resolve().parents[2]
TABLES_DIR = REPO_ROOT / "outputs" / "tables"
FIGURES_DIR = REPO_ROOT / "outputs" / "figures"
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"

# First Monday origin whose lag t-4 (2023-10-09) is strictly AFTER EO No. 39 lifted on 2023-10-04
POST_EO39_START_ORIGIN = date(2023, 11, 6)

EO39_SENS_CSV_PATH = TABLES_DIR / "phase3_post_eo39_sensitivity.csv"
EO39_COEF_CSV_PATH = TABLES_DIR / "phase3_post_eo39_coef_comparison.csv"
RESIDUAL_DIAG_CSV_PATH = TABLES_DIR / "phase3_residual_diagnostics.csv"
TOP_ERRORS_CSV_PATH = TABLES_DIR / "phase3_top_error_weeks.csv"
PEER_AUDIT_JSON_PATH = TABLES_DIR / "phase3_peer_audit_and_sensitivity.json"

FIG_EO39_PATH = FIGURES_DIR / "phase3_post_eo39_sensitivity.png"
FIG_RESIDUALS_PATH = FIGURES_DIR / "phase3_error_and_residual_analysis.png"
FIG_PIPELINE_PATH = FIGURES_DIR / "sec3_crispdm_pipeline.png"

ALL_18_FEATURES = list(ABLATION_VARIANTS["Base+AllShocks"])


def run_peer_audit() -> dict[str, Any]:
    """Independently peer-audit Phase 2–3 datasets, walk-forward embargoes, metrics, and notebooks."""
    master_df = pd.read_csv(MASTER_CSV_PATH)
    summary_df = pd.read_csv(ABLATION_SUMMARY_PATH)
    tuning_df = pd.read_csv(HYPERPARAM_TUNING_PATH)
    preds_df = pd.read_csv(TEST_PREDICTIONS_PATH)
    shap_df = pd.read_csv(TABLES_DIR / "so4_shap_feature_importance.csv")
    subgroup_df = pd.read_csv(TABLES_DIR / "so4_typhoon_subgroup_mae.csv")

    checks: dict[str, Any] = {}

    # 1. Master feature completeness & split counts
    n_nans = int(master_df[ALL_18_FEATURES].isna().sum().sum())
    checks["master_zero_nans_in_18_features"] = (n_nans == 0)
    checks["master_origin_counts"] = {
        "total": int(len(master_df)),
        "train_initial": int((master_df["split"] == "train_initial").sum()),
        "test_60": int((master_df["split"] == "test_60").sum()),
        "test_scored_non_imputed": int(((master_df["split"] == "test_60") & (master_df["is_target_imputed"] == 0)).sum()),
    }

    # 2. Inner CV & Outer Walk-Forward 4-week embargo checks
    train_non_imp = master_df.loc[(master_df["split"] == "train_initial") & (master_df["is_target_imputed"] == 0)].reset_index(drop=True)
    inner_embargo_ok = True
    for itr, ival in iter_inner_expanding_cv(train_non_imp, n_splits=INNER_CV_SPLITS, val_size=INNER_CV_VAL_SIZE):
        val_start = _to_date(ival["origin_date"].iloc[0])
        if not all(is_training_origin_allowed(_to_date(s), val_start) for s in itr["origin_date"]):
            inner_embargo_ok = False
    checks["inner_cv_embargo_passed"] = inner_embargo_ok

    outer_embargo_ok = True
    outer_imputed_leak = False
    for eval_dt, tr_df, _ in iter_walk_forward_origins(master_df, exclude_imputed_train_targets=True):
        if any(target_week_for_origin(_to_date(s)) >= eval_dt for s in tr_df["origin_date"]):
            outer_embargo_ok = False
        if int(tr_df["is_target_imputed"].sum()) > 0:
            outer_imputed_leak = True
    checks["outer_walk_forward_embargo_passed"] = outer_embargo_ok
    checks["outer_train_zero_imputed_targets"] = (not outer_imputed_leak)

    # 3. Equal tuning budget check
    budget_counts = tuning_df.groupby("model_family").size().to_dict()
    selected_counts = tuning_df.loc[tuning_df["is_selected"]].groupby("model_family").size().to_dict()
    checks["equal_tuning_budget_60_per_family"] = all(v == 60 for v in budget_counts.values())
    checks["selected_configs_5_per_family"] = all(v == 5 for v in selected_counts.values())

    # 4. Exact metric recomputation parity across all 17 models & subgroup weighted-MAE identity
    scored = preds_df.loc[preds_df["is_target_imputed"] == 0].reset_index(drop=True)
    y_true = scored["y_target"].astype(float).to_numpy()
    max_mae_diff = 0.0
    for _, r in summary_df.iterrows():
        fam, var = str(r["model_family"]), str(r["variant"])
        pcol = (
            "naive_persistence_pred_level"
            if fam == "naive_persistence"
            else ("seasonal_naive_52w_pred_level" if fam == "seasonal_naive_52w" else f"{fam}__{var.lower().replace('+', '_')}_pred_level")
        )
        recomp = float(np.mean(np.abs(y_true - scored[pcol].astype(float).to_numpy())))
        max_mae_diff = max(max_mae_diff, abs(float(r["mae"]) - recomp))
    checks["max_recomputed_mae_discrepancy"] = round(max_mae_diff, 8)
    checks["mae_parity_passed"] = (max_mae_diff < 1e-4)

    sub_ok = True
    for _, sr in subgroup_df.iterrows():
        key_row = summary_df.loc[(summary_df["model_family"] == sr["model_family"]) & (summary_df["variant"] == sr["variant"])].iloc[0]
        w_mae = (25 * float(sr["mae_typhoon"]) + 34 * float(sr["mae_non_typhoon"])) / 59.0
        if abs(w_mae - float(key_row["mae"])) >= 1e-4:
            sub_ok = False
    checks["subgroup_weighted_mae_identity_passed"] = sub_ok

    # 5. SHAP totals check
    shap_sums = shap_df.groupby("model_family")["pct_total_importance"].sum().to_dict()
    checks["shap_importance_sums_to_100pct"] = all(abs(v - 100.0) < 0.05 for v in shap_sums.values())

    # 6. Notebook execution audit (03 and 04 exist with executed code cells and 0 tracebacks)
    nb_audit = {}
    for nb_name in ("01_data_prep_and_audit.ipynb", "02_eda_so1.ipynb", "03_modeling_and_ablation.ipynb", "04_shap_error_and_sensitivity.ipynb"):
        p = NOTEBOOKS_DIR / nb_name
        if p.exists():
            nb = json.loads(p.read_text(encoding="utf-8"))
            code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
            n_errors = sum(
                1 for c in code_cells for out in c.get("outputs", []) if out.get("output_type") == "error"
            )
            nb_audit[nb_name] = {"exists": True, "code_cells": len(code_cells), "error_outputs": n_errors}
        else:
            nb_audit[nb_name] = {"exists": False, "code_cells": 0, "error_outputs": -1}
    checks["notebook_audit"] = nb_audit
    checks["all_peer_audit_checks_passed"] = bool(
        checks["master_zero_nans_in_18_features"]
        and checks["inner_cv_embargo_passed"]
        and checks["outer_walk_forward_embargo_passed"]
        and checks["outer_train_zero_imputed_targets"]
        and checks["equal_tuning_budget_60_per_family"]
        and checks["selected_configs_5_per_family"]
        and checks["mae_parity_passed"]
        and checks["subgroup_weighted_mae_identity_passed"]
        and checks["shap_importance_sums_to_100pct"]
        and all(v["exists"] and v["error_outputs"] == 0 for v in nb_audit.values())
    )
    return checks


def run_post_eo39_sensitivity() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compare Full training (`>= 2023-09-18`) vs. Post-EO 39 training (`>= 2023-11-06`) on the exact 59 scored test origins."""
    master_df = pd.read_csv(MASTER_CSV_PATH)
    summary_df = pd.read_csv(ABLATION_SUMMARY_PATH)
    ablation_audit = json.loads(ABLATION_AUDIT_JSON_PATH.read_text(encoding="utf-8"))
    selected_params = ablation_audit["selected_hyperparams_per_model"]

    mase_denom = compute_mase_denominator(master_df)
    naive_mae = float(summary_df.loc[summary_df["model_family"] == "naive_persistence", "mae"].iloc[0])

    # Slice master_df to Post-EO 39 origins (>= 2023-11-06, drops first 7 origins whose lags/targets touch Sept 5 - Oct 4, 2023)
    master_df["_dt"] = master_df["origin_date"].map(_to_date)
    post_eo39_df = master_df.loc[master_df["_dt"] >= POST_EO39_START_ORIGIN].drop(columns=["_dt"]).reset_index(drop=True)
    n_dropped = int(len(master_df) - len(post_eo39_df))

    test_meta = post_eo39_df.loc[post_eo39_df["split"] == "test_60"].reset_index(drop=True)
    scored_mask = test_meta["is_target_imputed"].astype(int).to_numpy() == 0
    y_true_scored = test_meta.loc[scored_mask, "y_target"].astype(float).to_numpy()
    y_naive_scored = test_meta.loc[scored_mask, "y_t_minus_1"].astype(float).to_numpy()
    y_base_all = test_meta["y_t_minus_1"].astype(float).to_numpy()

    wf_post = list(iter_walk_forward_origins(post_eo39_df, exclude_imputed_train_targets=True))
    if len(wf_post) != 60:
        raise AssertionError(f"Expected 60 walk-forward test origins under post-EO39, got {len(wf_post)}")

    rows: list[dict[str, Any]] = []
    for family in MODEL_FAMILIES:
        for variant in ("Base", "Base+AllShocks"):
            feature_cols = list(ABLATION_VARIANTS[variant])
            params = selected_params[f"{family}__{variant}"]
            full_row = summary_df.loc[(summary_df["model_family"] == family) & (summary_df["variant"] == variant)].iloc[0]

            if family == "arimax_fourier":
                order = tuple(int(x) for x in params["order"])
                pred_deltas = []
                for eval_dt, tr_df, _ in wf_post:
                    train_end_dt = _to_date(tr_df["origin_date"].iloc[-1])
                    fc = _fit_predict_arimax(
                        full_df=post_eo39_df,
                        train_end_dt=train_end_dt,
                        eval_dts=[eval_dt],
                        feature_cols=feature_cols,
                        order=order,
                    )
                    pred_deltas.append(float(fc[0]))
                pred_level = y_base_all + np.asarray(pred_deltas, dtype=float)
            else:
                seed_trajs = []
                for seed in RANDOM_SEEDS:
                    s_deltas = []
                    for _, tr_df, ev_row in wf_post:
                        fc = _fit_predict_ml(family, tr_df, pd.DataFrame([ev_row]), feature_cols, params, seed)
                        s_deltas.append(float(fc[0]))
                    seed_trajs.append(y_base_all + np.asarray(s_deltas, dtype=float))
                pred_level = np.mean(np.vstack(seed_trajs), axis=0)

            y_post_scored = pred_level[scored_mask]
            m_post = evaluate_forecasts(y_true_scored, y_post_scored, mase_denom=mase_denom, naive_mae=naive_mae)
            dm_post = hln_dm_test(y_true_scored, y_naive_scored, y_post_scored, h=FORECAST_HORIZON_WEEKS, loss="mae")

            mae_full = float(full_row["mae"])
            rmse_full = float(full_row["rmse"])
            mae_post = float(m_post["mae"])
            rmse_post = float(m_post["rmse"])

            rows.append({
                "model_family": family,
                "variant": variant,
                "n_dropped_eo39_origins": n_dropped,
                "n_scored": int(m_post["n_scored"]),
                "mae_full": round(mae_full, 6),
                "mae_post_eo39": round(mae_post, 6),
                "delta_mae_post_minus_full": round(mae_post - mae_full, 6),
                "pct_mae_shift": round(((mae_post - mae_full) / mae_full) * 100.0, 4),
                "rmse_full": round(rmse_full, 6),
                "rmse_post_eo39": round(rmse_post, 6),
                "pct_red_vs_naive_full": round(float(full_row["pct_mae_reduction_vs_naive"]), 4),
                "pct_red_vs_naive_post_eo39": round(float(m_post["pct_mae_reduction_vs_naive"]), 4),
                "hln_dm_p_vs_naive_full": round(float(full_row["hln_dm_p_value_vs_naive"]), 6),
                "hln_dm_p_vs_naive_post_eo39": round(float(dm_post["p_value"]), 6),
                "sig_vs_naive_post_eo39": bool(dm_post["significant_alpha_05"]),
            })

    sens_df = pd.DataFrame(rows)

    # Compare standardized ARIMAX+Fourier (Base+AllShocks) coefficients: Full (n=158) vs Post-EO 39 (n=151)
    arimax_order = tuple(int(x) for x in selected_params["arimax_fourier__Base+AllShocks"]["order"])
    p, d, q = arimax_order
    trend = "c" if d == 0 else "n"

    def _fit_std_coefs(df_in: pd.DataFrame) -> dict[str, tuple[float, float]]:
        w = df_in.copy()
        w["_dt"] = w["origin_date"].map(_to_date)
        sub = w.loc[w["_dt"] <= date(2026, 10, 5)].sort_values("_dt").reset_index(drop=True)
        endog = sub["delta_y_target"].astype(float).to_numpy(copy=True)
        imp = sub["is_target_imputed"].astype(int).to_numpy() == 1
        endog[imp] = np.nan
        sc = StandardScaler()
        sc.fit(sub.loc[~imp, ALL_18_FEATURES].astype(float).to_numpy())
        exog_df = pd.DataFrame(sc.transform(sub[ALL_18_FEATURES].astype(float).to_numpy()), columns=ALL_18_FEATURES)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", UserWarning)
            warnings.simplefilter("ignore", RuntimeWarning)
            res = SARIMAX(endog=endog, exog=exog_df, order=(p, d, q), trend=trend, enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=300)
        return {col: (float(res.params[col]), float(res.pvalues[col])) for col in ALL_18_FEATURES}

    full_coefs = _fit_std_coefs(master_df.drop(columns=["_dt"]))
    post_coefs = _fit_std_coefs(post_eo39_df)
    coef_rows = []
    for col in ALL_18_FEATURES:
        cf, pf = full_coefs[col]
        cp, pp = post_coefs[col]
        coef_rows.append({
            "feature": col,
            "coef_full_158": round(cf, 6),
            "p_full_158": round(pf, 6),
            "coef_post_eo39_151": round(cp, 6),
            "p_post_eo39_151": round(pp, 6),
            "abs_shift": round(abs(cp - cf), 6),
            "same_sign": bool((cf >= 0 and cp >= 0) or (cf < 0 and cp < 0)),
        })
    coef_df = pd.DataFrame(coef_rows)
    coef_r, _ = stats.pearsonr(coef_df["coef_full_158"], coef_df["coef_post_eo39_151"])

    eo39_summary = {
        "post_eo39_start_origin": POST_EO39_START_ORIGIN.isoformat(),
        "n_dropped_eo39_origins": n_dropped,
        "dropped_origins": master_df.loc[master_df["_dt"] < POST_EO39_START_ORIGIN, "origin_date"].tolist(),
        "best_model_under_full": {
            "model_family": str(sens_df.sort_values("mae_full").iloc[0]["model_family"]),
            "variant": str(sens_df.sort_values("mae_full").iloc[0]["variant"]),
            "mae_full": float(sens_df.sort_values("mae_full").iloc[0]["mae_full"]),
        },
        "best_model_under_post_eo39": {
            "model_family": str(sens_df.sort_values("mae_post_eo39").iloc[0]["model_family"]),
            "variant": str(sens_df.sort_values("mae_post_eo39").iloc[0]["variant"]),
            "mae_post_eo39": float(sens_df.sort_values("mae_post_eo39").iloc[0]["mae_post_eo39"]),
        },
        "max_abs_mae_shift_php_kg": round(float(sens_df["delta_mae_post_minus_full"].abs().max()), 6),
        "arimax_coef_pearson_r_full_vs_post_eo39": round(float(coef_r), 4),
        "arimax_coef_mean_abs_shift": round(float(coef_df["abs_shift"].mean()), 4),
        "arimax_coef_same_sign_count": int(coef_df["same_sign"].sum()),
    }
    return sens_df, coef_df, eo39_summary


def run_residual_diagnostics() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute signed residual diagnostics (bias, skewness, Ljung-Box, Shapiro-Wilk, worst error weeks)."""
    preds_df = pd.read_csv(TEST_PREDICTIONS_PATH)
    scored = preds_df.loc[preds_df["is_target_imputed"] == 0].copy().reset_index(drop=True)
    y_true = scored["y_target"].astype(float).to_numpy()

    models = [
        ("naive_persistence", "Baseline", "naive_persistence_pred_level"),
        ("arimax_fourier", "Base", "arimax_fourier__base_pred_level"),
        ("arimax_fourier", "Base+AllShocks", "arimax_fourier__base_allshocks_pred_level"),
        ("random_forest", "Base", "random_forest__base_pred_level"),
        ("gradient_boosting", "Base+AllShocks", "gradient_boosting__base_allshocks_pred_level"),
    ]

    diag_rows = []
    for fam, var, col in models:
        yp = scored[col].astype(float).to_numpy()
        resid = y_true - yp  # Positive = actual exceeded forecast (under-prediction)
        abs_err = np.abs(resid)
        lb = acorr_ljungbox(resid, lags=[4, 8], return_df=True)
        shapiro_stat, shapiro_p = stats.shapiro(resid)

        max_pos_idx = int(np.argmax(resid))
        max_neg_idx = int(np.argmin(resid))

        diag_rows.append({
            "model_family": fam,
            "variant": var,
            "n_scored": len(resid),
            "mae": round(float(np.mean(abs_err)), 6),
            "rmse": round(float(np.sqrt(np.mean(resid ** 2))), 6),
            "mean_bias_actual_minus_pred": round(float(np.mean(resid)), 6),
            "std_residual": round(float(np.std(resid, ddof=1)), 6),
            "median_residual": round(float(np.median(resid)), 6),
            "skewness": round(float(stats.skew(resid)), 4),
            "pct_underpredictions": round(float(np.mean(resid > 0) * 100.0), 2),
            "max_underpred_php_kg": round(float(resid[max_pos_idx]), 4),
            "max_underpred_target_date": str(scored.loc[max_pos_idx, "target_week_date"]),
            "max_overpred_php_kg": round(float(resid[max_neg_idx]), 4),
            "max_overpred_target_date": str(scored.loc[max_neg_idx, "target_week_date"]),
            "ljung_box_lag4_p": round(float(lb.loc[4, "lb_pvalue"]), 6),
            "ljung_box_lag8_p": round(float(lb.loc[8, "lb_pvalue"]), 6),
            "shapiro_wilk_p": round(float(shapiro_p), 6),
        })

    # Top-10 largest absolute error weeks for best overall model (ARIMAX + Fourier Base)
    scored["arimax_base_error"] = y_true - scored["arimax_fourier__base_pred_level"].astype(float).to_numpy()
    scored["arimax_base_abs_error"] = np.abs(scored["arimax_base_error"])
    scored["naive_abs_error"] = np.abs(y_true - scored["naive_persistence_pred_level"].astype(float).to_numpy())
    top10 = scored.sort_values("arimax_base_abs_error", ascending=False).head(10)[[
        "origin_date",
        "target_week_date",
        "y_t_minus_1",
        "y_target",
        "arimax_fourier__base_pred_level",
        "arimax_base_error",
        "arimax_base_abs_error",
        "naive_abs_error",
        "typhoon_affected_lag1_4",
    ]].reset_index(drop=True)

    return pd.DataFrame(diag_rows), top10


def _plot_post_eo39_sensitivity(sens_df: pd.DataFrame, coef_df: pd.DataFrame, out_path: Path) -> None:
    """2-panel 300 DPI figure: (A) Full vs Post-EO 39 MAE; (B) ARIMAX Standardized Coefficient Stability."""
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=300)

    # Panel A: Full vs Post-EO 39 MAE
    ax = axes[0]
    labels = [
        f"{FAMILY_LABELS[r['model_family']].replace(' + Fourier', '').replace('Gradient Boosting', 'Grad. Boost')}\n({r['variant']})"
        for _, r in sens_df.iterrows()
    ]
    x = np.arange(len(sens_df))
    w = 0.36
    b1 = ax.bar(x - w / 2, sens_df["mae_full"], width=w, color="#1f4e79", alpha=0.92, label="Full Train (>= 2023-09-18)")
    b2 = ax.bar(x + w / 2, sens_df["mae_post_eo39"], width=w, color="#d95f02", alpha=0.92, label="Post-EO 39 Train (>= 2023-11-06)")

    for bar, val in zip(b1, sens_df["mae_full"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val - 0.04, f"{val:.3f}", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#ffffff")
    for bar, val in zip(b2, sens_df["mae_post_eo39"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val - 0.04, f"{val:.3f}", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#ffffff")

    ax.axhline(0.808136, color="#b22222", linestyle="--", linewidth=1.3, label="Naive Persistence (0.808)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Out-of-Sample MAE (PHP/kg, n = 59 scored)")
    ax.set_ylim(0, 0.98)
    ax.set_title("(A) Out-of-Sample MAE: Full vs. Post-EO 39 Training", fontsize=10.8, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel B: ARIMAX Base+AllShocks Standardized Coefficient Stability
    ax2 = axes[1]
    r_val, _ = stats.pearsonr(coef_df["coef_full_158"], coef_df["coef_post_eo39_151"])
    lim = max(coef_df["coef_full_158"].abs().max(), coef_df["coef_post_eo39_151"].abs().max()) * 1.18
    ax2.plot([-lim, lim], [-lim, lim], linestyle="--", color="#888888", linewidth=1.1, label="Identity Line (y = x)")
    ax2.axhline(0, color="#cccccc", linewidth=0.8)
    ax2.axvline(0, color="#cccccc", linewidth=0.8)

    is_base = coef_df["feature"].str.startswith(("delta_y_", "fourier_"))
    ax2.scatter(coef_df.loc[is_base, "coef_full_158"], coef_df.loc[is_base, "coef_post_eo39_151"], color="#1f4e79", s=55, label="Base Features (6)", zorder=4)
    ax2.scatter(coef_df.loc[~is_base, "coef_full_158"], coef_df.loc[~is_base, "coef_post_eo39_151"], color="#2e8b57", marker="s", s=50, label="Exogenous Shocks (12)", zorder=4)

    # Annotate top-magnitude features cleanly with non-overlapping offsets
    offsets = {
        "delta_y_lag1": (7, -4),
        "delta_y_lag2": (7, -4),
        "delta_y_lag3": (-66, -10),
        "delta_y_lag4": (8, -2),
        "fourier_cos_1": (7, -4),
        "fourier_sin_1": (7, -4),
    }
    for _, cr in coef_df.loc[coef_df["coef_full_158"].abs() > 0.10].iterrows():
        feat = str(cr["feature"])
        ax2.annotate(
            feat,
            (cr["coef_full_158"], cr["coef_post_eo39_151"]),
            xytext=offsets.get(feat, (6, -4)),
            textcoords="offset points",
            fontsize=7.8,
            color="#222222",
        )

    ax2.set_xlim(-lim, lim)
    ax2.set_ylim(-lim, lim)
    ax2.set_xlabel("Standardized ARIMAX Coefficient — Full Window (n = 158)")
    ax2.set_ylabel("Standardized ARIMAX Coefficient — Post-EO 39 (n = 151)")
    ax2.set_title(f"(B) ARIMAX Coefficient Stability (Pearson r = {r_val:.3f})", fontsize=10.8, fontweight="bold")
    ax2.grid(linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_error_and_residuals(out_path: Path) -> None:
    """3-panel 300 DPI error & residual analysis plot overlaid with typhoon windows & policy context."""
    preds_df = pd.read_csv(TEST_PREDICTIONS_PATH)
    preds_df["target_dt"] = pd.to_datetime(preds_df["target_week_date"])
    scored = preds_df.loc[preds_df["is_target_imputed"] == 0].copy().reset_index(drop=True)

    e_arimax = preds_df["y_target"] - preds_df["arimax_fourier__base_pred_level"]
    e_naive = preds_df["y_target"] - preds_df["naive_persistence_pred_level"]
    e_rf = preds_df["y_target"] - preds_df["random_forest__base_pred_level"]
    e_gb = preds_df["y_target"] - preds_df["gradient_boosting__base_allshocks_pred_level"]

    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(13.2, 8.6), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.34, wspace=0.24)

    # Panel A (top full width): Signed forecast residuals over time with typhoon & regime annotations
    ax1 = fig.add_subplot(gs[0, :])
    dates = preds_df["target_dt"]
    ax1.axhline(0.0, color="#222222", linewidth=1.0)
    ax1.plot(dates, e_naive, color="#b22222", linestyle="--", linewidth=1.2, alpha=0.8, label="Naive Persistence Error")
    ax1.plot(dates, e_arimax, color="#1f4e79", linewidth=2.0, label="Best ARIMAX+Fourier (Base) Error")
    ax1.plot(dates, e_rf, color="#2e8b57", linewidth=1.2, alpha=0.75, label="Best RF (Base) Error")
    ax1.plot(dates, e_gb, color="#d95f02", linewidth=1.2, alpha=0.75, label="Best GB (Base+AllShocks) Error")

    # Shade typhoon-affected origins
    for dt in dates[preds_df["typhoon_affected_lag1_4"].astype(int) == 1]:
        ax1.axvspan(dt - pd.Timedelta(days=3), dt + pd.Timedelta(days=3), color="#5b9bd5", alpha=0.11, zorder=0)
    ax1.fill_between([], [], [], color="#5b9bd5", alpha=0.24, label="Typhoon-Affected Origin (Lag 1–4, n=25)")

    # Highlight Jan-May 2026 non-typhoon surge miss window & excluded Nov 2, 2026 imputed week
    ax1.axvspan(pd.Timestamp("2026-02-15"), pd.Timestamp("2026-04-20"), color="#f4a582", alpha=0.15, zorder=0)
    ax1.annotate(
        "Dry-season supply rally\n(ARIMAX Base peak miss: +3.38 PHP/kg, 2026-04-06)",
        xy=(pd.Timestamp("2026-04-06"), 3.38),
        xytext=(pd.Timestamp("2026-05-06"), 2.75),
        arrowprops={"arrowstyle": "->", "color": "#8c2d04", "lw": 1.1},
        fontsize=8.2,
        color="#8c2d04",
        fontweight="bold",
    )
    ax1.axvline(pd.Timestamp("2026-11-02"), color="#666666", linestyle=":", linewidth=1.2)
    ax1.text(pd.Timestamp("2026-11-04"), -1.95, "Excluded\nDaily-Imputed\n(2026-11-02)", fontsize=7.5, color="#555555")
    ax1.text(
        pd.Timestamp("2025-10-08"),
        3.75,
        "EO 62 (15% tariff) & 2025–2026 DA price-stabilization regime active throughout test window",
        fontsize=8.0,
        color="#444444",
        style="italic",
    )

    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax1.set_ylim(-2.35, 4.15)
    ax1.set_ylabel("Signed Error: Actual − Forecast (PHP/kg)")
    ax1.set_title("(A) Out-of-Sample 4-Week Forecast Residuals Overlaid with Typhoon Windows & Market Context", fontsize=11.0, fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="lower left", ncol=3, fontsize=8.0, frameon=True)

    # Panel B (bottom left): Rolling 8-week MAE comparison
    ax2 = fig.add_subplot(gs[1, 0])
    s_dates = pd.to_datetime(scored["target_week_date"])
    for lbl, col, color, ls in (
        ("Naive Persistence", "naive_persistence_pred_level", "#b22222", "--"),
        ("ARIMAX+Fourier (Base)", "arimax_fourier__base_pred_level", "#1f4e79", "-"),
        ("Random Forest (Base)", "random_forest__base_pred_level", "#2e8b57", "-"),
        ("GB (Base+AllShocks)", "gradient_boosting__base_allshocks_pred_level", "#d95f02", "-"),
    ):
        ae = (scored["y_target"] - scored[col]).abs().rolling(8, min_periods=4).mean()
        ax2.plot(s_dates, ae, color=color, linestyle=ls, linewidth=1.6, label=lbl)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.set_ylabel("Rolling 8-Week MAE (PHP/kg)")
    ax2.set_xlabel("Target Week Date")
    ax2.set_title("(B) Rolling 8-Week Out-of-Sample MAE Trajectory", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=7.9, frameon=True)

    # Panel C (bottom right): Residual distribution for best model (ARIMAX+Fourier Base)
    ax3 = fig.add_subplot(gs[1, 1])
    res_best = (scored["y_target"] - scored["arimax_fourier__base_pred_level"]).to_numpy()
    bias = float(np.mean(res_best))
    ax3.hist(res_best, bins=14, color="#1f4e79", alpha=0.82, edgecolor="#ffffff", linewidth=0.7)
    ax3.axvline(0.0, color="#222222", linestyle="-", linewidth=1.1, label="Zero Error")
    ax3.axvline(bias, color="#d95f02", linestyle="--", linewidth=1.6, label=f"Mean Bias = {bias:+.3f} PHP/kg")
    ax3.set_xlabel("Forecast Residual: Actual − Predicted (PHP/kg)")
    ax3.set_ylabel("Scored Test Weeks (n = 59)")
    ax3.set_title("(C) Residual Distribution — Best Model (ARIMAX+Fourier Base)", fontsize=10.5, fontweight="bold")
    ax3.grid(axis="y", linestyle=":", alpha=0.45)
    ax3.legend(loc="upper right", fontsize=8.2, frameon=True)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_crispdm_pipeline(out_path: Path) -> None:
    """Render clean 300 DPI CRISP-DM & Zero-Leakage Data/Modeling Pipeline diagram for Section III."""
    fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def draw_box(x: float, y: float, w: float, h: float, title: str, lines: list[str], fc: str, ec: str, title_color: str = "#ffffff") -> None:
        # Outer card
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", facecolor=fc, edgecolor=ec, linewidth=1.5)
        ax.add_patch(box)
        # Header band
        hh = 4.2
        hdr = FancyBboxPatch((x, y + h - hh), w, hh, boxstyle="round,pad=0.4,rounding_size=1.0", facecolor=ec, edgecolor=ec, linewidth=1.0)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color=title_color)
        # Body lines
        start_y = y + h - hh - 2.1
        step = (h - hh - 2.4) / max(len(lines), 1)
        for idx, line in enumerate(lines):
            ax.text(x + 1.0, start_y - idx * step, line, ha="left", va="top", fontsize=7.6, color="#1a1a1a")

    def draw_arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, linewidth=1.6, color="#3b4c5e")
        ax.add_patch(arr)

    # Title
    ax.text(
        50,
        50.2,
        "CRISP-DM End-to-End Zero-Leakage Data Engineering, Walk-Forward Modeling & Evaluation Pipeline",
        ha="center",
        va="center",
        fontsize=12.0,
        fontweight="bold",
        color="#102a43",
    )

    # Top row (Stages 1 -> 2 -> 3)
    draw_box(
        1.5, 27.5, 29.5, 19.5,
        "1. Business & Data Understanding",
        [
            "• Target: DA Bantay Presyo NCR Local Well-Milled Rice",
            "  171 Mondays (2023-08-21 to 2026-11-23; 168 PDFs + 3 imp.)",
            "• Exogenous Buffer (175 Mondays from 2023-07-24):",
            "  – DOE NCR Regular Diesel (173 PDFs, 5 city-median, 2 ffill)",
            "  – PAGASA PAR Cyclones (67 audited; 33 Luzon/NCR relevant)",
            "  – World Bank Vietnam 5% + BIS FX (strict M-2/M-1 lag)",
            "• SO1 EDA: STL (FT=0.95, FS=0.78), ADF/KPSS, ACF/PACF",
        ],
        fc="#eef4fa", ec="#1f4e79",
    )
    draw_box(
        35.2, 27.5, 29.5, 19.5,
        "2. Data Preparation & Feature Store",
        [
            "• Canonical W-MON Grid & Monday 08:00 PHT As-Of Cutoff",
            "• Direct 4-Week Target: Δy(t) = y(t+3) − y(t−1)",
            "• Master Dataset: 164 Candidate Forecast Origins",
            "  – Initial Train: 104 origins (2023-09-18..2025-09-08)",
            "  – Common Test: 60 origins (2025-09-15..2026-11-02; n=59)",
            "• 18 Zero-Leakage Predictors (Strictly Weeks t−1..t−4):",
            "  Base (6) | Typhoon (4) | Diesel (4) | ImportCost (4)",
        ],
        fc="#edf7f1", ec="#2e8b57",
    )
    draw_box(
        69.0, 27.5, 29.5, 19.5,
        "3. Modeling & 5-Variant Ablation",
        [
            "• Overlapping-Target Embargo: Train only s <= t − 4w",
            "• Imputed Targets Excluded from Training & Scoring",
            "• Equal 12-Config Tuning Budget per Family (3-Fold CV)",
            "• 3 Model Families x 5 Ablation Variants (15 Models):",
            "  – ARIMAX + Fourier | Random Forest | Gradient Boosting",
            "  – Base, +Typhoon, +Diesel, +ImportCost, +AllShocks",
            "• Reproducibility: 5 Fixed Seeds (42, 102, 202, 302, 402)",
        ],
        fc="#fff4eb", ec="#d95f02",
    )

    draw_arrow(31.4, 37.2, 34.8, 37.2)
    draw_arrow(65.1, 37.2, 68.6, 37.2)

    # Connector down from Stage 3 to Stage 4 (right-to-left or left-to-right bottom row)
    # Clean S-bend arrow from Stage 3 bottom to Stage 4 top (bottom-right -> bottom-left or clean left-to-right bottom row!)
    # Let's do a clean left-to-right bottom row connected by a neat elbow line from Stage 3 bottom to Stage 4 top!
    ax.plot([83.7, 83.7, 16.2, 16.2], [27.1, 24.4, 24.4, 22.8], color="#3b4c5e", linewidth=1.5)
    draw_arrow(16.2, 23.4, 16.2, 21.8)

    # Bottom row (Stages 4 -> 5 -> 6)
    draw_box(
        1.5, 2.5, 29.5, 19.0,
        "4. Evaluation & Statistical Testing",
        [
            "• Baselines: 4-Week Naive Persistence (MAE = 0.808)",
            "  & 52-Week Seasonal Naive (MAE = 4.454)",
            "• Metrics: MAE, RMSE, MAPE, MASE, % MAE Reduction",
            "• Statistical Gate: One-Sided HLN-DM Test (alpha = 0.05)",
            "  & >= 5.0% MAE Reduction vs. Same-Family Base (SO3)",
            "• Winner: ARIMAX+Fourier Base (MAE = 0.688, +14.8%, p=0.047)",
        ],
        fc="#f5effa", ec="#6a3d9a",
    )
    draw_box(
        35.2, 2.5, 29.5, 19.0,
        "5. Attribution, Audit & Sensitivity",
        [
            "• SO4 Descriptive Diagnostics (Zero Causal Overclaiming):",
            "  – Lagged Shock CCF (Lags 1–8) & Standardized ARIMAX Coefs",
            "  – Out-of-Sample TreeSHAP (59 Scored Origins x 5 Seeds)",
            "  – Typhoon (n=25) vs. Non-Typhoon (n=34) Subgroup MAE",
            "• Sensitivity & Peer Audit:",
            "  – Hyperparameter Sensitivity & Post-EO 39 Window Check",
            "  – Policy-Overlaid Residual Plots & Automated CI Tests",
        ],
        fc="#fef0f0", ec="#b22222",
    )
    draw_box(
        69.0, 2.5, 29.5, 19.0,
        "6. Deployment & Weekly Monitoring",
        [
            "• Monday 08:00 PHT Automated Ingestion & Schema Checks",
            "• Production Model: Parsimonious ARIMAX+Fourier (Base)",
            "  with Shadow Tracking of Shock-Augmented Ensembles",
            "• Rolling 8-Week MAE Drift Triggers & Quarterly Retraining",
            "• Policy Override Flagging (Tariffs, Ceilings, Subsidies)",
            "• Decision Support for DA / NFA Buffer-Stock Planning",
        ],
        fc="#eef6f6", ec="#1b6b6b",
    )

    draw_arrow(31.4, 12.0, 34.8, 12.0)
    draw_arrow(65.1, 12.0, 68.6, 12.0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_all() -> dict[str, Any]:
    """Execute full Issue #11 peer audit, post-EO 39 sensitivity, residual analysis, and pipeline diagram."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Step 1/4: Running automated Phase 2–3 peer audit...")
    peer_checks = run_peer_audit()

    print("Step 2/4: Running post-EO 39 training sensitivity check (6 models x 5 seeds + ARIMAX coef stability)...")
    sens_df, coef_df, eo39_summary = run_post_eo39_sensitivity()
    sens_df.to_csv(EO39_SENS_CSV_PATH, index=False)
    coef_df.to_csv(EO39_COEF_CSV_PATH, index=False)

    print("Step 3/4: Running out-of-sample error & residual diagnostics...")
    resid_df, top10_df = run_residual_diagnostics()
    resid_df.to_csv(RESIDUAL_DIAG_CSV_PATH, index=False)
    top10_df.to_csv(TOP_ERRORS_CSV_PATH, index=False)

    print("Step 4/4: Rendering 300 DPI Post-EO 39, Residual Analysis, and CRISP-DM Pipeline figures...")
    _plot_post_eo39_sensitivity(sens_df, coef_df, FIG_EO39_PATH)
    _plot_error_and_residuals(FIG_RESIDUALS_PATH)
    plot_crispdm_pipeline(FIG_PIPELINE_PATH)

    payload = {
        "peer_audit": peer_checks,
        "post_eo39_sensitivity_summary": eo39_summary,
        "residual_diagnostics_summary": resid_df.to_dict(orient="records"),
    }
    PEER_AUDIT_JSON_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("\n--- Post-EO 39 Sensitivity Results ---")
    print(sens_df[["model_family", "variant", "mae_full", "mae_post_eo39", "delta_mae_post_minus_full", "pct_mae_shift", "hln_dm_p_vs_naive_post_eo39"]].to_string(index=False))
    print(f"ARIMAX standardized coef stability (Full vs Post-EO 39): r = {eo39_summary['arimax_coef_pearson_r_full_vs_post_eo39']}, same_sign = {eo39_summary['arimax_coef_same_sign_count']}/18")
    print("\n--- Residual Diagnostics (n = 59 scored) ---")
    print(resid_df[["model_family", "variant", "mae", "mean_bias_actual_minus_pred", "skewness", "max_underpred_php_kg", "max_underpred_target_date", "ljung_box_lag4_p"]].to_string(index=False))
    print(f"\nAll peer-audit checks passed: {peer_checks['all_peer_audit_checks_passed']}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Issue #11 peer audit, post-EO 39 sensitivity, residual & pipeline plots")
    parser.add_argument("--run", action="store_true", help="Run full Issue #11 analytical pipeline")
    parser.add_argument("--replot-only", action="store_true", help="Re-render the 3 figures from saved CSVs")
    args = parser.parse_args()
    if args.replot_only:
        sens_df = pd.read_csv(EO39_SENS_CSV_PATH)
        coef_df = pd.read_csv(EO39_COEF_CSV_PATH)
        _plot_post_eo39_sensitivity(sens_df, coef_df, FIG_EO39_PATH)
        _plot_error_and_residuals(FIG_RESIDUALS_PATH)
        plot_crispdm_pipeline(FIG_PIPELINE_PATH)
        print("Re-rendered Issue #11 figures cleanly.")
    elif args.run or True:
        run_all()


if __name__ == "__main__":
    main()
