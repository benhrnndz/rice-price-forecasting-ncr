"""Phase 3 (Issue #9) — SO4 Shock Attribution, Typhoon Subgroup MAE & Hyperparameter Sensitivity.

Produces all SO4 / RQ4 descriptive attribution outputs and rubric-required hyperparameter sensitivity
analysis strictly from zero-leakage expanding walk-forward models:
1. Cross-Correlation Function (CCF) between weekly rice price changes / 4-week target changes and
   lagged typhoon, diesel, and import-cost shocks (`outputs/tables/so4_ccf_analysis.csv`).
2. Standardized ARIMAX + Fourier exogenous coefficients with 95% CIs on `Base+AllShocks`
   (`outputs/tables/so4_arimax_coefficients.csv`).
3. Strictly out-of-sample TreeSHAP feature importance across all 59 scored test origins and 5 fixed
   seeds for `Random Forest` and `Gradient Boosting` `Base+AllShocks`
   (`outputs/tables/so4_shap_feature_importance.csv`).
4. Typhoon-affected (`n=25`) vs. Non-typhoon (`n=34`) scored test subgroup MAE across all 17 models
   (`outputs/tables/so4_typhoon_subgroup_mae.csv`).
5. Hyperparameter sensitivity table & 3-panel 300 DPI plot across all 3 model families
   (`outputs/tables/so4_hyperparam_sensitivity.csv`, `outputs/figures/so4_hyperparam_sensitivity.png`).
6. Publication figures: `outputs/figures/so4_shap_and_ccf.png` & `outputs/figures/so4_typhoon_subgroup_and_arimax.png`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import warnings
from datetime import date
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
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
    VARIANT_ORDER,
    _to_date,
)
from src.models.walk_forward import (
    ABLATION_VARIANTS,
    RANDOM_SEEDS,
    iter_walk_forward_origins,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
TABLES_DIR = REPO_ROOT / "outputs" / "tables"
FIGURES_DIR = REPO_ROOT / "outputs" / "figures"

CCF_CSV_PATH = TABLES_DIR / "so4_ccf_analysis.csv"
ARIMAX_COEF_CSV_PATH = TABLES_DIR / "so4_arimax_coefficients.csv"
SHAP_CSV_PATH = TABLES_DIR / "so4_shap_feature_importance.csv"
TYPHOON_SUBGROUP_CSV_PATH = TABLES_DIR / "so4_typhoon_subgroup_mae.csv"
HP_SENS_CSV_PATH = TABLES_DIR / "so4_hyperparam_sensitivity.csv"
SO4_AUDIT_JSON_PATH = TABLES_DIR / "so4_attribution_audit_summary.json"

FIG_SHAP_CCF_PATH = FIGURES_DIR / "so4_shap_and_ccf.png"
FIG_TYPHOON_ARIMAX_PATH = FIGURES_DIR / "so4_typhoon_subgroup_and_arimax.png"
FIG_HP_SENS_PATH = FIGURES_DIR / "so4_hyperparam_sensitivity.png"

ALL_18_FEATURES = list(ABLATION_VARIANTS["Base+AllShocks"])


def _feature_group(col: str) -> str:
    if col.startswith("typhoon_"):
        return "Typhoon"
    if col.startswith("delta_diesel_"):
        return "Diesel"
    if col.startswith("delta_import_cost_"):
        return "ImportCost"
    return "Base"


def compute_ccf_analysis(master_df: pd.DataFrame) -> pd.DataFrame:
    """Compute CCF between (a) weekly differenced rice & shocks (lags 1-8) and (b) 4-week target & shock lags 1-4."""
    rice_df = pd.read_csv(PROCESSED_DIR / "da_rice_weekly.csv")
    diesel_df = pd.read_csv(PROCESSED_DIR / "doe_diesel_weekly.csv")
    typhoon_df = pd.read_csv(PROCESSED_DIR / "weekly_typhoon_features.csv")
    import_df = pd.read_csv(PROCESSED_DIR / "import_cost_weekly.csv")

    merged = (
        diesel_df[["week_start_date", "ncr_regular_diesel_price"]]
        .merge(typhoon_df[["week_start_date", "typhoon_intensity_score"]], on="week_start_date", how="inner")
        .merge(import_df[["week_start_date", "import_cost_php_kg"]], on="week_start_date", how="inner")
        .merge(rice_df[["week_start_date", "local_rice_php_kg"]], on="week_start_date", how="left")
        .sort_values("week_start_date")
        .reset_index(drop=True)
    )
    merged["delta_rice"] = merged["local_rice_php_kg"].diff(1)
    merged["delta_diesel"] = merged["ncr_regular_diesel_price"].diff(1)
    merged["delta_import_cost"] = merged["import_cost_php_kg"].diff(1)

    rows: list[dict[str, Any]] = []
    shock_series = [
        ("Typhoon", "typhoon_intensity_score"),
        ("Diesel", "delta_diesel"),
        ("ImportCost", "delta_import_cost"),
    ]

    # 1. Weekly differenced CCF for lags k = 1..8
    for group_name, col in shock_series:
        for lag in range(1, 9):
            x = merged[col].shift(lag)
            y = merged["delta_rice"]
            valid = x.notna() & y.notna()
            xv = x.loc[valid].astype(float).to_numpy()
            yv = y.loc[valid].astype(float).to_numpy()
            r, pval = stats.pearsonr(xv, yv)
            n = int(len(xv))
            bound_95 = 1.96 / math.sqrt(n)
            rows.append({
                "analysis_scope": "weekly_diff_rice_vs_lagged_shock",
                "shock_group": group_name,
                "predictor": f"{col}_lag{lag}",
                "lag_weeks": lag,
                "n_obs": n,
                "pearson_r": round(float(r), 6),
                "p_value": round(float(pval), 6),
                "bartlett_95_bound": round(bound_95, 6),
                "exceeds_95_bound": bool(abs(r) > bound_95),
            })

    # 2. Direct 4-week target (delta_y_target) vs 12 shock predictors on non-imputed origins
    non_imp = master_df.loc[master_df["is_target_imputed"] == 0].copy()
    shock_cols_12 = [
        ("Typhoon", "typhoon_score_lag"),
        ("Diesel", "delta_diesel_lag"),
        ("ImportCost", "delta_import_cost_lag"),
    ]
    for group_name, prefix in shock_cols_12:
        for lag in (1, 2, 3, 4):
            col = f"{prefix}{lag}"
            xv = non_imp[col].astype(float).to_numpy()
            yv = non_imp["delta_y_target"].astype(float).to_numpy()
            r, pval = stats.pearsonr(xv, yv)
            n = int(len(xv))
            bound_95 = 1.96 / math.sqrt(n)
            rows.append({
                "analysis_scope": "target_4w_delta_vs_master_lag",
                "shock_group": group_name,
                "predictor": col,
                "lag_weeks": lag,
                "n_obs": n,
                "pearson_r": round(float(r), 6),
                "p_value": round(float(pval), 6),
                "bartlett_95_bound": round(bound_95, 6),
                "exceeds_95_bound": bool(abs(r) > bound_95),
            })

    return pd.DataFrame(rows)


def compute_arimax_exog_coefficients(
    master_df: pd.DataFrame,
    arimax_allshocks_order: tuple[int, int, int],
) -> pd.DataFrame:
    """Fit standardized ARIMAX+Fourier (Base+AllShocks) on train_initial and full embargoed window."""
    work = master_df.copy()
    work["_dt"] = work["origin_date"].map(_to_date)
    work = work.sort_values("_dt").reset_index(drop=True)

    # Window 1: Initial training window (<= 2025-09-08, n=102 non-imputed)
    # Window 2: Final embargoed training window at last origin 2026-11-02 (<= 2026-10-05, n=158 non-imputed)
    windows = [
        ("train_initial_102", date(2025, 9, 8)),
        ("final_embargoed_158", date(2026, 10, 5)),
    ]

    p, d, q = arimax_allshocks_order
    trend = "c" if d == 0 else "n"
    rows: list[dict[str, Any]] = []

    for win_name, end_dt in windows:
        sub = work.loc[work["_dt"] <= end_dt].copy()
        endog = sub["delta_y_target"].astype(float).to_numpy(copy=True)
        imp_mask = sub["is_target_imputed"].astype(int).to_numpy() == 1
        endog[imp_mask] = np.nan

        scaler = StandardScaler()
        scaler.fit(sub.loc[~imp_mask, ALL_18_FEATURES].astype(float).to_numpy())
        exog_scaled = pd.DataFrame(
            scaler.transform(sub[ALL_18_FEATURES].astype(float).to_numpy()),
            columns=ALL_18_FEATURES,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", UserWarning)
            warnings.simplefilter("ignore", RuntimeWarning)
            model = SARIMAX(
                endog=endog,
                exog=exog_scaled,
                order=(p, d, q),
                trend=trend,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            res = model.fit(disp=False, maxiter=300)

        conf = res.conf_int(alpha=0.05)
        for col in ALL_18_FEATURES:
            coef = float(res.params[col])
            se = float(res.bse[col])
            zval = float(res.zvalues[col])
            pval = float(res.pvalues[col])
            ci_lo = float(conf.loc[col, 0])
            ci_hi = float(conf.loc[col, 1])
            rows.append({
                "fit_window": win_name,
                "arimax_order": f"({p},{d},{q})",
                "n_non_imputed": int((~imp_mask).sum()),
                "feature": col,
                "feature_group": _feature_group(col),
                "coef_standardized": round(coef, 6),
                "std_err": round(se, 6),
                "z_stat": round(zval, 4),
                "p_value": round(pval, 6),
                "ci_lower_95": round(ci_lo, 6),
                "ci_upper_95": round(ci_hi, 6),
                "significant_alpha_05": bool(pval < 0.05),
            })

    return pd.DataFrame(rows)


def compute_out_of_sample_shap(
    master_df: pd.DataFrame,
    selected_params: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Compute strictly zero-leakage out-of-sample TreeSHAP over all 59 scored test origins & 5 seeds."""
    wf_splits = [
        (eval_dt, tr_df, ev_row)
        for eval_dt, tr_df, ev_row in iter_walk_forward_origins(master_df, exclude_imputed_train_targets=True)
        if int(ev_row["is_target_imputed"]) == 0
    ]
    if len(wf_splits) != 59:
        raise AssertionError(f"Expected 59 scored test origins for SHAP, got {len(wf_splits)}")

    rows: list[dict[str, Any]] = []
    shap_matrices: dict[str, np.ndarray] = {}

    for family in ("random_forest", "gradient_boosting"):
        params = selected_params[f"{family}__Base+AllShocks"]
        # Accumulate shape (n_seeds, 59, 18)
        all_seed_shaps: list[np.ndarray] = []

        for seed in RANDOM_SEEDS:
            origin_shaps: list[np.ndarray] = []
            for _, tr_df, ev_row in wf_splits:
                X_tr = tr_df[ALL_18_FEATURES].astype(float).to_numpy()
                y_tr = tr_df["delta_y_target"].astype(float).to_numpy()
                X_ev = np.asarray([[float(ev_row[c]) for c in ALL_18_FEATURES]], dtype=float)

                if family == "random_forest":
                    est = RandomForestRegressor(
                        n_estimators=int(params["n_estimators"]),
                        max_depth=params["max_depth"],
                        min_samples_leaf=int(params["min_samples_leaf"]),
                        max_features=params["max_features"],
                        random_state=seed,
                        n_jobs=1,
                    )
                else:
                    est = GradientBoostingRegressor(
                        n_estimators=int(params["n_estimators"]),
                        learning_rate=float(params["learning_rate"]),
                        max_depth=int(params["max_depth"]),
                        min_samples_leaf=int(params["min_samples_leaf"]),
                        subsample=float(params["subsample"]),
                        random_state=seed,
                    )

                est.fit(X_tr, y_tr)
                explainer = shap.TreeExplainer(est)
                sv = np.asarray(explainer.shap_values(X_ev), dtype=float).reshape(-1)
                origin_shaps.append(sv)
            all_seed_shaps.append(np.vstack(origin_shaps))

        # Mean SHAP across the 5 fixed seeds for each (origin, feature) -> shape (59, 18)
        mean_shap_mat = np.mean(np.stack(all_seed_shaps, axis=0), axis=0)
        shap_matrices[family] = mean_shap_mat

        mean_abs = np.mean(np.abs(mean_shap_mat), axis=0)
        mean_signed = np.mean(mean_shap_mat, axis=0)
        std_signed = np.std(mean_shap_mat, axis=0, ddof=1)
        total_abs = float(np.sum(mean_abs))

        order_idx = np.argsort(-mean_abs)
        ranks = np.empty_like(order_idx)
        ranks[order_idx] = np.arange(1, len(ALL_18_FEATURES) + 1)

        for j, feat in enumerate(ALL_18_FEATURES):
            rows.append({
                "model_family": family,
                "variant": "Base+AllShocks",
                "n_scored_origins": len(wf_splits),
                "n_seeds": len(RANDOM_SEEDS),
                "feature": feat,
                "feature_group": _feature_group(feat),
                "mean_abs_shap": round(float(mean_abs[j]), 6),
                "pct_total_importance": round(float((mean_abs[j] / total_abs) * 100.0), 4),
                "mean_signed_shap": round(float(mean_signed[j]), 6),
                "std_shap": round(float(std_signed[j]), 6),
                "rank": int(ranks[j]),
            })

    shap_df = pd.DataFrame(rows).sort_values(["model_family", "rank"]).reset_index(drop=True)
    return shap_df, shap_matrices


def compute_typhoon_subgroup_mae(test_preds_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Typhoon-affected (n=25) vs. Non-typhoon (n=34) test MAE across all 17 models."""
    scored = test_preds_df.loc[test_preds_df["is_target_imputed"] == 0].copy().reset_index(drop=True)
    ty_mask = scored["typhoon_affected_lag1_4"].astype(int).to_numpy() == 1
    non_ty_mask = ~ty_mask

    n_ty = int(ty_mask.sum())
    n_non_ty = int(non_ty_mask.sum())
    if n_ty != 25 or n_non_ty != 34:
        raise AssertionError(f"Expected 25 typhoon and 34 non-typhoon scored origins, got {n_ty} and {n_non_ty}")

    y_true = scored["y_target"].astype(float).to_numpy()
    y_naive = scored["naive_persistence_pred_level"].astype(float).to_numpy()
    naive_ty_mae = float(np.mean(np.abs(y_true[ty_mask] - y_naive[ty_mask])))
    naive_non_mae = float(np.mean(np.abs(y_true[non_ty_mask] - y_naive[non_ty_mask])))

    entries: list[tuple[str, str, str]] = [
        ("naive_persistence", "Baseline", "naive_persistence_pred_level"),
        ("seasonal_naive_52w", "Baseline", "seasonal_naive_52w_pred_level"),
    ]
    for fam in MODEL_FAMILIES:
        for var in VARIANT_ORDER:
            entries.append((fam, var, f"{fam}__{var.lower().replace('+', '_')}_pred_level"))

    # Capture each family's Base typhoon MAE for same-family comparison
    base_ty_maes: dict[str, float] = {}
    for fam in MODEL_FAMILIES:
        col = f"{fam}__base_pred_level"
        yp = scored[col].astype(float).to_numpy()
        base_ty_maes[fam] = float(np.mean(np.abs(y_true[ty_mask] - yp[ty_mask])))

    rows: list[dict[str, Any]] = []
    for fam, var, col in entries:
        yp = scored[col].astype(float).to_numpy()
        err_ty = y_true[ty_mask] - yp[ty_mask]
        err_non = y_true[non_ty_mask] - yp[non_ty_mask]

        mae_ty = float(np.mean(np.abs(err_ty)))
        rmse_ty = float(np.sqrt(np.mean(err_ty ** 2)))
        mae_non = float(np.mean(np.abs(err_non)))
        rmse_non = float(np.sqrt(np.mean(err_non ** 2)))

        pct_vs_naive_ty = ((naive_ty_mae - mae_ty) / naive_ty_mae) * 100.0
        pct_vs_naive_non = ((naive_non_mae - mae_non) / naive_non_mae) * 100.0
        if fam in base_ty_maes and var != "Base":
            pct_vs_base_ty = ((base_ty_maes[fam] - mae_ty) / base_ty_maes[fam]) * 100.0
        elif fam in base_ty_maes:
            pct_vs_base_ty = 0.0
        else:
            pct_vs_base_ty = np.nan

        rows.append({
            "model_family": fam,
            "variant": var,
            "n_typhoon_scored": n_ty,
            "mae_typhoon": round(mae_ty, 6),
            "rmse_typhoon": round(rmse_ty, 6),
            "pct_red_vs_naive_typhoon": round(pct_vs_naive_ty, 4),
            "pct_red_vs_base_typhoon": round(pct_vs_base_ty, 4) if not math.isnan(pct_vs_base_ty) else np.nan,
            "n_non_typhoon_scored": n_non_ty,
            "mae_non_typhoon": round(mae_non, 6),
            "rmse_non_typhoon": round(rmse_non, 6),
            "pct_red_vs_naive_non_typhoon": round(pct_vs_naive_non, 4),
            "mae_gap_typhoon_minus_non": round(mae_ty - mae_non, 6),
        })

    return pd.DataFrame(rows)


def compute_hyperparam_sensitivity(tuning_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize inner-CV MAE sensitivity across the 12 locked configurations per family (Base & Base+AllShocks)."""
    sub = tuning_df.loc[tuning_df["variant"].isin(["Base", "Base+AllShocks"])].copy()
    parsed = sub["hyperparams_json"].map(json.loads)

    labels: list[str] = []
    for fam, pdict in zip(sub["model_family"].tolist(), parsed.tolist()):
        if fam == "arimax_fourier":
            o = pdict["order"]
            labels.append(f"({o[0]},{o[1]},{o[2]})")
        elif fam == "random_forest":
            d_str = "None" if pdict["max_depth"] is None else str(pdict["max_depth"])
            labels.append(f"d={d_str}, leaf={pdict['min_samples_leaf']}, mf={pdict['max_features']}")
        else:
            labels.append(f"n={pdict['n_estimators']}, lr={pdict['learning_rate']}, d={pdict['max_depth']}")

    sub["config_label"] = labels
    return sub[[
        "model_family",
        "variant",
        "config_idx",
        "config_label",
        "fold1_mae",
        "fold2_mae",
        "fold3_mae",
        "cv_mae_mean",
        "cv_mae_std",
        "cv_rmse_mean",
        "is_selected",
    ]].reset_index(drop=True)


def _plot_shap_and_ccf(shap_df: pd.DataFrame, ccf_df: pd.DataFrame, out_path: Path) -> None:
    """Plot 2-panel SO4 summary: (A) Out-of-sample TreeSHAP top predictors; (B) Weekly shock CCF lags 1-8."""
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6), dpi=300)

    # Panel A: Out-of-sample SHAP comparison (RF vs GB) for top 12 features by average importance
    ax = axes[0]
    piv = shap_df.pivot(index="feature", columns="model_family", values="mean_abs_shap")
    piv["avg"] = piv.mean(axis=1)
    top12 = piv.sort_values("avg", ascending=True).tail(12)

    y = np.arange(len(top12))
    h = 0.36
    ax.barh(y + h / 2, top12["random_forest"], height=h, color="#2e8b57", alpha=0.9, label="Random Forest (Base+AllShocks)")
    ax.barh(y - h / 2, top12["gradient_boosting"], height=h, color="#d95f02", alpha=0.9, label="Gradient Boosting (Base+AllShocks)")
    ax.set_yticks(y)
    ax.set_yticklabels(top12.index.tolist(), fontsize=8.8)
    ax.set_xlabel("Out-of-Sample Mean |SHAP| (PHP/kg impact, n = 59 scored weeks)")
    ax.set_title("(A) Out-of-Sample TreeSHAP Feature Importance (Top 12)", fontsize=10.8, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.4, frameon=True)

    # Panel B: Weekly differenced CCF (lags 1..8) for Typhoon, Diesel, and Import Cost
    ax2 = axes[1]
    sub_ccf = ccf_df.loc[ccf_df["analysis_scope"] == "weekly_diff_rice_vs_lagged_shock"]
    lags = np.arange(1, 9)
    w = 0.26
    colors = {"Typhoon": "#1f4e79", "Diesel": "#d95f02", "ImportCost": "#6a3d9a"}
    for i, grp in enumerate(("Typhoon", "Diesel", "ImportCost")):
        g = sub_ccf.loc[sub_ccf["shock_group"] == grp].sort_values("lag_weeks")
        ax2.bar(lags + (i - 1) * w, g["pearson_r"].to_numpy(), width=w * 0.92, color=colors[grp], alpha=0.9, label=grp)

    bound = float(sub_ccf["bartlett_95_bound"].iloc[0])
    ax2.axhline(bound, color="#b22222", linestyle="--", linewidth=1.1, label=f"95% Significance Bound (±{bound:.2f})")
    ax2.axhline(-bound, color="#b22222", linestyle="--", linewidth=1.1)
    ax2.axhline(0, color="#333333", linewidth=0.8)
    ax2.axvspan(0.5, 4.5, color="#e6eef7", alpha=0.45, zorder=0, label="Modeled Lag Window (t-1..t-4)")
    ax2.set_xticks(lags)
    ax2.set_xticklabels([f"Lag {k}" for k in lags], fontsize=8.8)
    ax2.set_ylim(-0.35, 0.27)
    ax2.set_ylabel("Cross-Correlation with Weekly ΔRice (Pearson r)")
    ax2.set_title("(B) Lagged Shock Cross-Correlation Function (CCF, Lags 1–8)", fontsize=10.8, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_typhoon_subgroup_and_arimax(
    subgroup_df: pd.DataFrame,
    arimax_coef_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot 2-panel SO4 figure: (A) Typhoon vs Non-typhoon MAE; (B) Standardized ARIMAX exogenous coefficients."""
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6), dpi=300)

    # Panel A: Typhoon-affected (n=25) vs Non-typhoon (n=34) MAE for key variants
    ax = axes[0]
    pick = [
        ("naive_persistence", "Baseline", "Naive\nPersistence"),
        ("arimax_fourier", "Base", "ARIMAX\nBase"),
        ("arimax_fourier", "Base+Typhoon", "ARIMAX\n+Typhoon"),
        ("random_forest", "Base", "RF\nBase"),
        ("random_forest", "Base+Typhoon", "RF\n+Typhoon"),
        ("gradient_boosting", "Base", "GB\nBase"),
        ("gradient_boosting", "Base+Typhoon", "GB\n+Typhoon"),
        ("gradient_boosting", "Base+AllShocks", "GB\n+AllShocks"),
    ]
    ty_vals, non_vals, lbls = [], [], []
    for fam, var, lbl in pick:
        r = subgroup_df.loc[(subgroup_df["model_family"] == fam) & (subgroup_df["variant"] == var)].iloc[0]
        ty_vals.append(float(r["mae_typhoon"]))
        non_vals.append(float(r["mae_non_typhoon"]))
        lbls.append(lbl)

    x = np.arange(len(lbls))
    w = 0.36
    ax.bar(x - w / 2, ty_vals, width=w, color="#1f4e79", alpha=0.92, label="Typhoon-Affected Origins (n = 25)")
    ax.bar(x + w / 2, non_vals, width=w, color="#8faadc", alpha=0.92, label="Non-Typhoon Origins (n = 34)")
    for xi, tv, nv in zip(x, ty_vals, non_vals):
        ax.text(xi - w / 2, tv + 0.015, f"{tv:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(xi + w / 2, nv + 0.015, f"{nv:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.2)
    ax.set_ylabel("Out-of-Sample MAE (PHP/kg)")
    ax.set_title("(A) Typhoon-Affected vs. Non-Typhoon Test Subgroup MAE", fontsize=10.8, fontweight="bold")
    ax.set_ylim(0, max(max(ty_vals), max(non_vals)) * 1.2)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.4, frameon=True)

    # Panel B: Standardized ARIMAX exogenous coefficients (12 shock features, final embargoed window)
    ax2 = axes[1]
    sub_c = arimax_coef_df.loc[
        (arimax_coef_df["fit_window"] == "final_embargoed_158")
        & (arimax_coef_df["feature_group"] != "Base")
    ].copy()
    sub_c = sub_c.iloc[::-1].reset_index(drop=True)
    y2 = np.arange(len(sub_c))
    grp_colors = {"Typhoon": "#1f4e79", "Diesel": "#d95f02", "ImportCost": "#6a3d9a"}
    c_list = [grp_colors[g] for g in sub_c["feature_group"]]
    coefs = sub_c["coef_standardized"].to_numpy()
    err_lo = coefs - sub_c["ci_lower_95"].to_numpy()
    err_hi = sub_c["ci_upper_95"].to_numpy() - coefs

    ax2.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0)
    for idx in range(len(sub_c)):
        ax2.errorbar(
            coefs[idx],
            y2[idx],
            xerr=[[err_lo[idx]], [err_hi[idx]]],
            fmt="o",
            color=c_list[idx],
            ecolor=c_list[idx],
            capsize=3,
            markersize=6,
            linewidth=1.4,
        )
    ax2.set_yticks(y2)
    ax2.set_yticklabels(sub_c["feature"].tolist(), fontsize=8.6)
    ax2.set_xlabel("Standardized ARIMAX Coefficient ± 95% CI (PHP/kg per 1-SD Shock)")
    ax2.set_title(f"(B) ARIMAX+Fourier Exogenous Shock Effects (n = 158)", fontsize=10.8, fontweight="bold")
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    # Legend proxies
    for grp, col in grp_colors.items():
        ax2.plot([], [], "o-", color=col, label=grp)
    ax2.legend(loc="lower right", fontsize=8.4, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_hyperparam_sensitivity(hp_df: pd.DataFrame, out_path: Path) -> None:
    """Plot 3-panel Hyperparameter Sensitivity Analysis across all 12 locked configs per model family."""
    plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2), dpi=300)

    for ax, fam in zip(axes, MODEL_FAMILIES):
        sub_base = hp_df.loc[(hp_df["model_family"] == fam) & (hp_df["variant"] == "Base")].sort_values("config_idx")
        sub_all = hp_df.loc[(hp_df["model_family"] == fam) & (hp_df["variant"] == "Base+AllShocks")].sort_values("config_idx")

        x = np.arange(len(sub_base))
        ax.errorbar(
            x - 0.12,
            sub_base["cv_mae_mean"],
            yerr=sub_base["cv_mae_std"],
            fmt="o-",
            color="#1f4e79",
            capsize=2.5,
            linewidth=1.3,
            markersize=4.5,
            label="Base (6 features)",
        )
        ax.errorbar(
            x + 0.12,
            sub_all["cv_mae_mean"],
            yerr=sub_all["cv_mae_std"],
            fmt="s--",
            color="#d95f02",
            capsize=2.5,
            linewidth=1.3,
            markersize=4.5,
            label="Base+AllShocks (18 features)",
        )

        # Star the selected config for both variants
        for sub_v, shift, col in ((sub_base, -0.12, "#1f4e79"), (sub_all, 0.12, "#d95f02")):
            sel = sub_v.loc[sub_v["is_selected"]].iloc[0]
            ax.scatter(
                [int(sel["config_idx"]) + shift],
                [float(sel["cv_mae_mean"])],
                marker="*",
                s=140,
                color="#b22222",
                zorder=6,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(sub_base["config_label"].tolist(), rotation=45, ha="right", fontsize=7.6)
        ax.set_title(FAMILY_LABELS[fam], fontsize=10.8, fontweight="bold")
        ax.set_ylabel("Inner-CV MAE ± Fold SD (PHP/kg)")
        ax.grid(axis="y", linestyle=":", alpha=0.45)

    handles, labels = axes[0].get_legend_handles_labels()
    star_handle = plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#b22222", markersize=11, label="Selected Best Config (Lowest Inner-CV MAE)")
    handles.append(star_handle)
    labels.append("Selected Best Config (Lowest Inner-CV MAE)")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=3, frameon=True, fontsize=8.8)

    fig.suptitle(
        "Hyperparameter Sensitivity Analysis Across Equal 12-Config Budgets (3-Fold Embargoed Inner CV)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.015,
        0.01,
        "Note: Error bars show SD across 3 expanding embargoed inner-CV folds inside train_initial (<= 2025-09-08).",
        fontsize=8.2,
        color="#444444",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.87])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def run_so4_attribution() -> dict[str, Any]:
    """Run full SO4 attribution, typhoon subgroup MAE, and hyperparameter sensitivity pipeline."""
    master_df = pd.read_csv(MASTER_CSV_PATH)
    tuning_df = pd.read_csv(HYPERPARAM_TUNING_PATH)
    test_preds_df = pd.read_csv(TEST_PREDICTIONS_PATH)
    ablation_audit = json.loads(ABLATION_AUDIT_JSON_PATH.read_text(encoding="utf-8"))
    selected_params = ablation_audit["selected_hyperparams_per_model"]

    print("Step 1/5: Computing Cross-Correlation Function (CCF)...")
    ccf_df = compute_ccf_analysis(master_df)

    print("Step 2/5: Computing standardized ARIMAX + Fourier exogenous coefficients...")
    arimax_order = tuple(int(x) for x in selected_params["arimax_fourier__Base+AllShocks"]["order"])
    arimax_coef_df = compute_arimax_exog_coefficients(master_df, arimax_order)

    print("Step 3/5: Computing strictly out-of-sample TreeSHAP (59 scored origins x 5 seeds)...")
    shap_df, _ = compute_out_of_sample_shap(master_df, selected_params)

    print("Step 4/5: Computing Typhoon-affected (n=25) vs. Non-typhoon (n=34) subgroup MAE & hyperparameter sensitivity...")
    subgroup_df = compute_typhoon_subgroup_mae(test_preds_df)
    hp_sens_df = compute_hyperparam_sensitivity(tuning_df)

    print("Step 5/5: Exporting SO4 tables, JSON audit, and 300 DPI figures...")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    ccf_df.to_csv(CCF_CSV_PATH, index=False)
    arimax_coef_df.to_csv(ARIMAX_COEF_CSV_PATH, index=False)
    shap_df.to_csv(SHAP_CSV_PATH, index=False)
    subgroup_df.to_csv(TYPHOON_SUBGROUP_CSV_PATH, index=False)
    hp_sens_df.to_csv(HP_SENS_CSV_PATH, index=False)

    _plot_shap_and_ccf(shap_df, ccf_df, FIG_SHAP_CCF_PATH)
    _plot_typhoon_subgroup_and_arimax(subgroup_df, arimax_coef_df, FIG_TYPHOON_ARIMAX_PATH)
    _plot_hyperparam_sensitivity(hp_sens_df, FIG_HP_SENS_PATH)

    # Summarize group-level SHAP shares
    shap_group_shares: dict[str, dict[str, float]] = {}
    for fam in ("random_forest", "gradient_boosting"):
        sub = shap_df.loc[shap_df["model_family"] == fam]
        grp_sum = sub.groupby("feature_group")["pct_total_importance"].sum().round(2).to_dict()
        shap_group_shares[fam] = {str(k): float(v) for k, v in grp_sum.items()}

    sig_ccf = ccf_df.loc[ccf_df["exceeds_95_bound"], ["analysis_scope", "shock_group", "predictor", "lag_weeks", "pearson_r", "p_value"]].to_dict(orient="records")
    sig_arimax = arimax_coef_df.loc[
        (arimax_coef_df["fit_window"] == "final_embargoed_158") & (arimax_coef_df["significant_alpha_05"]),
        ["feature", "feature_group", "coef_standardized", "p_value"],
    ].to_dict(orient="records")

    best_ty_row = subgroup_df.sort_values("mae_typhoon").iloc[0]
    hp_range = {}
    for fam in MODEL_FAMILIES:
        for var in ("Base", "Base+AllShocks"):
            sub_h = hp_sens_df.loc[(hp_sens_df["model_family"] == fam) & (hp_sens_df["variant"] == var)]
            hp_range[f"{fam}__{var}"] = {
                "min_cv_mae": round(float(sub_h["cv_mae_mean"].min()), 4),
                "max_cv_mae": round(float(sub_h["cv_mae_mean"].max()), 4),
                "spread_cv_mae": round(float(sub_h["cv_mae_mean"].max() - sub_h["cv_mae_mean"].min()), 4),
            }

    audit = {
        "ccf_significant_lags_95": sig_ccf,
        "arimax_base_allshocks_order": list(arimax_order),
        "arimax_significant_features_final_158": sig_arimax,
        "shap_group_importance_pct": shap_group_shares,
        "shap_top5_random_forest": shap_df.loc[shap_df["model_family"] == "random_forest"].head(5)[
            ["rank", "feature", "feature_group", "mean_abs_shap", "pct_total_importance"]
        ].to_dict(orient="records"),
        "shap_top5_gradient_boosting": shap_df.loc[shap_df["model_family"] == "gradient_boosting"].head(5)[
            ["rank", "feature", "feature_group", "mean_abs_shap", "pct_total_importance"]
        ].to_dict(orient="records"),
        "typhoon_subgroup_counts": {"typhoon_affected_scored": 25, "non_typhoon_scored": 34},
        "best_typhoon_subgroup_model": {
            "model_family": str(best_ty_row["model_family"]),
            "variant": str(best_ty_row["variant"]),
            "mae_typhoon": float(best_ty_row["mae_typhoon"]),
            "mae_non_typhoon": float(best_ty_row["mae_non_typhoon"]),
            "pct_red_vs_naive_typhoon": float(best_ty_row["pct_red_vs_naive_typhoon"]),
        },
        "hyperparam_sensitivity_cv_mae_range": hp_range,
    }
    SO4_AUDIT_JSON_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print("SO4 attribution & hyperparameter sensitivity complete!")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 SO4 attribution & hyperparameter sensitivity (Issue #9)")
    parser.add_argument("--run", action="store_true", help="Run full SO4 attribution pipeline")
    parser.add_argument("--replot-only", action="store_true", help="Re-render SO4 figures from saved CSVs")
    args = parser.parse_args()
    if args.replot_only:
        ccf_df = pd.read_csv(CCF_CSV_PATH)
        arimax_coef_df = pd.read_csv(ARIMAX_COEF_CSV_PATH)
        shap_df = pd.read_csv(SHAP_CSV_PATH)
        subgroup_df = pd.read_csv(TYPHOON_SUBGROUP_CSV_PATH)
        hp_sens_df = pd.read_csv(HP_SENS_CSV_PATH)
        _plot_shap_and_ccf(shap_df, ccf_df, FIG_SHAP_CCF_PATH)
        _plot_typhoon_subgroup_and_arimax(subgroup_df, arimax_coef_df, FIG_TYPHOON_ARIMAX_PATH)
        _plot_hyperparam_sensitivity(hp_sens_df, FIG_HP_SENS_PATH)
        print("Re-rendered SO4 figures cleanly.")
    elif args.run or True:
        run_so4_attribution()


if __name__ == "__main__":
    main()
