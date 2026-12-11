"""Phase 3 (Issue #8) — 5-variant shock ablation ladder, equal-budget CV tuning & HLN-DM evaluation.

Evaluates 3 model families across the 5 locked ablation variants on `master_weekly_dataset.csv`:
- Families: `arimax_fourier`, `random_forest`, `gradient_boosting`
- Variants: `Base`, `Base+Typhoon`, `Base+Diesel`, `Base+ImportCost`, `Base+AllShocks`
- Equal hyperparameter budget: 12 configurations per family (`HYPERPARAM_GRIDS` in `walk_forward.py`),
  tuned strictly on `train_initial` (`2023-09-18`..`2025-09-08`) via 3-split embargoed expanding inner CV.
- Outer evaluation: 60-origin expanding walk-forward test window (`2025-09-15`..`2026-11-02`),
  enforcing the 4-week overlapping-target embargo (`s <= t - 4w`), excluding imputed targets
  from training and scoring (`n = 59` scored test origins), across 5 fixed seeds
  `(42, 102, 202, 302, 402)`.
- Statistical testing: One-sided Harvey-Leybourne-Newbold Diebold-Mariano (HLN-DM, alpha=0.05)
  vs. 4-week Naive Persistence (SO2) and vs. same-family `Base` (SO3, paired with >=5.0% MAE reduction).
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
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.models.walk_forward import (
    ABLATION_VARIANTS,
    FORECAST_HORIZON_WEEKS,
    HYPERPARAM_GRIDS,
    INNER_CV_SPLITS,
    INNER_CV_VAL_SIZE,
    RANDOM_SEEDS,
    compute_mase_denominator,
    evaluate_forecasts,
    hln_dm_test,
    iter_inner_expanding_cv,
    iter_walk_forward_origins,
)
from src.utils.leakage import (
    FIRST_ORIGIN,
    INITIAL_TRAIN_END_ORIGIN,
    LAST_ORIGIN,
    TEST_START_ORIGIN,
    generate_monday_grid,
    is_training_origin_allowed,
    target_week_for_origin,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
TABLES_DIR = REPO_ROOT / "outputs" / "tables"
FIGURES_DIR = REPO_ROOT / "outputs" / "figures"

MASTER_CSV_PATH = PROCESSED_DIR / "master_weekly_dataset.csv"
NAIVE_PRED_PATH = TABLES_DIR / "phase2_naive_predictions.csv"
NAIVE_BASELINES_PATH = TABLES_DIR / "phase2_naive_baselines.csv"

ABLATION_SUMMARY_PATH = TABLES_DIR / "phase3_ablation_summary.csv"
HYPERPARAM_TUNING_PATH = TABLES_DIR / "phase3_hyperparam_tuning_all.csv"
TEST_PREDICTIONS_PATH = TABLES_DIR / "phase3_test_predictions.csv"
SEED_METRICS_PATH = TABLES_DIR / "phase3_seed_metrics.csv"
ABLATION_AUDIT_JSON_PATH = TABLES_DIR / "phase3_ablation_audit_summary.json"

FIG_ABLATION_MAE_PATH = FIGURES_DIR / "so2_so3_ablation_mae_comparison.png"
FIG_FORECAST_TRAJ_PATH = FIGURES_DIR / "so2_so3_forecast_trajectories.png"

MODEL_FAMILIES: tuple[str, ...] = ("arimax_fourier", "random_forest", "gradient_boosting")
VARIANT_ORDER: tuple[str, ...] = (
    "Base",
    "Base+Typhoon",
    "Base+Diesel",
    "Base+ImportCost",
    "Base+AllShocks",
)

FAMILY_LABELS: dict[str, str] = {
    "arimax_fourier": "ARIMAX + Fourier",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}


def _to_date(val: Any) -> date:
    if isinstance(val, date) and not isinstance(val, pd.Timestamp):
        return val
    return date.fromisoformat(str(val)[:10])


def _fit_predict_arimax(
    full_df: pd.DataFrame,
    train_end_dt: date,
    eval_dts: list[date],
    feature_cols: list[str],
    order: tuple[int, int, int],
) -> np.ndarray:
    """Fit zero-leakage SARIMAX on contiguous weekly origins <= train_end_dt and forecast eval_dts.

    Imputed training targets are masked to NaN (handled natively by the Kalman filter without
    distorting weekly lag spacing). Exogenous regressors are standardized strictly using the
    non-missing training window statistics. All exogenous rows in the embargo + evaluation horizon
    strictly belong to origins <= max(eval_dts) whose features only use weeks < origin.
    """
    work = full_df.copy()
    work["_dt"] = work["origin_date"].map(_to_date)
    work = work.sort_values("_dt").reset_index(drop=True)

    train_sub = work.loc[work["_dt"] <= train_end_dt].copy()
    max_eval_dt = max(eval_dts)
    # Contiguous future origins strictly after train_end_dt up to max_eval_dt
    future_sub = work.loc[(work["_dt"] > train_end_dt) & (work["_dt"] <= max_eval_dt)].copy()
    if train_sub.empty or future_sub.empty:
        raise ValueError(f"Empty train ({len(train_sub)}) or future ({len(future_sub)}) slice for ARIMAX")

    # Mask imputed training targets as NaN so they never enter the likelihood
    endog = train_sub["delta_y_target"].astype(float).to_numpy(copy=True)
    imputed_mask = train_sub["is_target_imputed"].astype(int).to_numpy() == 1
    endog[imputed_mask] = np.nan

    # Standardize exogenous features strictly on valid training rows (zero leakage)
    scaler = StandardScaler()
    valid_train_X = train_sub.loc[~imputed_mask, feature_cols].astype(float).to_numpy()
    scaler.fit(valid_train_X)
    exog_train = scaler.transform(train_sub[feature_cols].astype(float).to_numpy())
    exog_future = scaler.transform(future_sub[feature_cols].astype(float).to_numpy())

    p, d, q = order
    trend = "c" if d == 0 else "n"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            model = SARIMAX(
                endog=endog,
                exog=exog_train,
                order=(p, d, q),
                trend=trend,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            res = model.fit(disp=False, maxiter=200)
            fc = np.asarray(res.forecast(steps=len(future_sub), exog=exog_future), dtype=float)
        except Exception:
            # Deterministic fallback to zero-change persistence if optimizer encounters singular Hessian
            fc = np.zeros(len(future_sub), dtype=float)

    if not np.all(np.isfinite(fc)):
        fc = np.where(np.isfinite(fc), fc, 0.0)
    # Guard against numerical explosion on high-order unstable roots
    fc = np.clip(fc, -15.0, 15.0)

    fc_by_dt = dict(zip(future_sub["_dt"].tolist(), fc.tolist()))
    return np.asarray([fc_by_dt[dt] for dt in eval_dts], dtype=float)


def _fit_predict_ml(
    family: str,
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: list[str],
    params: dict[str, Any],
    seed: int,
) -> np.ndarray:
    """Fit Random Forest or Gradient Boosting on embargoed non-imputed train_df and predict eval_df."""
    X_tr = train_df[feature_cols].astype(float).to_numpy()
    y_tr = train_df["delta_y_target"].astype(float).to_numpy()
    X_ev = eval_df[feature_cols].astype(float).to_numpy()

    if family == "random_forest":
        est = RandomForestRegressor(
            n_estimators=int(params["n_estimators"]),
            max_depth=params["max_depth"],
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_features=params["max_features"],
            random_state=seed,
            n_jobs=1,
        )
    elif family == "gradient_boosting":
        est = GradientBoostingRegressor(
            n_estimators=int(params["n_estimators"]),
            learning_rate=float(params["learning_rate"]),
            max_depth=int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            subsample=float(params["subsample"]),
            random_state=seed,
        )
    else:
        raise ValueError(f"Unsupported ML family: {family}")

    est.fit(X_tr, y_tr)
    return np.asarray(est.predict(X_ev), dtype=float)


def tune_hyperparameters_inner_cv(
    master_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[tuple[str, str], dict[str, Any]]]:
    """Tune all 12 locked configurations per (family, variant) strictly inside `train_initial`."""
    train_initial_non_imp = (
        master_df.loc[(master_df["split"] == "train_initial") & (master_df["is_target_imputed"] == 0)]
        .copy()
        .reset_index(drop=True)
    )
    folds = list(
        iter_inner_expanding_cv(
            train_initial_non_imp,
            n_splits=INNER_CV_SPLITS,
            val_size=INNER_CV_VAL_SIZE,
        )
    )
    # Verify strict embargo inside every inner CV fold
    for fold_idx, (itr, ival) in enumerate(folds):
        val_start_dt = _to_date(ival["origin_date"].iloc[0])
        for s_str in itr["origin_date"]:
            if not is_training_origin_allowed(_to_date(s_str), val_start_dt):
                raise AssertionError(f"Inner CV embargo violation in fold {fold_idx}: {s_str} vs {val_start_dt}")

    tuning_rows: list[dict[str, Any]] = []
    best_configs: dict[tuple[str, str], dict[str, Any]] = {}

    for family in MODEL_FAMILIES:
        grid = HYPERPARAM_GRIDS[family]
        for variant in VARIANT_ORDER:
            feature_cols = list(ABLATION_VARIANTS[variant])
            variant_records: list[dict[str, Any]] = []

            for cfg_idx, cfg in enumerate(grid):
                fold_maes: list[float] = []
                fold_rmses: list[float] = []

                for itr, ival in folds:
                    y_true_level = ival["y_target"].astype(float).to_numpy()
                    y_base = ival["y_t_minus_1"].astype(float).to_numpy()

                    if family == "arimax_fourier":
                        train_end_dt = _to_date(itr["origin_date"].iloc[-1])
                        eval_dts = [_to_date(d) for d in ival["origin_date"].tolist()]
                        pred_delta = _fit_predict_arimax(
                            full_df=master_df,
                            train_end_dt=train_end_dt,
                            eval_dts=eval_dts,
                            feature_cols=feature_cols,
                            order=tuple(int(x) for x in cfg["order"]),
                        )
                        pred_level = y_base + pred_delta
                        f_mae = float(np.mean(np.abs(y_true_level - pred_level)))
                        f_rmse = float(np.sqrt(np.mean((y_true_level - pred_level) ** 2)))
                    else:
                        seed_preds = [
                            _fit_predict_ml(family, itr, ival, feature_cols, cfg, seed)
                            for seed in RANDOM_SEEDS
                        ]
                        # Evaluate mean MAE across all 5 seeds for seed-stable model selection
                        s_maes = [
                            float(np.mean(np.abs(y_true_level - (y_base + sp))))
                            for sp in seed_preds
                        ]
                        s_rmses = [
                            float(np.sqrt(np.mean((y_true_level - (y_base + sp)) ** 2)))
                            for sp in seed_preds
                        ]
                        f_mae = float(np.mean(s_maes))
                        f_rmse = float(np.mean(s_rmses))

                    fold_maes.append(f_mae)
                    fold_rmses.append(f_rmse)

                rec = {
                    "model_family": family,
                    "variant": variant,
                    "config_idx": cfg_idx,
                    "hyperparams_json": json.dumps(cfg, sort_keys=True),
                    "fold1_mae": round(fold_maes[0], 6),
                    "fold2_mae": round(fold_maes[1], 6),
                    "fold3_mae": round(fold_maes[2], 6),
                    "cv_mae_mean": round(float(np.mean(fold_maes)), 6),
                    "cv_mae_std": round(float(np.std(fold_maes, ddof=1)), 6),
                    "cv_rmse_mean": round(float(np.mean(fold_rmses)), 6),
                    "is_selected": False,
                    "_cfg_obj": cfg,
                }
                variant_records.append(rec)

            # Pick strictly lowest cv_mae_mean (ties broken by lowest config_idx)
            best_rec = min(variant_records, key=lambda r: (r["cv_mae_mean"], r["config_idx"]))
            best_rec["is_selected"] = True
            best_configs[(family, variant)] = {
                "config_idx": best_rec["config_idx"],
                "params": best_rec["_cfg_obj"],
                "hyperparams_json": best_rec["hyperparams_json"],
                "cv_mae_mean": best_rec["cv_mae_mean"],
                "cv_mae_std": best_rec["cv_mae_std"],
            }
            for r in variant_records:
                clean_r = {k: v for k, v in r.items() if k != "_cfg_obj"}
                tuning_rows.append(clean_r)

    tuning_df = pd.DataFrame(tuning_rows)
    return tuning_df, best_configs


def _compute_test_block_spread(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_blocks: int = 3,
) -> tuple[float, float]:
    """Compute MAE mean and std across 3 chronological out-of-sample blocks."""
    indices = np.array_split(np.arange(len(y_true)), n_blocks)
    block_maes = [float(np.mean(np.abs(y_true[idx] - y_pred[idx]))) for idx in indices]
    return float(np.mean(block_maes)), float(np.std(block_maes, ddof=1))


def run_ablation_ladder(
    master_path: Path = MASTER_CSV_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run inner-CV tuning + 60-origin expanding walk-forward ablation ladder across all 15 models."""
    master_df = pd.read_csv(master_path)
    mase_denom = compute_mase_denominator(master_df)

    print("Step 1/3: Running 3-split embargoed inner CV tuning (12 configs x 3 families x 5 variants = 180 runs)...")
    tuning_df, best_configs = tune_hyperparameters_inner_cv(master_df)

    # Prepare outer test predictions container aligned to test_60
    test_meta = master_df.loc[master_df["split"] == "test_60", [
        "origin_date",
        "last_finalized_week",
        "target_week_date",
        "seasonal_lag_week",
        "y_t_minus_1",
        "y_target",
        "y_t_minus_49",
        "delta_y_target",
        "is_target_imputed",
        "typhoon_affected_lag1_4",
    ]].copy().reset_index(drop=True)

    test_meta["naive_persistence_pred_level"] = test_meta["y_t_minus_1"].astype(float)
    test_meta["seasonal_naive_52w_pred_level"] = test_meta["y_t_minus_49"].astype(float)

    scored_mask = test_meta["is_target_imputed"].astype(int).to_numpy() == 0
    y_true_scored = test_meta.loc[scored_mask, "y_target"].astype(float).to_numpy()
    y_naive_scored = test_meta.loc[scored_mask, "naive_persistence_pred_level"].astype(float).to_numpy()
    y_seasonal_scored = test_meta.loc[scored_mask, "seasonal_naive_52w_pred_level"].astype(float).to_numpy()

    naive_metrics = evaluate_forecasts(y_true_scored, y_naive_scored, mase_denom=mase_denom, naive_mae=None)
    naive_mae = float(naive_metrics["mae"])
    seasonal_metrics = evaluate_forecasts(y_true_scored, y_seasonal_scored, mase_denom=mase_denom, naive_mae=naive_mae)

    print("Step 2/3: Running 60-origin expanding walk-forward evaluation across 15 models & 5 fixed seeds...")
    # Pre-materialize the 60 embargoed walk-forward splits once (and assert zero embargo violation)
    wf_splits = list(iter_walk_forward_origins(master_df, exclude_imputed_train_targets=True))
    if len(wf_splits) != 60:
        raise AssertionError(f"Expected 60 walk-forward test origins, got {len(wf_splits)}")
    for eval_dt, tr_df, _ in wf_splits:
        max_tr_target = max(target_week_for_origin(_to_date(x)) for x in tr_df["origin_date"])
        if max_tr_target >= eval_dt:
            raise AssertionError(f"Outer walk-forward embargo violation at {eval_dt}: {max_tr_target}")

    # Store canonical level predictions per (family, variant) for SO3 same-family Base comparisons
    pred_levels_by_key: dict[tuple[str, str], np.ndarray] = {}
    seed_metric_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    # Include the two Phase 2 naive baselines at top of summary table for direct SO2 benchmarking
    naive_blk_mean, naive_blk_std = _compute_test_block_spread(y_true_scored, y_naive_scored)
    seas_blk_mean, seas_blk_std = _compute_test_block_spread(y_true_scored, y_seasonal_scored)
    dm_seas_vs_naive = hln_dm_test(y_true_scored, y_naive_scored, y_seasonal_scored, h=FORECAST_HORIZON_WEEKS, loss="mae")

    summary_rows.append({
        "model_family": "naive_persistence",
        "variant": "Baseline",
        "n_features": 0,
        "best_config_idx": -1,
        "best_hyperparams": "{}",
        "n_scored": naive_metrics["n_scored"],
        "mae": round(float(naive_metrics["mae"]), 6),
        "rmse": round(float(naive_metrics["rmse"]), 6),
        "mape": round(float(naive_metrics["mape"]), 6),
        "mase": round(float(naive_metrics["mase"]), 6),
        "pct_mae_reduction_vs_naive": 0.0,
        "hln_dm_stat_vs_naive": 0.0,
        "hln_dm_p_value_vs_naive": 1.0,
        "sig_vs_naive_05": False,
        "pct_mae_reduction_vs_base": np.nan,
        "hln_dm_stat_vs_base": np.nan,
        "hln_dm_p_value_vs_base": np.nan,
        "sig_vs_base_05": False,
        "meets_so3_5pct_and_dm05": False,
        "seed_mae_mean": round(float(naive_metrics["mae"]), 6),
        "seed_mae_std": 0.0,
        "seed_rmse_mean": round(float(naive_metrics["rmse"]), 6),
        "seed_rmse_std": 0.0,
        "cv_fold_mae_mean": np.nan,
        "cv_fold_mae_std": np.nan,
        "test_block_mae_mean": round(naive_blk_mean, 6),
        "test_block_mae_std": round(naive_blk_std, 6),
    })
    summary_rows.append({
        "model_family": "seasonal_naive_52w",
        "variant": "Baseline",
        "n_features": 0,
        "best_config_idx": -1,
        "best_hyperparams": "{}",
        "n_scored": seasonal_metrics["n_scored"],
        "mae": round(float(seasonal_metrics["mae"]), 6),
        "rmse": round(float(seasonal_metrics["rmse"]), 6),
        "mape": round(float(seasonal_metrics["mape"]), 6),
        "mase": round(float(seasonal_metrics["mase"]), 6),
        "pct_mae_reduction_vs_naive": round(float(seasonal_metrics["pct_mae_reduction_vs_naive"]), 6),
        "hln_dm_stat_vs_naive": round(float(dm_seas_vs_naive["hln_dm_stat"]), 6),
        "hln_dm_p_value_vs_naive": round(float(dm_seas_vs_naive["p_value"]), 6),
        "sig_vs_naive_05": bool(dm_seas_vs_naive["significant_alpha_05"]),
        "pct_mae_reduction_vs_base": np.nan,
        "hln_dm_stat_vs_base": np.nan,
        "hln_dm_p_value_vs_base": np.nan,
        "sig_vs_base_05": False,
        "meets_so3_5pct_and_dm05": False,
        "seed_mae_mean": round(float(seasonal_metrics["mae"]), 6),
        "seed_mae_std": 0.0,
        "seed_rmse_mean": round(float(seasonal_metrics["rmse"]), 6),
        "seed_rmse_std": 0.0,
        "cv_fold_mae_mean": np.nan,
        "cv_fold_mae_std": np.nan,
        "test_block_mae_mean": round(seas_blk_mean, 6),
        "test_block_mae_std": round(seas_blk_std, 6),
    })

    for family in MODEL_FAMILIES:
        for variant in VARIANT_ORDER:
            feature_cols = list(ABLATION_VARIANTS[variant])
            bcfg = best_configs[(family, variant)]
            params = bcfg["params"]
            col_slug = f"{family}__{variant.lower().replace('+', '_')}"

            if family == "arimax_fourier":
                order = tuple(int(x) for x in params["order"])
                pred_deltas: list[float] = []
                for eval_dt, tr_df, _ in wf_splits:
                    train_end_dt = _to_date(tr_df["origin_date"].iloc[-1])
                    fc = _fit_predict_arimax(
                        full_df=master_df,
                        train_end_dt=train_end_dt,
                        eval_dts=[eval_dt],
                        feature_cols=feature_cols,
                        order=order,
                    )
                    pred_deltas.append(float(fc[0]))
                pred_delta_arr = np.asarray(pred_deltas, dtype=float)
                pred_level_arr = test_meta["y_t_minus_1"].astype(float).to_numpy() + pred_delta_arr
                per_seed_maes = [
                    float(evaluate_forecasts(y_true_scored, pred_level_arr[scored_mask], mase_denom, naive_mae)["mae"])
                ]
                per_seed_rmses = [
                    float(evaluate_forecasts(y_true_scored, pred_level_arr[scored_mask], mase_denom, naive_mae)["rmse"])
                ]
                seed_metric_rows.append({
                    "model_family": family,
                    "variant": variant,
                    "seed": 0,
                    "mae": round(per_seed_maes[0], 6),
                    "rmse": round(per_seed_rmses[0], 6),
                })
                seed_mae_mean = per_seed_maes[0]
                seed_mae_std = 0.0
                seed_rmse_mean = per_seed_rmses[0]
                seed_rmse_std = 0.0
            else:
                seed_trajs: list[np.ndarray] = []
                per_seed_maes = []
                per_seed_rmses = []
                y_base_all = test_meta["y_t_minus_1"].astype(float).to_numpy()

                for seed in RANDOM_SEEDS:
                    s_deltas: list[float] = []
                    for _, tr_df, ev_row in wf_splits:
                        ev_df = pd.DataFrame([ev_row])
                        fc = _fit_predict_ml(family, tr_df, ev_df, feature_cols, params, seed)
                        s_deltas.append(float(fc[0]))
                    s_level = y_base_all + np.asarray(s_deltas, dtype=float)
                    seed_trajs.append(s_level)

                    sm = evaluate_forecasts(y_true_scored, s_level[scored_mask], mase_denom, naive_mae)
                    per_seed_maes.append(float(sm["mae"]))
                    per_seed_rmses.append(float(sm["rmse"]))
                    seed_metric_rows.append({
                        "model_family": family,
                        "variant": variant,
                        "seed": seed,
                        "mae": round(float(sm["mae"]), 6),
                        "rmse": round(float(sm["rmse"]), 6),
                    })

                # Canonical forecast = 5-seed ensemble average across fixed seeds
                pred_level_arr = np.mean(np.vstack(seed_trajs), axis=0)
                pred_delta_arr = pred_level_arr - y_base_all
                seed_mae_mean = float(np.mean(per_seed_maes))
                seed_mae_std = float(np.std(per_seed_maes, ddof=1))
                seed_rmse_mean = float(np.mean(per_seed_rmses))
                seed_rmse_std = float(np.std(per_seed_rmses, ddof=1))

            pred_levels_by_key[(family, variant)] = pred_level_arr
            test_meta[f"{col_slug}_pred_delta"] = np.round(pred_delta_arr, 6)
            test_meta[f"{col_slug}_pred_level"] = np.round(pred_level_arr, 6)

            y_cand_scored = pred_level_arr[scored_mask]
            m = evaluate_forecasts(y_true_scored, y_cand_scored, mase_denom=mase_denom, naive_mae=naive_mae)
            dm_naive = hln_dm_test(y_true_scored, y_naive_scored, y_cand_scored, h=FORECAST_HORIZON_WEEKS, loss="mae")
            blk_mean, blk_std = _compute_test_block_spread(y_true_scored, y_cand_scored)

            if variant == "Base":
                pct_red_base = 0.0
                dm_base_stat = 0.0
                dm_base_p = 1.0
                sig_base = False
                meets_so3 = False
            else:
                y_base_fam_scored = pred_levels_by_key[(family, "Base")][scored_mask]
                base_fam_mae = float(np.mean(np.abs(y_true_scored - y_base_fam_scored)))
                pct_red_base = float(((base_fam_mae - float(m["mae"])) / base_fam_mae) * 100.0)
                dm_base = hln_dm_test(
                    y_true_scored, y_base_fam_scored, y_cand_scored, h=FORECAST_HORIZON_WEEKS, loss="mae"
                )
                dm_base_stat = float(dm_base["hln_dm_stat"])
                dm_base_p = float(dm_base["p_value"])
                sig_base = bool(dm_base["significant_alpha_05"])
                meets_so3 = bool(sig_base and pct_red_base >= 5.0)

            summary_rows.append({
                "model_family": family,
                "variant": variant,
                "n_features": len(feature_cols),
                "best_config_idx": bcfg["config_idx"],
                "best_hyperparams": bcfg["hyperparams_json"],
                "n_scored": m["n_scored"],
                "mae": round(float(m["mae"]), 6),
                "rmse": round(float(m["rmse"]), 6),
                "mape": round(float(m["mape"]), 6),
                "mase": round(float(m["mase"]), 6),
                "pct_mae_reduction_vs_naive": round(float(m["pct_mae_reduction_vs_naive"]), 6),
                "hln_dm_stat_vs_naive": round(float(dm_naive["hln_dm_stat"]), 6),
                "hln_dm_p_value_vs_naive": round(float(dm_naive["p_value"]), 6),
                "sig_vs_naive_05": bool(dm_naive["significant_alpha_05"]),
                "pct_mae_reduction_vs_base": round(pct_red_base, 6),
                "hln_dm_stat_vs_base": round(dm_base_stat, 6),
                "hln_dm_p_value_vs_base": round(dm_base_p, 6),
                "sig_vs_base_05": sig_base,
                "meets_so3_5pct_and_dm05": meets_so3,
                "seed_mae_mean": round(seed_mae_mean, 6),
                "seed_mae_std": round(seed_mae_std, 6),
                "seed_rmse_mean": round(seed_rmse_mean, 6),
                "seed_rmse_std": round(seed_rmse_std, 6),
                "cv_fold_mae_mean": bcfg["cv_mae_mean"],
                "cv_fold_mae_std": bcfg["cv_mae_std"],
                "test_block_mae_mean": round(blk_mean, 6),
                "test_block_mae_std": round(blk_std, 6),
            })
            print(
                f"  {family:18s} | {variant:15s} | MAE={m['mae']:.4f} | "
                f"vsNaive={m['pct_mae_reduction_vs_naive']:+6.2f}% (p={dm_naive['p_value']:.4f}) | "
                f"vsBase={pct_red_base:+6.2f}% (p={dm_base_p:.4f})"
            )

    summary_df = pd.DataFrame(summary_rows)
    seed_df = pd.DataFrame(seed_metric_rows)

    print("Step 3/3: Exporting tables, audit JSON, and 300 DPI SO2/SO3 figures...")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    summary_df.to_csv(ABLATION_SUMMARY_PATH, index=False)
    tuning_df.to_csv(HYPERPARAM_TUNING_PATH, index=False)
    test_meta.to_csv(TEST_PREDICTIONS_PATH, index=False)
    seed_df.to_csv(SEED_METRICS_PATH, index=False)

    _plot_ablation_mae_comparison(summary_df, naive_mae, FIG_ABLATION_MAE_PATH)
    _plot_forecast_trajectories(test_meta, summary_df, FIG_FORECAST_TRAJ_PATH)

    model_only = summary_df.loc[summary_df["model_family"].isin(MODEL_FAMILIES)]
    best_overall = model_only.sort_values("mae").iloc[0]
    best_base = model_only.loc[model_only["variant"] == "Base"].sort_values("mae").iloc[0]
    so3_winners = model_only.loc[model_only["meets_so3_5pct_and_dm05"]].to_dict(orient="records")

    audit = {
        "n_models_evaluated": int(len(model_only)),
        "n_baselines": 2,
        "n_tuning_configs_evaluated": int(len(tuning_df)),
        "n_scored_test_origins": int(scored_mask.sum()),
        "mase_denominator_php_kg": round(mase_denom, 6),
        "naive_persistence_mae": round(naive_mae, 6),
        "seasonal_naive_52w_mae": round(float(seasonal_metrics["mae"]), 6),
        "best_price_only_base_model": {
            "model_family": str(best_base["model_family"]),
            "variant": str(best_base["variant"]),
            "mae": float(best_base["mae"]),
            "rmse": float(best_base["rmse"]),
            "pct_mae_reduction_vs_naive": float(best_base["pct_mae_reduction_vs_naive"]),
            "hln_dm_p_value_vs_naive": float(best_base["hln_dm_p_value_vs_naive"]),
        },
        "best_overall_model": {
            "model_family": str(best_overall["model_family"]),
            "variant": str(best_overall["variant"]),
            "mae": float(best_overall["mae"]),
            "rmse": float(best_overall["rmse"]),
            "mape": float(best_overall["mape"]),
            "mase": float(best_overall["mase"]),
            "pct_mae_reduction_vs_naive": float(best_overall["pct_mae_reduction_vs_naive"]),
            "hln_dm_p_value_vs_naive": float(best_overall["hln_dm_p_value_vs_naive"]),
            "pct_mae_reduction_vs_base": float(best_overall["pct_mae_reduction_vs_base"]),
            "hln_dm_p_value_vs_base": float(best_overall["hln_dm_p_value_vs_base"]),
            "best_hyperparams": str(best_overall["best_hyperparams"]),
        },
        "so3_shock_variants_meeting_5pct_and_dm05": [
            {
                "model_family": r["model_family"],
                "variant": r["variant"],
                "pct_mae_reduction_vs_base": r["pct_mae_reduction_vs_base"],
                "hln_dm_p_value_vs_base": r["hln_dm_p_value_vs_base"],
            }
            for r in so3_winners
        ],
        "selected_hyperparams_per_model": {
            f"{fam}__{var}": best_configs[(fam, var)]["params"]
            for fam in MODEL_FAMILIES
            for var in VARIANT_ORDER
        },
    }
    ABLATION_AUDIT_JSON_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return summary_df, tuning_df, test_meta, seed_df, audit


def _plot_ablation_mae_comparison(summary_df: pd.DataFrame, naive_mae: float, out_path: Path) -> None:
    """Plot 5-variant MAE comparison across all 3 model families vs. 4-week Naive Persistence."""
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=300)

    x = np.arange(len(VARIANT_ORDER))
    width = 0.25
    colors = {
        "arimax_fourier": "#1f4e79",
        "random_forest": "#2e8b57",
        "gradient_boosting": "#d95f02",
    }

    for i, fam in enumerate(MODEL_FAMILIES):
        sub = summary_df.loc[summary_df["model_family"] == fam].set_index("variant").loc[list(VARIANT_ORDER)]
        maes = sub["mae"].to_numpy()
        seed_stds = sub["seed_mae_std"].to_numpy()
        offset = (i - 1) * width
        bars = ax.bar(
            x + offset,
            maes,
            width=width * 0.92,
            color=colors[fam],
            alpha=0.90,
            label=FAMILY_LABELS[fam],
            yerr=seed_stds if np.any(seed_stds > 0) else None,
            capsize=3,
            error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
        )
        for bar, val, sig_n, so3_ok in zip(
            bars,
            maes,
            sub["sig_vs_naive_05"].tolist(),
            sub["meets_so3_5pct_and_dm05"].tolist(),
        ):
            marker = "**" if so3_ok else ("*" if sig_n else "")
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val - 0.042,
                f"{val:.3f}{marker}",
                ha="center",
                va="top",
                fontsize=7.6,
                fontweight="bold",
                color="#ffffff",
            )

    ax.axhline(
        naive_mae,
        color="#b22222",
        linestyle="--",
        linewidth=1.6,
        label=f"4-Week Naive Persistence (MAE = {naive_mae:.3f} PHP/kg)",
        zorder=4,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(list(VARIANT_ORDER), fontsize=9.5)
    ax.set_ylabel("Out-of-Sample MAE (PHP/kg, n = 59 scored weeks)")
    ax.set_title(
        "SO2 & SO3: 4-Week-Ahead Rice Price Forecast MAE Across 5-Variant Shock Ablation Ladder",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ymax = max(float(summary_df.loc[summary_df["model_family"].isin(MODEL_FAMILIES), "mae"].max()), naive_mae)
    ax.set_ylim(0, ymax * 1.24)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, fontsize=8.8, ncol=2)
    fig.text(
        0.015,
        0.012,
        "Note: Error bars show SD across 5 fixed seeds (42, 102, 202, 302, 402).\n"
        "* = beats Naive Persistence (one-sided HLN-DM p < 0.05); ** = beats same-family Base (>=5.0% MAE reduction & HLN-DM p < 0.05).",
        fontsize=7.8,
        color="#444444",
    )
    fig.tight_layout(rect=[0, 0.055, 1, 1])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_forecast_trajectories(
    test_meta: pd.DataFrame,
    summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot actual vs. 4-week-ahead predicted prices over the 60-origin common test window."""
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(11.2, 5.2), dpi=300)

    dates = pd.to_datetime(test_meta["target_week_date"])
    ax.plot(dates, test_meta["y_target"], color="#111111", linewidth=2.2, label="Actual DA Retail Price (PHP/kg)", zorder=5)
    ax.plot(
        dates,
        test_meta["naive_persistence_pred_level"],
        color="#b22222",
        linestyle="--",
        linewidth=1.3,
        alpha=0.85,
        label="4-Week Naive Persistence",
        zorder=3,
    )

    colors = {
        "arimax_fourier": "#1f4e79",
        "random_forest": "#2e8b57",
        "gradient_boosting": "#d95f02",
    }
    for fam in MODEL_FAMILIES:
        best_row = summary_df.loc[summary_df["model_family"] == fam].sort_values("mae").iloc[0]
        var = str(best_row["variant"])
        slug = f"{fam}__{var.lower().replace('+', '_')}_pred_level"
        ax.plot(
            dates,
            test_meta[slug],
            color=colors[fam],
            linewidth=1.55,
            alpha=0.9,
            label=f"Best {FAMILY_LABELS[fam]} ({var}, MAE={best_row['mae']:.3f})",
            zorder=4,
        )

    # Highlight typhoon-affected test origins (lag 1-4) and the single excluded imputed target week
    ty_mask = test_meta["typhoon_affected_lag1_4"].astype(int) == 1
    for dt in dates[ty_mask]:
        ax.axvspan(dt - pd.Timedelta(days=3), dt + pd.Timedelta(days=3), color="#5b9bd5", alpha=0.10, zorder=1)
    imp_dates = dates[test_meta["is_target_imputed"].astype(int) == 1]
    for dt in imp_dates:
        ax.axvline(dt, color="#888888", linestyle=":", linewidth=1.1, zorder=2)

    # Legend proxy for typhoon shading
    ax.fill_between([], [], [], color="#5b9bd5", alpha=0.22, label="Typhoon-Affected Origin (Lag 1-4, n=25)")

    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.set_ylabel("Local Well-Milled Rice Price (PHP/kg)")
    ax.set_xlabel("Target Week Date (h = 4 Weeks Ahead)")
    ax.set_title(
        "Out-of-Sample 4-Week-Ahead Forecasts vs. Actual Metro Manila Retail Price (Oct 2025 – Nov 2026)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, fontsize=8.4, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 5-variant ablation ladder (Issue #8)")
    parser.add_argument("--run", action="store_true", help="Run full ablation ladder and export outputs")
    parser.add_argument("--replot-only", action="store_true", help="Re-render SO2/SO3 figures from saved CSVs")
    args = parser.parse_args()
    if args.replot_only:
        summary_df = pd.read_csv(ABLATION_SUMMARY_PATH)
        test_meta = pd.read_csv(TEST_PREDICTIONS_PATH)
        naive_mae = float(summary_df.loc[summary_df["model_family"] == "naive_persistence", "mae"].iloc[0])
        _plot_ablation_mae_comparison(summary_df, naive_mae, FIG_ABLATION_MAE_PATH)
        _plot_forecast_trajectories(test_meta, summary_df, FIG_FORECAST_TRAJ_PATH)
        print("Re-rendered SO2/SO3 figures cleanly.")
    elif args.run or True:
        run_ablation_ladder()


if __name__ == "__main__":
    main()
