"""Phase 2-3 (Owner: Lester) — Expanding-window walk-forward harness & naive baselines.

Contract:
- Enforce overlapping-target training embargo via `src.utils.leakage.is_training_origin_allowed`
  (only training origins `s <= eval_origin - 4 weeks` enter the training set).
- Evaluate 4-week Naive Persistence (`y_hat_{t+3} = y_{t-1}`) and 52-week Seasonal Naive
  (`y_hat_{t+3} = y_{t-49}`) across the 60-origin common test window (2025-09-15 to
  2026-11-02), excluding imputed target weeks from scoring (n=59 scored origins).
- Compute MAE, RMSE, MAPE, MASE, % MAE reduction vs. Naive Persistence, and one-sided
  Harvey-Leybourne-Newbold Diebold-Mariano (HLN-DM) tests (alpha=0.05).
- Lock equal 12-configuration hyperparameter budgets and random seeds for Phase 3 ablation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.leakage import (
    EXPECTED_CANDIDATE_ORIGINS,
    EXPECTED_TEST_ORIGINS,
    EXPECTED_TRAIN_ORIGINS,
    FIRST_ORIGIN,
    INITIAL_TRAIN_END_ORIGIN,
    LAST_ORIGIN,
    TEST_START_ORIGIN,
    generate_monday_grid,
    is_training_origin_allowed,
    last_finalized_week,
    target_week_for_origin,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DA_RICE_CSV_PATH = REPO_ROOT / "data" / "processed" / "da_rice_weekly.csv"
TABLES_DIR = REPO_ROOT / "outputs" / "tables"

BASELINES_CSV_PATH = TABLES_DIR / "phase2_naive_baselines.csv"
PREDICTIONS_CSV_PATH = TABLES_DIR / "phase2_naive_predictions.csv"
CONFIG_JSON_PATH = TABLES_DIR / "phase2_walk_forward_config.json"

# Locked Phase 2/3 evaluation protocol & hyperparameter search budgets
RANDOM_SEEDS: tuple[int, ...] = (42, 102, 202, 302, 402)
EMBARGO_WEEKS: int = 4
FORECAST_HORIZON_WEEKS: int = 4
SEASONAL_LAG_WEEKS: int = 52
INNER_CV_SPLITS: int = 3
INNER_CV_VAL_SIZE: int = 12

ABLATION_VARIANTS: dict[str, tuple[str, ...]] = {
    "Base": (
        "delta_y_lag1",
        "delta_y_lag2",
        "delta_y_lag3",
        "delta_y_lag4",
        "fourier_sin_1",
        "fourier_cos_1",
    ),
    "Base+Typhoon": (
        "delta_y_lag1",
        "delta_y_lag2",
        "delta_y_lag3",
        "delta_y_lag4",
        "fourier_sin_1",
        "fourier_cos_1",
        "typhoon_score_lag1",
        "typhoon_score_lag2",
        "typhoon_score_lag3",
        "typhoon_score_lag4",
    ),
    "Base+Diesel": (
        "delta_y_lag1",
        "delta_y_lag2",
        "delta_y_lag3",
        "delta_y_lag4",
        "fourier_sin_1",
        "fourier_cos_1",
        "delta_diesel_lag1",
        "delta_diesel_lag2",
        "delta_diesel_lag3",
        "delta_diesel_lag4",
    ),
    "Base+ImportCost": (
        "delta_y_lag1",
        "delta_y_lag2",
        "delta_y_lag3",
        "delta_y_lag4",
        "fourier_sin_1",
        "fourier_cos_1",
        "delta_import_cost_lag1",
        "delta_import_cost_lag2",
        "delta_import_cost_lag3",
        "delta_import_cost_lag4",
    ),
    "Base+AllShocks": (
        "delta_y_lag1",
        "delta_y_lag2",
        "delta_y_lag3",
        "delta_y_lag4",
        "fourier_sin_1",
        "fourier_cos_1",
        "typhoon_score_lag1",
        "typhoon_score_lag2",
        "typhoon_score_lag3",
        "typhoon_score_lag4",
        "delta_diesel_lag1",
        "delta_diesel_lag2",
        "delta_diesel_lag3",
        "delta_diesel_lag4",
        "delta_import_cost_lag1",
        "delta_import_cost_lag2",
        "delta_import_cost_lag3",
        "delta_import_cost_lag4",
    ),
}

# Equal 12-configuration hyperparameter budget across all 3 model families
HYPERPARAM_GRIDS: dict[str, list[dict[str, Any]]] = {
    "arimax_fourier": [
        *[{"order": [p, 0, q]} for p in (0, 1, 2, 3) for q in (0, 1)],
        *[{"order": [p, 1, q]} for p in (0, 1) for q in (0, 1)],
    ],
    "random_forest": [
        {
            "n_estimators": 300,
            "max_depth": depth,
            "min_samples_leaf": leaf,
            "max_features": mf,
        }
        for depth in (3, 5, None)
        for leaf in (2, 5)
        for mf in ("sqrt", 0.7)
    ],
    "gradient_boosting": [
        {
            "n_estimators": n_est,
            "learning_rate": lr,
            "max_depth": depth,
            "min_samples_leaf": 5,
            "subsample": 0.8,
        }
        for n_est in (50, 100)
        for lr in (0.03, 0.1)
        for depth in (2, 3, 4)
    ],
}


def _to_date(value: date | pd.Timestamp | str) -> date:
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def get_allowed_train_origins(
    candidate_origins: Sequence[date],
    eval_origin: date,
) -> list[date]:
    """Return training origins allowed under the overlapping-target embargo (s <= t - 4w)."""
    allowed = [s for s in candidate_origins if is_training_origin_allowed(s, eval_origin)]
    if not all(target_week_for_origin(s) < eval_origin for s in allowed):
        raise AssertionError(f"Embargo violation detected at eval_origin={eval_origin.isoformat()}")
    return allowed


def iter_walk_forward_origins(
    df: pd.DataFrame,
    eval_origins: Sequence[date] | None = None,
    exclude_imputed_train_targets: bool = True,
) -> Iterator[tuple[date, pd.DataFrame, pd.Series]]:
    """Yield (eval_origin, embargoed_train_df, eval_row) across expanding walk-forward origins."""
    work = df.copy()
    work["_origin_dt"] = work["origin_date"].map(_to_date)
    work = work.sort_values("_origin_dt").reset_index(drop=True)

    if eval_origins is None:
        eval_list = generate_monday_grid(TEST_START_ORIGIN, LAST_ORIGIN)
    else:
        eval_list = [_to_date(x) for x in eval_origins]

    all_origins = work["_origin_dt"].tolist()
    for eval_dt in eval_list:
        allowed_set = set(get_allowed_train_origins(all_origins, eval_dt))
        train_mask = work["_origin_dt"].isin(allowed_set)
        if exclude_imputed_train_targets and "is_target_imputed" in work.columns:
            train_mask &= work["is_target_imputed"].astype(int) == 0

        train_df = work.loc[train_mask].drop(columns=["_origin_dt"]).reset_index(drop=True)
        eval_matches = work.loc[work["_origin_dt"] == eval_dt].drop(columns=["_origin_dt"])
        if len(eval_matches) != 1:
            raise ValueError(f"Expected exactly 1 row for eval_origin={eval_dt.isoformat()}, got {len(eval_matches)}")
        if len(train_df) == 0:
            raise ValueError(f"Empty training set at eval_origin={eval_dt.isoformat()}")
        yield eval_dt, train_df, eval_matches.iloc[0]


def iter_inner_expanding_cv(
    train_df: pd.DataFrame,
    n_splits: int = INNER_CV_SPLITS,
    val_size: int = INNER_CV_VAL_SIZE,
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Yield expanding inner-CV (inner_train_df, inner_val_df) folds with strict embargo."""
    work = train_df.copy()
    work["_origin_dt"] = work["origin_date"].map(_to_date)
    work = work.sort_values("_origin_dt").reset_index(drop=True)

    n_rows = len(work)
    if n_rows <= n_splits * val_size + EMBARGO_WEEKS:
        raise ValueError(f"Insufficient training rows ({n_rows}) for {n_splits}x{val_size} inner CV")

    for split_idx in range(n_splits):
        val_end_pos = n_rows - (n_splits - 1 - split_idx) * val_size
        val_start_pos = val_end_pos - val_size
        val_df = work.iloc[val_start_pos:val_end_pos].drop(columns=["_origin_dt"]).reset_index(drop=True)
        val_start_dt = work.iloc[val_start_pos]["_origin_dt"]

        inner_mask = work["_origin_dt"].map(lambda s: is_training_origin_allowed(s, val_start_dt))
        inner_train_df = work.loc[inner_mask].drop(columns=["_origin_dt"]).reset_index(drop=True)
        if len(inner_train_df) == 0:
            raise ValueError(f"Empty inner training fold at val_start={val_start_dt.isoformat()}")
        yield inner_train_df, val_df


def compute_mase_denominator(origin_df: pd.DataFrame) -> float:
    """Compute in-sample 4-week persistence MAE across non-imputed initial training origins."""
    work = origin_df.copy()
    work["_origin_dt"] = work["origin_date"].map(_to_date)
    mask = (work["_origin_dt"] >= FIRST_ORIGIN) & (work["_origin_dt"] <= INITIAL_TRAIN_END_ORIGIN)
    if "is_target_imputed" in work.columns:
        mask &= work["is_target_imputed"].astype(int) == 0
    sub = work.loc[mask]
    if sub.empty:
        raise ValueError("Cannot compute MASE denominator on empty initial training subset")
    denom = float(np.mean(np.abs(sub["delta_y_target"].astype(float).to_numpy())))
    if not math.isfinite(denom) or denom <= 0.0:
        raise ValueError(f"Invalid MASE denominator: {denom}")
    return denom


def evaluate_forecasts(
    y_true_level: Sequence[float] | np.ndarray,
    y_pred_level: Sequence[float] | np.ndarray,
    mase_denom: float,
    naive_mae: float | None = None,
) -> dict[str, float | int]:
    """Compute MAE, RMSE, MAPE (%), MASE, and % MAE reduction vs. Naive Persistence."""
    yt = np.asarray(y_true_level, dtype=float)
    yp = np.asarray(y_pred_level, dtype=float)
    if yt.shape != yp.shape or yt.ndim != 1 or yt.size == 0:
        raise ValueError("y_true_level and y_pred_level must be non-empty 1D arrays of equal length")
    if np.any(yt == 0.0):
        raise ValueError("y_true_level contains zero; MAPE undefined")

    errors = yt - yp
    abs_errors = np.abs(errors)
    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mape = float(np.mean(abs_errors / np.abs(yt)) * 100.0)
    mase = float(mae / mase_denom)
    pct_red = 0.0 if naive_mae is None else float(((naive_mae - mae) / naive_mae) * 100.0)

    return {
        "n_scored": int(yt.size),
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "mase": mase,
        "pct_mae_reduction_vs_naive": pct_red,
    }


def hln_dm_test(
    y_true: Sequence[float] | np.ndarray,
    y_pred_benchmark: Sequence[float] | np.ndarray,
    y_pred_candidate: Sequence[float] | np.ndarray,
    h: int = FORECAST_HORIZON_WEEKS,
    loss: str = "mae",
) -> dict[str, float | int | bool]:
    """One-sided Harvey-Leybourne-Newbold (1997) modified Diebold-Mariano test.

    Tests H1: E[L(e_benchmark) - L(e_candidate)] > 0 (candidate has strictly lower loss).
    Uses Bartlett (Newey-West) weights up to lag h - 1 for guaranteed PSD variance.
    """
    yt = np.asarray(y_true, dtype=float)
    yb = np.asarray(y_pred_benchmark, dtype=float)
    yc = np.asarray(y_pred_candidate, dtype=float)
    if not (yt.shape == yb.shape == yc.shape) or yt.ndim != 1 or yt.size < 3:
        raise ValueError("Forecast arrays must be 1D with identical length >= 3")

    eb = yt - yb
    ec = yt - yc
    if loss == "mae":
        d = np.abs(eb) - np.abs(ec)
    elif loss == "mse":
        d = (eb ** 2) - (ec ** 2)
    else:
        raise ValueError(f"Unsupported loss={loss!r}; expected 'mae' or 'mse'")

    n = int(d.size)
    d_bar = float(np.mean(d))
    centered = d - d_bar

    gamma0 = float(np.dot(centered, centered) / n)
    var_lr = gamma0
    max_lag = min(h - 1, n - 1)
    for k in range(1, max_lag + 1):
        weight = 1.0 - (k / h)
        gamma_k = float(np.dot(centered[k:], centered[:-k]) / n)
        var_lr += 2.0 * weight * gamma_k

    if not math.isfinite(var_lr) or var_lr <= 1e-15:
        return {
            "n": n,
            "horizon": h,
            "mean_loss_diff": d_bar,
            "dm_stat": 0.0,
            "hln_dm_stat": 0.0,
            "p_value": 1.0,
            "significant_alpha_05": False,
        }

    dm_stat = d_bar / math.sqrt(var_lr / n)
    hln_num = n + 1 - 2 * h + (h * (h - 1)) / n
    if hln_num <= 0:
        raise ValueError(f"Invalid HLN finite-sample correction for n={n}, h={h}")
    hln_dm_stat = dm_stat * math.sqrt(hln_num / n)
    p_value = float(stats.t.sf(hln_dm_stat, df=n - 1))

    return {
        "n": n,
        "horizon": h,
        "mean_loss_diff": d_bar,
        "dm_stat": float(dm_stat),
        "hln_dm_stat": float(hln_dm_stat),
        "p_value": p_value,
        "significant_alpha_05": bool(p_value < 0.05),
    }


def build_origin_target_frame(rice_csv_path: Path = DA_RICE_CSV_PATH) -> pd.DataFrame:
    """Construct the 164-origin target frame directly from `da_rice_weekly.csv`."""
    df = pd.read_csv(rice_csv_path, parse_dates=["week_start_date"])
    df["week_dt"] = df["week_start_date"].dt.date
    df["is_imputed"] = (
        (df["rice_daily_imputed_flag"].astype(int) == 1)
        | (df["rice_ffill_flag"].astype(int) == 1)
    ).astype(int)
    by_week = df.set_index("week_dt")

    origins = generate_monday_grid(FIRST_ORIGIN, LAST_ORIGIN)
    if len(origins) != EXPECTED_CANDIDATE_ORIGINS:
        raise RuntimeError(f"Expected {EXPECTED_CANDIDATE_ORIGINS} origins, got {len(origins)}")

    rows: list[dict[str, Any]] = []
    for orig in origins:
        last_fin = last_finalized_week(orig)
        target_wk = target_week_for_origin(orig)
        seasonal_wk = orig - timedelta(weeks=49)  # Same calendar week 52 weeks before target_wk

        if last_fin >= orig:
            raise AssertionError(f"Leakage: last_finalized_week {last_fin} >= origin {orig}")
        if seasonal_wk >= orig and orig >= TEST_START_ORIGIN:
            raise AssertionError(f"Leakage: seasonal_lag_week {seasonal_wk} >= origin {orig}")

        y_t_minus_1 = float(by_week.loc[last_fin, "local_rice_php_kg"])
        y_target = float(by_week.loc[target_wk, "local_rice_php_kg"])
        is_target_imputed = int(by_week.loc[target_wk, "is_imputed"])

        if seasonal_wk in by_week.index:
            y_t_minus_49: float | None = float(by_week.loc[seasonal_wk, "local_rice_php_kg"])
            seasonal_imputed = int(by_week.loc[seasonal_wk, "is_imputed"])
        else:
            y_t_minus_49 = None
            seasonal_imputed = 0

        split = "train_initial" if orig <= INITIAL_TRAIN_END_ORIGIN else "test_60"
        rows.append(
            {
                "origin_date": orig.isoformat(),
                "last_finalized_week": last_fin.isoformat(),
                "target_week_date": target_wk.isoformat(),
                "seasonal_lag_week": seasonal_wk.isoformat(),
                "y_t_minus_1": y_t_minus_1,
                "y_target": y_target,
                "y_t_minus_49": y_t_minus_49,
                "seasonal_lag_imputed": seasonal_imputed,
                "delta_y_target": round(y_target - y_t_minus_1, 6),
                "is_target_imputed": is_target_imputed,
                "split": split,
            }
        )

    out = pd.DataFrame(rows)
    n_train = int((out["split"] == "train_initial").sum())
    n_test = int((out["split"] == "test_60").sum())
    if n_train != EXPECTED_TRAIN_ORIGINS or n_test != EXPECTED_TEST_ORIGINS:
        raise RuntimeError(f"Unexpected split counts: train={n_train}, test={n_test}")
    return out


def run_phase2_baselines(rice_csv_path: Path = DA_RICE_CSV_PATH) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Evaluate 4-week Naive Persistence and 52-week Seasonal Naive across the 60 test origins."""
    origin_df = build_origin_target_frame(rice_csv_path)
    mase_denom = compute_mase_denominator(origin_df)

    test_df = origin_df.loc[origin_df["split"] == "test_60"].copy().reset_index(drop=True)
    if test_df["y_t_minus_49"].isna().any():
        raise RuntimeError("Missing 52-week seasonal lag value inside common test_60 window")
    if int(test_df["seasonal_lag_imputed"].sum()) != 0:
        raise RuntimeError("Unexpected imputed observation in seasonal lag window for test_60")

    # Verify walk-forward embargo harness returns valid non-empty training splits for all 60 origins
    wf_train_counts: list[int] = []
    for eval_dt, train_df, _ in iter_walk_forward_origins(origin_df, exclude_imputed_train_targets=True):
        max_train_target = max(target_week_for_origin(_to_date(x)) for x in train_df["origin_date"])
        if max_train_target >= eval_dt:
            raise AssertionError(f"Embargo failed at {eval_dt}: max_train_target={max_train_target}")
        wf_train_counts.append(len(train_df))

    test_df["naive_persistence_pred_delta"] = 0.0
    test_df["naive_persistence_pred_level"] = test_df["y_t_minus_1"]
    test_df["seasonal_naive_52w_pred_level"] = test_df["y_t_minus_49"].astype(float)
    test_df["seasonal_naive_52w_pred_delta"] = (
        test_df["seasonal_naive_52w_pred_level"] - test_df["y_t_minus_1"]
    ).round(6)

    scored = test_df.loc[test_df["is_target_imputed"] == 0].reset_index(drop=True)
    y_true = scored["y_target"].to_numpy()
    y_naive = scored["naive_persistence_pred_level"].to_numpy()
    y_seasonal = scored["seasonal_naive_52w_pred_level"].to_numpy()

    naive_metrics = evaluate_forecasts(y_true, y_naive, mase_denom=mase_denom, naive_mae=None)
    naive_mae = float(naive_metrics["mae"])
    seasonal_metrics = evaluate_forecasts(y_true, y_seasonal, mase_denom=mase_denom, naive_mae=naive_mae)

    dm_naive_self = hln_dm_test(y_true, y_naive, y_naive, h=FORECAST_HORIZON_WEEKS, loss="mae")
    dm_seasonal_vs_naive = hln_dm_test(y_true, y_naive, y_seasonal, h=FORECAST_HORIZON_WEEKS, loss="mae")

    baseline_rows = [
        {
            "model_name": "naive_persistence",
            "definition": "4-week persistence: y_hat(t+3) = y(t-1), delta_hat(t) = 0",
            "n_test_origins": len(test_df),
            "n_scored": naive_metrics["n_scored"],
            "mae": round(float(naive_metrics["mae"]), 6),
            "rmse": round(float(naive_metrics["rmse"]), 6),
            "mape": round(float(naive_metrics["mape"]), 6),
            "mase": round(float(naive_metrics["mase"]), 6),
            "pct_mae_reduction_vs_naive": 0.0,
            "hln_dm_stat_vs_naive": round(float(dm_naive_self["hln_dm_stat"]), 6),
            "hln_dm_p_value_vs_naive": round(float(dm_naive_self["p_value"]), 6),
            "significant_alpha_05": bool(dm_naive_self["significant_alpha_05"]),
        },
        {
            "model_name": "seasonal_naive_52w",
            "definition": "52-week seasonal naive: y_hat(t+3) = y(t-49)",
            "n_test_origins": len(test_df),
            "n_scored": seasonal_metrics["n_scored"],
            "mae": round(float(seasonal_metrics["mae"]), 6),
            "rmse": round(float(seasonal_metrics["rmse"]), 6),
            "mape": round(float(seasonal_metrics["mape"]), 6),
            "mase": round(float(seasonal_metrics["mase"]), 6),
            "pct_mae_reduction_vs_naive": round(float(seasonal_metrics["pct_mae_reduction_vs_naive"]), 6),
            "hln_dm_stat_vs_naive": round(float(dm_seasonal_vs_naive["hln_dm_stat"]), 6),
            "hln_dm_p_value_vs_naive": round(float(dm_seasonal_vs_naive["p_value"]), 6),
            "significant_alpha_05": bool(dm_seasonal_vs_naive["significant_alpha_05"]),
        },
    ]
    baselines_df = pd.DataFrame(baseline_rows)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    baselines_df.to_csv(BASELINES_CSV_PATH, index=False)

    pred_cols = [
        "origin_date",
        "last_finalized_week",
        "target_week_date",
        "seasonal_lag_week",
        "y_t_minus_1",
        "y_target",
        "delta_y_target",
        "is_target_imputed",
        "naive_persistence_pred_delta",
        "naive_persistence_pred_level",
        "seasonal_naive_52w_pred_delta",
        "seasonal_naive_52w_pred_level",
    ]
    preds_out = test_df[pred_cols].copy()
    preds_out.to_csv(PREDICTIONS_CSV_PATH, index=False)

    config_payload = {
        "forecast_horizon_weeks": FORECAST_HORIZON_WEEKS,
        "embargo_weeks": EMBARGO_WEEKS,
        "seasonal_lag_weeks": SEASONAL_LAG_WEEKS,
        "first_origin": FIRST_ORIGIN.isoformat(),
        "initial_train_end_origin": INITIAL_TRAIN_END_ORIGIN.isoformat(),
        "test_start_origin": TEST_START_ORIGIN.isoformat(),
        "last_origin": LAST_ORIGIN.isoformat(),
        "n_candidate_origins": len(origin_df),
        "n_initial_train_origins": EXPECTED_TRAIN_ORIGINS,
        "n_initial_train_non_imputed": int(
            ((origin_df["split"] == "train_initial") & (origin_df["is_target_imputed"] == 0)).sum()
        ),
        "n_test_origins": len(test_df),
        "n_scored_test_origins": int(len(scored)),
        "excluded_imputed_test_origins": test_df.loc[test_df["is_target_imputed"] == 1, "origin_date"].tolist(),
        "walk_forward_non_imputed_train_rows_min": min(wf_train_counts),
        "walk_forward_non_imputed_train_rows_max": max(wf_train_counts),
        "mase_denominator_php_kg": round(mase_denom, 6),
        "random_seeds": list(RANDOM_SEEDS),
        "inner_cv_splits": INNER_CV_SPLITS,
        "inner_cv_val_size": INNER_CV_VAL_SIZE,
        "ablation_variants": {k: list(v) for k, v in ABLATION_VARIANTS.items()},
        "hyperparam_budget_per_family": {k: len(v) for k, v in HYPERPARAM_GRIDS.items()},
        "hyperparam_grids": HYPERPARAM_GRIDS,
    }
    CONFIG_JSON_PATH.write_text(json.dumps(config_payload, indent=2) + "\n", encoding="utf-8")
    return baselines_df, preds_out, config_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 walk-forward harness and naive baselines.")
    parser.add_argument("--rice-csv", type=Path, default=DA_RICE_CSV_PATH, help="Path to da_rice_weekly.csv")
    args = parser.parse_args()

    baselines_df, _, cfg = run_phase2_baselines(args.rice_csv)
    print(
        f"Phase 2 Walk-Forward Harness: {cfg['n_test_origins']} test origins "
        f"({cfg['n_scored_test_origins']} scored; excluded={cfg['excluded_imputed_test_origins']}), "
        f"MASE denom={cfg['mase_denominator_php_kg']:.4f} PHP/kg"
    )
    print(baselines_df[["model_name", "n_scored", "mae", "rmse", "mape", "mase", "pct_mae_reduction_vs_naive", "hln_dm_p_value_vs_naive"]].to_string(index=False))


if __name__ == "__main__":
    main()
