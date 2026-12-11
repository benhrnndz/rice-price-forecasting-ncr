"""Phase 2 (Owner: Harold) — Master weekly dataset & zero-leakage feature store builder.

Merges the 4 validated Phase 1 datasets on W-MON `week_start_date`:
- data/processed/da_rice_weekly.csv          (171 weeks: 2023-08-21..2026-11-23)
- data/processed/doe_diesel_weekly.csv       (175 weeks: 2023-07-24..2026-11-23)
- data/processed/weekly_typhoon_features.csv (175 weeks: 2023-07-24..2026-11-23)
- data/processed/import_cost_weekly.csv      (175 weeks: 2023-07-24..2026-11-23)

Produces `data/processed/master_weekly_dataset.csv` with 164 candidate forecast origins
(2023-09-18..2026-11-02: 104 `train_initial` + 60 `test_60`), target `delta_y_target`,
imputation/subgroup metadata, and the exact 18 predictor columns locked in
`src.models.walk_forward.ABLATION_VARIANTS["Base+AllShocks"]`:
- Base (6): `delta_y_lag1..4`, `fourier_sin_1`, `fourier_cos_1`
- +Typhoon (4): `typhoon_score_lag1..4`
- +Diesel (4): `delta_diesel_lag1..4`
- +ImportCost (4): `delta_import_cost_lag1..4`

Strict zero-leakage protocol:
- At forecast origin Monday `t`, ONLY finalized observations from weeks `t-1..t-4`
  (and `t-5` for week-over-week differencing of `t-4`) enter predictor features.
- For the single earliest origin `2023-09-18`, week `t-5` (`2023-08-14`) precedes
  `RICE_START` (`2023-08-21`); `delta_y_lag4` uses a neutral 0.0 prior change
  (flagged via `delta_y_lag4_boundary_flag = 1`), preserving all 164 origins with
  zero NaNs and zero future leakage.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.walk_forward import (
    ABLATION_VARIANTS,
    build_origin_target_frame,
    iter_walk_forward_origins,
)
from src.utils.leakage import (
    EXOG_START,
    EXPECTED_CANDIDATE_ORIGINS,
    EXPECTED_EXOG_WEEKS,
    EXPECTED_TARGET_WEEKS,
    EXPECTED_TEST_ORIGINS,
    EXPECTED_TRAIN_ORIGINS,
    FIRST_ORIGIN,
    LAST_ORIGIN,
    RICE_START,
    STUDY_END_MONDAY,
    generate_monday_grid,
    last_finalized_week,
    target_week_for_origin,
    world_bank_available_month,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
TABLES_DIR = REPO_ROOT / "outputs" / "tables"

DA_RICE_PATH = PROCESSED_DIR / "da_rice_weekly.csv"
DOE_DIESEL_PATH = PROCESSED_DIR / "doe_diesel_weekly.csv"
TYPHOON_PATH = PROCESSED_DIR / "weekly_typhoon_features.csv"
IMPORT_COST_PATH = PROCESSED_DIR / "import_cost_weekly.csv"

MASTER_CSV_PATH = PROCESSED_DIR / "master_weekly_dataset.csv"
AUDIT_JSON_PATH = TABLES_DIR / "master_dataset_audit_summary.json"

ALL_18_FEATURES: tuple[str, ...] = ABLATION_VARIANTS["Base+AllShocks"]


def _load_weekly_indexed(path: Path, expected_rows: int, start: date, end: date) -> pd.DataFrame:
    df = pd.read_csv(path)
    if len(df) != expected_rows:
        raise ValueError(f"{path.name}: expected {expected_rows} rows, got {len(df)}")
    df["week_dt"] = df["week_start_date"].map(date.fromisoformat)
    df = df.sort_values("week_dt").reset_index(drop=True)
    expected_grid = generate_monday_grid(start, end)
    if df["week_dt"].tolist() != expected_grid:
        raise ValueError(f"{path.name}: week_start_date does not match exact W-MON grid {start}..{end}")
    return df.set_index("week_dt")


def build_master_dataset(
    rice_path: Path = DA_RICE_PATH,
    diesel_path: Path = DOE_DIESEL_PATH,
    typhoon_path: Path = TYPHOON_PATH,
    import_cost_path: Path = IMPORT_COST_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the 164-origin zero-leakage master dataset and audit summary."""
    rice_df = _load_weekly_indexed(rice_path, EXPECTED_TARGET_WEEKS, RICE_START, STUDY_END_MONDAY)
    diesel_df = _load_weekly_indexed(diesel_path, EXPECTED_EXOG_WEEKS, EXOG_START, STUDY_END_MONDAY)
    typhoon_df = _load_weekly_indexed(typhoon_path, EXPECTED_EXOG_WEEKS, EXOG_START, STUDY_END_MONDAY)
    import_df = _load_weekly_indexed(import_cost_path, EXPECTED_EXOG_WEEKS, EXOG_START, STUDY_END_MONDAY)

    # Pre-compute week-over-week first differences on each raw weekly series
    rice_prices = rice_df["local_rice_php_kg"].astype(float)
    rice_diff1 = rice_prices.diff(1)

    diesel_prices = diesel_df["ncr_regular_diesel_price"].astype(float)
    diesel_diff1 = diesel_prices.diff(1)

    import_prices = import_df["import_cost_php_kg"].astype(float)
    import_diff1 = import_prices.diff(1)

    typhoon_scores = typhoon_df["typhoon_intensity_score"].astype(int)

    # Start from the exact canonical target & split frame locked in walk_forward.py
    base_origins = build_origin_target_frame(rice_path)
    if len(base_origins) != EXPECTED_CANDIDATE_ORIGINS:
        raise RuntimeError(f"Expected {EXPECTED_CANDIDATE_ORIGINS} origins, got {len(base_origins)}")

    feature_rows: list[dict[str, Any]] = []
    boundary_zero_origins: list[str] = []

    for _, brow in base_origins.iterrows():
        orig = date.fromisoformat(str(brow["origin_date"]))
        last_fin = last_finalized_week(orig)
        target_wk = target_week_for_origin(orig)

        # Strict calendar & zero-leakage guards
        if str(brow["last_finalized_week"]) != last_fin.isoformat():
            raise AssertionError(f"last_finalized_week mismatch at {orig}")
        if str(brow["target_week_date"]) != target_wk.isoformat():
            raise AssertionError(f"target_week_date mismatch at {orig}")

        # Verify Pink Sheet as-of monotonicity at lag 1 (newest exogenous week t-1)
        wb_avail_at_origin = world_bank_available_month(orig)
        wb_used_at_lag1 = tuple(int(x) for x in str(import_df.loc[last_fin, "wb_reference_month"]).split("-"))
        if wb_used_at_lag1 > wb_avail_at_origin:
            raise AssertionError(
                f"World Bank leakage at origin {orig}: lag1 uses {wb_used_at_lag1} > allowed {wb_avail_at_origin}"
            )

        rec: dict[str, Any] = dict(brow)

        # 1. Base rice lags (delta_y_lag1..4) — strictly weeks t-1..t-4 (< orig)
        boundary_flag = 0
        for lag in (1, 2, 3, 4):
            lag_wk = orig - timedelta(weeks=lag)
            if lag_wk >= orig:
                raise AssertionError(f"Rice lag leakage: {lag_wk} >= {orig}")
            val = rice_diff1.loc[lag_wk]
            if pd.isna(val):
                # Only valid for lag=4 at FIRST_ORIGIN (2023-09-18 -> lag_wk=2023-08-21, no 2023-08-14 rice PDF)
                if orig == FIRST_ORIGIN and lag == 4:
                    val = 0.0
                    boundary_flag = 1
                    boundary_zero_origins.append(orig.isoformat())
                else:
                    raise RuntimeError(f"Unexpected NaN in rice delta_y_lag{lag} at origin {orig}")
            rec[f"delta_y_lag{lag}"] = round(float(val), 6)

        # 2. First-order yearly Fourier seasonality at origin t (deterministic calendar date)
        week_of_year = orig.isocalendar().week
        angle = 2.0 * math.pi * week_of_year / 52.18
        rec["fourier_sin_1"] = round(math.sin(angle), 6)
        rec["fourier_cos_1"] = round(math.cos(angle), 6)

        # 3. Typhoon intensity score lags (0-3) — strictly weeks t-1..t-4
        typhoon_vals: list[int] = []
        for lag in (1, 2, 3, 4):
            lag_wk = orig - timedelta(weeks=lag)
            if lag_wk >= orig:
                raise AssertionError(f"Typhoon lag leakage: {lag_wk} >= {orig}")
            score = int(typhoon_scores.loc[lag_wk])
            typhoon_vals.append(score)
            rec[f"typhoon_score_lag{lag}"] = score

        # 4. Diesel week-over-week change lags (PHP/L) — strictly weeks t-1..t-4
        for lag in (1, 2, 3, 4):
            lag_wk = orig - timedelta(weeks=lag)
            if lag_wk >= orig:
                raise AssertionError(f"Diesel lag leakage: {lag_wk} >= {orig}")
            val = diesel_diff1.loc[lag_wk]
            if pd.isna(val):
                raise RuntimeError(f"Unexpected NaN in delta_diesel_lag{lag} at origin {orig}")
            rec[f"delta_diesel_lag{lag}"] = round(float(val), 6)

        # 5. Import-cost week-over-week change lags (PHP/kg) — strictly weeks t-1..t-4
        for lag in (1, 2, 3, 4):
            lag_wk = orig - timedelta(weeks=lag)
            if lag_wk >= orig:
                raise AssertionError(f"Import-cost lag leakage: {lag_wk} >= {orig}")
            val = import_diff1.loc[lag_wk]
            if pd.isna(val):
                raise RuntimeError(f"Unexpected NaN in delta_import_cost_lag{lag} at origin {orig}")
            rec[f"delta_import_cost_lag{lag}"] = round(float(val), 6)

        # Audit / subgroup metadata (not modeling features)
        rec["typhoon_affected_lag1_4"] = int(max(typhoon_vals) > 0)
        rec["delta_y_lag4_boundary_flag"] = boundary_flag
        feature_rows.append(rec)

    meta_cols = [
        "origin_date",
        "last_finalized_week",
        "target_week_date",
        "seasonal_lag_week",
        "y_t_minus_1",
        "y_target",
        "y_t_minus_49",
        "delta_y_target",
        "is_target_imputed",
        "seasonal_lag_imputed",
        "split",
        "typhoon_affected_lag1_4",
        "delta_y_lag4_boundary_flag",
    ]
    ordered_cols = meta_cols + list(ALL_18_FEATURES)
    master_df = pd.DataFrame(feature_rows)[ordered_cols]

    # Final automated integrity & zero-leakage assertions
    if len(master_df) != EXPECTED_CANDIDATE_ORIGINS:
        raise AssertionError(f"Row count mismatch: {len(master_df)} != {EXPECTED_CANDIDATE_ORIGINS}")
    if int((master_df["split"] == "train_initial").sum()) != EXPECTED_TRAIN_ORIGINS:
        raise AssertionError("train_initial count mismatch")
    if int((master_df["split"] == "test_60").sum()) != EXPECTED_TEST_ORIGINS:
        raise AssertionError("test_60 count mismatch")

    missing_in_features = int(master_df[list(ALL_18_FEATURES)].isna().sum().sum())
    if missing_in_features != 0:
        raise AssertionError(f"Found {missing_in_features} NaN values across the 18 predictor features")

    # Verify walk-forward embargo iterator runs cleanly across all 60 test origins
    wf_counts: list[int] = []
    for eval_dt, train_df, _ in iter_walk_forward_origins(master_df, exclude_imputed_train_targets=True):
        max_train_target = max(target_week_for_origin(date.fromisoformat(str(x))) for x in train_df["origin_date"])
        if max_train_target >= eval_dt:
            raise AssertionError(f"Walk-forward embargo breach at {eval_dt}: max_train_target={max_train_target}")
        if int(train_df[list(ALL_18_FEATURES)].isna().sum().sum()) != 0:
            raise AssertionError(f"NaN features inside training fold at {eval_dt}")
        wf_counts.append(len(train_df))

    test_df = master_df[master_df["split"] == "test_60"]
    test_scored = test_df[test_df["is_target_imputed"] == 0]
    train_df_init = master_df[master_df["split"] == "train_initial"]

    feature_stats = {
        col: {
            "mean": round(float(master_df[col].mean()), 4),
            "std": round(float(master_df[col].std(ddof=1)), 4),
            "min": round(float(master_df[col].min()), 4),
            "max": round(float(master_df[col].max()), 4),
        }
        for col in ALL_18_FEATURES
    }

    audit = {
        "n_candidate_origins": int(len(master_df)),
        "first_origin": str(master_df["origin_date"].iloc[0]),
        "last_origin": str(master_df["origin_date"].iloc[-1]),
        "n_train_initial": int(len(train_df_init)),
        "n_train_initial_non_imputed": int((train_df_init["is_target_imputed"] == 0).sum()),
        "n_test_60": int(len(test_df)),
        "n_test_scored_non_imputed": int(len(test_scored)),
        "excluded_imputed_origins_all": master_df.loc[
            master_df["is_target_imputed"] == 1, ["origin_date", "target_week_date", "split"]
        ].to_dict(orient="records"),
        "feature_count_total": len(ALL_18_FEATURES),
        "feature_columns": list(ALL_18_FEATURES),
        "missing_values_in_18_features": missing_in_features,
        "delta_y_lag4_boundary_zero_origins": boundary_zero_origins,
        "typhoon_affected_lag1_4_counts": {
            "all_164_origins": int(master_df["typhoon_affected_lag1_4"].sum()),
            "train_initial_104": int(train_df_init["typhoon_affected_lag1_4"].sum()),
            "test_60_all": int(test_df["typhoon_affected_lag1_4"].sum()),
            "test_59_scored": int(test_scored["typhoon_affected_lag1_4"].sum()),
        },
        "walk_forward_embargo_check": {
            "passed": True,
            "min_non_imputed_train_rows": min(wf_counts),
            "max_non_imputed_train_rows": max(wf_counts),
        },
        "feature_summary_stats": feature_stats,
    }
    return master_df, audit


def run_build_master() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build and persist master_weekly_dataset.csv and master_dataset_audit_summary.json."""
    master_df, audit = build_master_dataset()
    MASTER_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    master_df.to_csv(MASTER_CSV_PATH, index=False)
    AUDIT_JSON_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(f"Exported {MASTER_CSV_PATH} ({len(master_df)} rows x {len(master_df.columns)} columns).")
    print(f"  Origins: {audit['first_origin']} -> {audit['last_origin']} (train_initial={audit['n_train_initial']}, test_60={audit['n_test_60']}, scored={audit['n_test_scored_non_imputed']})")
    print(f"  18 features NaN count: {audit['missing_values_in_18_features']}")
    print(f"  Boundary-zero delta_y_lag4 origins: {audit['delta_y_lag4_boundary_zero_origins']}")
    print(f"  Typhoon-affected (lag 1-4) counts: {audit['typhoon_affected_lag1_4_counts']}")
    print(f"  Walk-forward embargo check: {audit['walk_forward_embargo_check']}")
    return master_df, audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Build zero-leakage master_weekly_dataset.csv (Issue #7)")
    parser.add_argument("--run", action="store_true", help="Build master CSV and audit JSON")
    args = parser.parse_args()
    if args.run or True:
        run_build_master()


if __name__ == "__main__":
    main()
