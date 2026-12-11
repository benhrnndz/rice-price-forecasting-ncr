"""Automated tests for Tab 5 calendar windows, zero-leakage rules, and processed schemas."""

from __future__ import annotations

import csv
import json
import math
import unittest
from datetime import date, timedelta
from pathlib import Path

from src.utils.leakage import (
    EXOG_START,
    EXPECTED_CANDIDATE_ORIGINS,
    EXPECTED_EXOG_WEEKS,
    EXPECTED_TARGET_WEEKS,
    EXPECTED_TEST_ORIGINS,
    EXPECTED_TRAIN_ORIGINS,
    FIRST_ORIGIN,
    INITIAL_TRAIN_END_ORIGIN,
    LAST_ORIGIN,
    RICE_START,
    STUDY_END_MONDAY,
    TEST_START_ORIGIN,
    generate_monday_grid,
    is_training_origin_allowed,
    last_finalized_week,
    snap_to_w_mon,
    target_week_for_origin,
    world_bank_available_month,
)

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
TABLES_DIR = Path(__file__).resolve().parents[1] / "outputs" / "tables"


class TestTab5CalendarAndZeroLeakage(unittest.TestCase):
    def test_monday_grid_counts(self) -> None:
        target_weeks = generate_monday_grid(RICE_START, STUDY_END_MONDAY)
        exog_weeks = generate_monday_grid(EXOG_START, STUDY_END_MONDAY)
        candidate_origins = generate_monday_grid(FIRST_ORIGIN, LAST_ORIGIN)
        initial_train_origins = generate_monday_grid(FIRST_ORIGIN, INITIAL_TRAIN_END_ORIGIN)
        test_origins = generate_monday_grid(TEST_START_ORIGIN, LAST_ORIGIN)

        self.assertEqual(len(target_weeks), EXPECTED_TARGET_WEEKS)
        self.assertEqual(len(exog_weeks), EXPECTED_EXOG_WEEKS)
        self.assertEqual(len(candidate_origins), EXPECTED_CANDIDATE_ORIGINS)
        self.assertEqual(len(initial_train_origins), EXPECTED_TRAIN_ORIGINS)
        self.assertEqual(len(test_origins), EXPECTED_TEST_ORIGINS)
        self.assertEqual(len(initial_train_origins) + len(test_origins), EXPECTED_CANDIDATE_ORIGINS)

    def test_target_weeks_and_last_finalized(self) -> None:
        self.assertEqual(last_finalized_week(FIRST_ORIGIN), date(2023, 9, 11))
        self.assertEqual(target_week_for_origin(TEST_START_ORIGIN), date(2025, 10, 6))
        self.assertEqual(target_week_for_origin(LAST_ORIGIN), STUDY_END_MONDAY)

    def test_snap_to_w_mon(self) -> None:
        expected_monday = date(2024, 2, 19)
        for offset in range(7):
            self.assertEqual(snap_to_w_mon(expected_monday + timedelta(days=offset)), expected_monday)

    def test_world_bank_available_month_release_lag(self) -> None:
        # Days 1-7 of month M -> M-2; day 8+ -> M-1 (with year rollovers)
        self.assertEqual(world_bank_available_month(date(2024, 1, 1)), (2023, 11))
        self.assertEqual(world_bank_available_month(date(2024, 1, 8)), (2023, 12))
        self.assertEqual(world_bank_available_month(date(2024, 2, 5)), (2023, 12))
        self.assertEqual(world_bank_available_month(date(2024, 2, 12)), (2024, 1))
        self.assertEqual(world_bank_available_month(date(2025, 9, 1)), (2025, 7))
        self.assertEqual(world_bank_available_month(date(2025, 9, 15)), (2025, 8))

    def test_overlapping_target_training_embargo(self) -> None:
        eval_origin = date(2025, 9, 15)
        # s = eval_origin - 4w -> target week is eval_origin - 1w (< eval_origin) -> allowed
        self.assertTrue(is_training_origin_allowed(date(2025, 8, 18), eval_origin))
        # s = eval_origin - 3w -> target week is eval_origin (not closed before eval_origin) -> blocked
        self.assertFalse(is_training_origin_allowed(date(2025, 8, 25), eval_origin))
        self.assertFalse(is_training_origin_allowed(eval_origin, eval_origin))


class TestProcessedDatasetSchemas(unittest.TestCase):
    @staticmethod
    def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            return list(reader.fieldnames or []), list(reader)

    @unittest.skipUnless((PROCESSED_DIR / "da_rice_weekly.csv").exists(), "da_rice_weekly.csv not yet generated")
    def test_da_rice_schema(self) -> None:
        cols, rows = self._read_csv(PROCESSED_DIR / "da_rice_weekly.csv")
        for req in ("week_start_date", "local_rice_php_kg", "rice_daily_imputed_flag", "rice_ffill_flag", "source_file"):
            self.assertIn(req, cols)
        self.assertEqual(len(rows), EXPECTED_TARGET_WEEKS)

        expected_dates = [d.isoformat() for d in generate_monday_grid(RICE_START, STUDY_END_MONDAY)]
        actual_dates = [r["week_start_date"] for r in rows]
        self.assertEqual(actual_dates, expected_dates)

        by_date = {r["week_start_date"]: r for r in rows}
        daily_flagged = []
        ffill_flagged = []
        for r in rows:
            price = float(r["local_rice_php_kg"])
            self.assertGreaterEqual(price, 30.0)
            self.assertLessEqual(price, 80.0)
            d_flag = int(r["rice_daily_imputed_flag"])
            f_flag = int(r["rice_ffill_flag"])
            self.assertIn(d_flag, (0, 1))
            self.assertIn(f_flag, (0, 1))
            self.assertFalse(d_flag == 1 and f_flag == 1)
            if d_flag == 1:
                daily_flagged.append(r["week_start_date"])
            if f_flag == 1:
                ffill_flagged.append(r["week_start_date"])

        # Exact 3 imputed weeks per Tab 5 audit (excluded when scoring)
        self.assertEqual(daily_flagged, ["2026-11-02"])
        self.assertEqual(ffill_flagged, ["2024-05-27", "2024-06-03"])
        # Confirm strict forward-fill (never linear interpolation)
        self.assertEqual(by_date["2024-05-27"]["local_rice_php_kg"], by_date["2024-05-20"]["local_rice_php_kg"])
        self.assertEqual(by_date["2024-06-03"]["local_rice_php_kg"], by_date["2024-05-20"]["local_rice_php_kg"])

    @unittest.skipUnless((PROCESSED_DIR / "doe_diesel_weekly.csv").exists(), "doe_diesel_weekly.csv not yet generated")
    def test_doe_diesel_schema(self) -> None:
        cols, rows = self._read_csv(PROCESSED_DIR / "doe_diesel_weekly.csv")
        for req in (
            "week_start_date",
            "doe_report_window",
            "ncr_regular_diesel_price",
            "diesel_ffill_flag",
            "diesel_city_median_flag",
        ):
            self.assertIn(req, cols)
        self.assertEqual(len(rows), EXPECTED_EXOG_WEEKS)

        expected_dates = [d.isoformat() for d in generate_monday_grid(EXOG_START, STUDY_END_MONDAY)]
        actual_dates = [r["week_start_date"] for r in rows]
        self.assertEqual(actual_dates, expected_dates)

        by_date = {r["week_start_date"]: r for r in rows}
        ffill_flagged = []
        median_flagged = []
        for r in rows:
            price = float(r["ncr_regular_diesel_price"])
            self.assertGreaterEqual(price, 35.0)
            self.assertLessEqual(price, 250.0)
            self.assertTrue(r["doe_report_window"].strip())
            f_flag = int(r["diesel_ffill_flag"])
            m_flag = int(r["diesel_city_median_flag"])
            self.assertIn(f_flag, (0, 1))
            self.assertIn(m_flag, (0, 1))
            self.assertFalse(f_flag == 1 and m_flag == 1)
            if f_flag == 1:
                ffill_flagged.append(r["week_start_date"])
            if m_flag == 1:
                median_flagged.append(r["week_start_date"])

        # Exact 2 forward-filled absent weeks and 5 March-April 2024 city-median weeks
        self.assertEqual(ffill_flagged, ["2025-05-26", "2025-06-02"])
        self.assertEqual(
            median_flagged,
            ["2024-03-04", "2024-03-11", "2024-03-18", "2024-03-25", "2024-04-01"],
        )
        # Confirm strict forward-fill (zero future leakage)
        self.assertEqual(
            by_date["2025-05-26"]["ncr_regular_diesel_price"],
            by_date["2025-05-19"]["ncr_regular_diesel_price"],
        )
        self.assertEqual(
            by_date["2025-06-02"]["ncr_regular_diesel_price"],
            by_date["2025-05-19"]["ncr_regular_diesel_price"],
        )

    @unittest.skipUnless(
        (PROCESSED_DIR / "weekly_typhoon_features.csv").exists(),
        "weekly_typhoon_features.csv not yet generated",
    )
    def test_weekly_typhoon_schema(self) -> None:
        cols, rows = self._read_csv(PROCESSED_DIR / "weekly_typhoon_features.csv")
        for req in ("week_start_date", "typhoon_luzon_ncr_flag", "typhoon_intensity_score", "active_cyclones"):
            self.assertIn(req, cols)
        self.assertEqual(len(rows), EXPECTED_EXOG_WEEKS)

        expected_dates = [d.isoformat() for d in generate_monday_grid(EXOG_START, STUDY_END_MONDAY)]
        actual_dates = [r["week_start_date"] for r in rows]
        self.assertEqual(actual_dates, expected_dates)

        for r in rows:
            flag = int(r["typhoon_luzon_ncr_flag"])
            score = int(r["typhoon_intensity_score"])
            active = r["active_cyclones"].strip()
            self.assertIn(flag, (0, 1))
            self.assertIn(score, (0, 1, 2, 3))
            self.assertEqual(flag == 1, score > 0)
            self.assertEqual(flag == 1, bool(active))

    @unittest.skipUnless(
        (PROCESSED_DIR / "pagasa_cyclones_2023_2026.csv").exists()
        and (PROCESSED_DIR / "weekly_typhoon_features.csv").exists(),
        "PAGASA cyclone datasets not yet generated",
    )
    def test_pagasa_cyclones_audit_schema(self) -> None:
        cols, rows = self._read_csv(PROCESSED_DIR / "pagasa_cyclones_2023_2026.csv")
        expected_cols = (
            "year",
            "cyclone_name",
            "par_entry_date",
            "par_exit_date",
            "peak_category",
            "landfall_or_impact_region",
            "luzon_ncr_relevant",
            "intensity_score",
            "luzon_impact_start_date",
            "luzon_impact_end_date",
            "evidence_source",
        )
        for req in expected_cols:
            self.assertIn(req, cols)
        self.assertEqual(len(rows), 67)

        study_end_sunday = STUDY_END_MONDAY + timedelta(days=6)
        reagg_scores: dict[str, int] = {}
        reagg_names: dict[str, list[str]] = {}
        from_rice_start = 0

        for r in rows:
            entry_d = date.fromisoformat(r["par_entry_date"])
            exit_d = date.fromisoformat(r["par_exit_date"])
            self.assertLessEqual(entry_d, exit_d)
            if exit_d >= RICE_START:
                from_rice_start += 1
            self.assertIn(r["peak_category"], ("TD", "TS", "STS", "TY", "STY"))
            self.assertTrue(r["evidence_source"].strip())
            rel = int(r["luzon_ncr_relevant"])
            score = int(r["intensity_score"])
            self.assertIn(rel, (0, 1))
            if rel == 1:
                self.assertIn(score, (1, 2, 3))
                cur = date.fromisoformat(r["luzon_impact_start_date"])
                end = date.fromisoformat(r["luzon_impact_end_date"])
                self.assertLessEqual(cur, end)
                while cur <= end:
                    if EXOG_START <= cur <= study_end_sunday:
                        wk = snap_to_w_mon(cur).isoformat()
                        reagg_scores[wk] = max(reagg_scores.get(wk, 0), score)
                        reagg_names.setdefault(wk, [])
                        if r["cyclone_name"] not in reagg_names[wk]:
                            reagg_names[wk].append(r["cyclone_name"])
                    cur += timedelta(days=1)
            else:
                self.assertEqual(score, 0)
                self.assertEqual(r["luzon_impact_start_date"], "")
                self.assertEqual(r["luzon_impact_end_date"], "")

        self.assertEqual(from_rice_start, 65)

        _, weekly_rows = self._read_csv(PROCESSED_DIR / "weekly_typhoon_features.csv")
        for wr in weekly_rows:
            wk = wr["week_start_date"]
            expected_score = reagg_scores.get(wk, 0)
            expected_flag = 1 if expected_score > 0 else 0
            expected_names = "; ".join(reagg_names.get(wk, []))
            self.assertEqual(int(wr["typhoon_luzon_ncr_flag"]), expected_flag)
            self.assertEqual(int(wr["typhoon_intensity_score"]), expected_score)
            self.assertEqual(wr["active_cyclones"], expected_names)

    @unittest.skipUnless((PROCESSED_DIR / "import_cost_weekly.csv").exists(), "import_cost_weekly.csv not yet generated")
    def test_import_cost_schema(self) -> None:
        cols, rows = self._read_csv(PROCESSED_DIR / "import_cost_weekly.csv")
        expected_cols = [
            "week_start_date",
            "usd_php_weekly",
            "vietnam_5pct_usd_mt",
            "wb_reference_month",
            "import_cost_php_kg",
        ]
        for req in expected_cols:
            self.assertIn(req, cols)
        self.assertEqual(len(rows), EXPECTED_EXOG_WEEKS)

        expected_dates = [d.isoformat() for d in generate_monday_grid(EXOG_START, STUDY_END_MONDAY)]
        actual_dates = [r["week_start_date"] for r in rows]
        self.assertEqual(actual_dates, expected_dates)

        for row in rows:
            for col in expected_cols:
                self.assertNotEqual(row[col].strip(), "")
            wk = date.fromisoformat(row["week_start_date"])
            wb_yr, wb_mo = world_bank_available_month(wk)
            self.assertEqual(row["wb_reference_month"], f"{wb_yr:04d}-{wb_mo:02d}")

            fx = float(row["usd_php_weekly"])
            rice_usd_mt = float(row["vietnam_5pct_usd_mt"])
            import_php_kg = float(row["import_cost_php_kg"])
            self.assertGreaterEqual(fx, 45.0)
            self.assertLessEqual(fx, 70.0)
            self.assertGreaterEqual(rice_usd_mt, 200.0)
            self.assertLessEqual(rice_usd_mt, 1000.0)
            self.assertGreaterEqual(import_php_kg, 10.0)
            self.assertLessEqual(import_php_kg, 70.0)
            self.assertLess(abs(import_php_kg - (rice_usd_mt / 1000.0) * fx), 1e-3)

    @unittest.skipUnless(
        (PROCESSED_DIR / "master_weekly_dataset.csv").exists()
        and (PROCESSED_DIR / "da_rice_weekly.csv").exists()
        and (PROCESSED_DIR / "doe_diesel_weekly.csv").exists()
        and (PROCESSED_DIR / "weekly_typhoon_features.csv").exists()
        and (PROCESSED_DIR / "import_cost_weekly.csv").exists(),
        "master_weekly_dataset.csv or Phase 1 processed datasets not yet generated",
    )
    def test_master_dataset_schema(self) -> None:
        cols, rows = self._read_csv(PROCESSED_DIR / "master_weekly_dataset.csv")
        feature_cols = (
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
        )
        meta_cols = (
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
        )
        for req in meta_cols + feature_cols:
            self.assertIn(req, cols)
        self.assertEqual(len(rows), EXPECTED_CANDIDATE_ORIGINS)

        expected_origins = [d.isoformat() for d in generate_monday_grid(FIRST_ORIGIN, LAST_ORIGIN)]
        self.assertEqual([r["origin_date"] for r in rows], expected_origins)

        # Load Phase 1 tables for independent lag & zero-leakage recomputation
        _, rice_rows = self._read_csv(PROCESSED_DIR / "da_rice_weekly.csv")
        rice_price = {date.fromisoformat(r["week_start_date"]): float(r["local_rice_php_kg"]) for r in rice_rows}
        rice_imputed = {
            date.fromisoformat(r["week_start_date"]): int(
                int(r["rice_daily_imputed_flag"]) == 1 or int(r["rice_ffill_flag"]) == 1
            )
            for r in rice_rows
        }

        _, diesel_rows = self._read_csv(PROCESSED_DIR / "doe_diesel_weekly.csv")
        diesel_price = {
            date.fromisoformat(r["week_start_date"]): float(r["ncr_regular_diesel_price"]) for r in diesel_rows
        }

        _, typhoon_rows = self._read_csv(PROCESSED_DIR / "weekly_typhoon_features.csv")
        typhoon_score = {
            date.fromisoformat(r["week_start_date"]): int(r["typhoon_intensity_score"]) for r in typhoon_rows
        }

        _, import_rows = self._read_csv(PROCESSED_DIR / "import_cost_weekly.csv")
        import_price = {
            date.fromisoformat(r["week_start_date"]): float(r["import_cost_php_kg"]) for r in import_rows
        }
        import_wb_month = {
            date.fromisoformat(r["week_start_date"]): tuple(int(p) for p in r["wb_reference_month"].split("-"))
            for r in import_rows
        }

        train_count = 0
        test_count = 0
        test_scored_count = 0
        typhoon_all = 0
        typhoon_test_scored = 0
        boundary_origins = []
        imputed_test_origins = []

        for r in rows:
            orig = date.fromisoformat(r["origin_date"])
            last_fin = last_finalized_week(orig)
            target_wk = target_week_for_origin(orig)
            self.assertEqual(r["last_finalized_week"], last_fin.isoformat())
            self.assertEqual(r["target_week_date"], target_wk.isoformat())
            self.assertLess(last_fin, orig)
            self.assertGreater(target_wk, orig)

            # Pink Sheet release-lag monotonicity at origin t
            self.assertLessEqual(import_wb_month[last_fin], world_bank_available_month(orig))

            # Verify zero missing/non-finite values in all 18 predictors
            for fcol in feature_cols:
                raw_val = r[fcol].strip()
                self.assertNotEqual(raw_val, "", f"Empty feature {fcol} at {orig}")
                self.assertTrue(math.isfinite(float(raw_val)), f"Non-finite feature {fcol} at {orig}")

            # Verify split and imputation flags
            expected_split = "train_initial" if orig <= INITIAL_TRAIN_END_ORIGIN else "test_60"
            self.assertEqual(r["split"], expected_split)
            imp_flag = int(r["is_target_imputed"])
            self.assertEqual(imp_flag, rice_imputed[target_wk])
            if expected_split == "train_initial":
                train_count += 1
            else:
                test_count += 1
                if imp_flag == 0:
                    test_scored_count += 1
                else:
                    imputed_test_origins.append((r["origin_date"], r["target_week_date"]))

            # Verify target level & 4-week price change
            y_prev = rice_price[last_fin]
            y_targ = rice_price[target_wk]
            self.assertLess(abs(float(r["y_t_minus_1"]) - y_prev), 1e-6)
            self.assertLess(abs(float(r["y_target"]) - y_targ), 1e-6)
            self.assertLess(abs(float(r["delta_y_target"]) - (y_targ - y_prev)), 1e-5)

            # Recompute Base rice lags strictly from weeks < orig
            bflag = int(r["delta_y_lag4_boundary_flag"])
            self.assertIn(bflag, (0, 1))
            if bflag == 1:
                boundary_origins.append(r["origin_date"])
            for lag in (1, 2, 3, 4):
                wk = orig - timedelta(weeks=lag)
                prev_wk = orig - timedelta(weeks=lag + 1)
                self.assertLess(wk, orig)
                if orig == FIRST_ORIGIN and lag == 4:
                    self.assertEqual(float(r["delta_y_lag4"]), 0.0)
                    self.assertEqual(bflag, 1)
                else:
                    expected_dy = rice_price[wk] - rice_price[prev_wk]
                    self.assertLess(abs(float(r[f"delta_y_lag{lag}"]) - expected_dy), 1e-5)

            # Recompute deterministic yearly Fourier harmonics
            iso_week = orig.isocalendar()[1]
            angle = 2.0 * math.pi * iso_week / 52.18
            self.assertLess(abs(float(r["fourier_sin_1"]) - math.sin(angle)), 1e-5)
            self.assertLess(abs(float(r["fourier_cos_1"]) - math.cos(angle)), 1e-5)

            # Recompute Typhoon, Diesel, and Import-Cost lags strictly from weeks < orig
            ty_lags = []
            for lag in (1, 2, 3, 4):
                wk = orig - timedelta(weeks=lag)
                prev_wk = orig - timedelta(weeks=lag + 1)
                self.assertLess(wk, orig)

                t_sc = typhoon_score[wk]
                ty_lags.append(t_sc)
                self.assertEqual(int(r[f"typhoon_score_lag{lag}"]), t_sc)

                expected_dd = diesel_price[wk] - diesel_price[prev_wk]
                self.assertLess(abs(float(r[f"delta_diesel_lag{lag}"]) - expected_dd), 1e-5)

                expected_di = import_price[wk] - import_price[prev_wk]
                self.assertLess(abs(float(r[f"delta_import_cost_lag{lag}"]) - expected_di), 1e-5)

            ty_aff = int(r["typhoon_affected_lag1_4"])
            self.assertEqual(ty_aff, int(max(ty_lags) > 0))
            typhoon_all += ty_aff
            if expected_split == "test_60" and imp_flag == 0:
                typhoon_test_scored += ty_aff

        self.assertEqual(train_count, EXPECTED_TRAIN_ORIGINS)
        self.assertEqual(test_count, EXPECTED_TEST_ORIGINS)
        self.assertEqual(test_scored_count, 59)
        self.assertEqual(boundary_origins, [FIRST_ORIGIN.isoformat()])
        self.assertEqual(imputed_test_origins, [("2026-10-12", "2026-11-02")])
        self.assertEqual(typhoon_all, 63)
        self.assertEqual(typhoon_test_scored, 25)

        # Verify expanding walk-forward 4-week embargo over all 60 test origins
        wf_sizes = []
        for eval_dt in generate_monday_grid(TEST_START_ORIGIN, LAST_ORIGIN):
            allowed_train = [
                r
                for r in rows
                if is_training_origin_allowed(date.fromisoformat(r["origin_date"]), eval_dt)
                and int(r["is_target_imputed"]) == 0
            ]
            for tr in allowed_train:
                self.assertLess(date.fromisoformat(tr["target_week_date"]), eval_dt)
            wf_sizes.append(len(allowed_train))
        self.assertEqual(min(wf_sizes), 99)
        self.assertEqual(max(wf_sizes), 158)

    @unittest.skipUnless(
        (TABLES_DIR / "phase2_naive_predictions.csv").exists()
        and (TABLES_DIR / "phase2_naive_baselines.csv").exists()
        and (TABLES_DIR / "phase2_walk_forward_config.json").exists(),
        "Phase 2 walk-forward baseline tables not yet generated",
    )
    def test_phase2_walk_forward_outputs(self) -> None:
        _, rice_rows = self._read_csv(PROCESSED_DIR / "da_rice_weekly.csv")
        rice_by_date = {r["week_start_date"]: float(r["local_rice_php_kg"]) for r in rice_rows}

        _, pred_rows = self._read_csv(TABLES_DIR / "phase2_naive_predictions.csv")
        self.assertEqual(len(pred_rows), EXPECTED_TEST_ORIGINS)
        expected_origins = [d.isoformat() for d in generate_monday_grid(TEST_START_ORIGIN, LAST_ORIGIN)]
        self.assertEqual([r["origin_date"] for r in pred_rows], expected_origins)

        imputed_origins = []
        for r in pred_rows:
            orig = date.fromisoformat(r["origin_date"])
            last_fin = date.fromisoformat(r["last_finalized_week"])
            seas_wk = date.fromisoformat(r["seasonal_lag_week"])
            self.assertLess(last_fin, orig)
            self.assertLess(seas_wk, orig)
            self.assertEqual(float(r["naive_persistence_pred_delta"]), 0.0)
            self.assertEqual(float(r["naive_persistence_pred_level"]), float(r["y_t_minus_1"]))
            self.assertEqual(
                float(r["seasonal_naive_52w_pred_level"]),
                rice_by_date[r["seasonal_lag_week"]],
            )
            if int(r["is_target_imputed"]) == 1:
                imputed_origins.append((r["origin_date"], r["target_week_date"]))
        self.assertEqual(imputed_origins, [("2026-10-12", "2026-11-02")])

        _, base_rows = self._read_csv(TABLES_DIR / "phase2_naive_baselines.csv")
        by_model = {r["model_name"]: r for r in base_rows}
        self.assertIn("naive_persistence", by_model)
        self.assertIn("seasonal_naive_52w", by_model)
        self.assertEqual(int(by_model["naive_persistence"]["n_scored"]), 59)
        self.assertEqual(int(by_model["seasonal_naive_52w"]["n_scored"]), 59)
        self.assertEqual(float(by_model["naive_persistence"]["pct_mae_reduction_vs_naive"]), 0.0)

        cfg = json.loads((TABLES_DIR / "phase2_walk_forward_config.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["embargo_weeks"], 4)
        self.assertEqual(cfg["n_scored_test_origins"], 59)
        self.assertEqual(len(cfg["random_seeds"]), 5)
        self.assertEqual(
            cfg["hyperparam_budget_per_family"],
            {"arimax_fourier": 12, "random_forest": 12, "gradient_boosting": 12},
        )

    @unittest.skipUnless(
        (TABLES_DIR / "phase3_ablation_summary.csv").exists()
        and (TABLES_DIR / "phase3_hyperparam_tuning_all.csv").exists()
        and (TABLES_DIR / "phase3_test_predictions.csv").exists()
        and (TABLES_DIR / "phase3_seed_metrics.csv").exists(),
        "Phase 3 ablation outputs not yet generated",
    )
    def test_phase3_ablation_outputs(self) -> None:
        _, sum_rows = self._read_csv(TABLES_DIR / "phase3_ablation_summary.csv")
        _, tune_rows = self._read_csv(TABLES_DIR / "phase3_hyperparam_tuning_all.csv")
        _, pred_rows = self._read_csv(TABLES_DIR / "phase3_test_predictions.csv")
        _, seed_rows = self._read_csv(TABLES_DIR / "phase3_seed_metrics.csv")

        # 2 naive baselines + 3 families x 5 variants = 17 rows
        self.assertEqual(len(sum_rows), 17)
        # 3 families x 5 variants x 12 equal-budget configs = 180 rows; exactly 15 selected
        self.assertEqual(len(tune_rows), 180)
        selected_rows = [r for r in tune_rows if r["is_selected"] == "True"]
        self.assertEqual(len(selected_rows), 15)
        # 60 test origins aligned to TEST_START_ORIGIN..LAST_ORIGIN
        self.assertEqual(len(pred_rows), EXPECTED_TEST_ORIGINS)
        expected_origins = [d.isoformat() for d in generate_monday_grid(TEST_START_ORIGIN, LAST_ORIGIN)]
        self.assertEqual([r["origin_date"] for r in pred_rows], expected_origins)
        # Seed metrics: 5 ARIMAX (1 deterministic each) + 25 RF (5x5) + 25 GB (5x5) = 55 rows
        self.assertEqual(len(seed_rows), 55)

        scored_preds = [r for r in pred_rows if int(r["is_target_imputed"]) == 0]
        self.assertEqual(len(scored_preds), 59)

        # Independently recompute MAE for every single model from phase3_test_predictions.csv
        for srow in sum_rows:
            self.assertEqual(int(srow["n_scored"]), 59)
            fam = srow["model_family"]
            var = srow["variant"]
            if fam == "naive_persistence":
                pcol = "naive_persistence_pred_level"
            elif fam == "seasonal_naive_52w":
                pcol = "seasonal_naive_52w_pred_level"
            else:
                pcol = f"{fam}__{var.lower().replace('+', '_')}_pred_level"

            recomp_mae = sum(
                abs(float(p["y_target"]) - float(p[pcol])) for p in scored_preds
            ) / len(scored_preds)
            self.assertLess(abs(float(srow["mae"]) - recomp_mae), 1e-4, f"MAE mismatch for {fam}/{var}")
            self.assertTrue(math.isfinite(float(srow["rmse"])))
            self.assertTrue(math.isfinite(float(srow["hln_dm_p_value_vs_naive"])))

    @unittest.skipUnless(
        (TABLES_DIR / "so4_ccf_analysis.csv").exists()
        and (TABLES_DIR / "so4_arimax_coefficients.csv").exists()
        and (TABLES_DIR / "so4_shap_feature_importance.csv").exists()
        and (TABLES_DIR / "so4_typhoon_subgroup_mae.csv").exists()
        and (TABLES_DIR / "so4_hyperparam_sensitivity.csv").exists(),
        "Phase 3 SO4 attribution outputs not yet generated",
    )
    def test_phase3_so4_attribution_outputs(self) -> None:
        _, ccf_rows = self._read_csv(TABLES_DIR / "so4_ccf_analysis.csv")
        _, coef_rows = self._read_csv(TABLES_DIR / "so4_arimax_coefficients.csv")
        _, shap_rows = self._read_csv(TABLES_DIR / "so4_shap_feature_importance.csv")
        _, sub_rows = self._read_csv(TABLES_DIR / "so4_typhoon_subgroup_mae.csv")
        _, hp_rows = self._read_csv(TABLES_DIR / "so4_hyperparam_sensitivity.csv")
        _, sum_rows = self._read_csv(TABLES_DIR / "phase3_ablation_summary.csv")

        # 3 shocks x 8 weekly lags + 12 master 4w lags = 36 rows
        self.assertEqual(len(ccf_rows), 36)
        # 2 windows x 18 features = 36 rows
        self.assertEqual(len(coef_rows), 36)
        # 2 tree families x 18 features = 36 rows
        self.assertEqual(len(shap_rows), 36)
        # 3 families x 2 variants (Base, Base+AllShocks) x 12 configs = 72 rows
        self.assertEqual(len(hp_rows), 72)

        for fam in ("random_forest", "gradient_boosting"):
            f_rows = [r for r in shap_rows if r["model_family"] == fam]
            self.assertEqual(len(f_rows), 18)
            self.assertEqual(sorted(int(r["rank"]) for r in f_rows), list(range(1, 19)))
            pct_sum = sum(float(r["pct_total_importance"]) for r in f_rows)
            self.assertLess(abs(pct_sum - 100.0), 0.05)

        # Verify exact 25 typhoon + 34 non-typhoon = 59 weighted MAE identity across all 17 models
        self.assertEqual(len(sub_rows), 17)
        overall_mae = {(r["model_family"], r["variant"]): float(r["mae"]) for r in sum_rows}
        for sr in sub_rows:
            self.assertEqual(int(sr["n_typhoon_scored"]), 25)
            self.assertEqual(int(sr["n_non_typhoon_scored"]), 34)
            weighted_mae = (25 * float(sr["mae_typhoon"]) + 34 * float(sr["mae_non_typhoon"])) / 59.0
            key = (sr["model_family"], sr["variant"])
            self.assertLess(abs(weighted_mae - overall_mae[key]), 1e-4, f"Subgroup MAE mismatch for {key}")

    @unittest.skipUnless(
        (TABLES_DIR / "phase3_post_eo39_sensitivity.csv").exists()
        and (TABLES_DIR / "phase3_post_eo39_coef_comparison.csv").exists()
        and (TABLES_DIR / "phase3_residual_diagnostics.csv").exists()
        and (TABLES_DIR / "phase3_top_error_weeks.csv").exists()
        and (TABLES_DIR / "phase3_peer_audit_and_sensitivity.json").exists(),
        "Issue #11 peer audit, post-EO 39, or residual outputs not yet generated",
    )
    def test_issue11_peer_audit_eo39_and_residuals(self) -> None:
        _, eo_rows = self._read_csv(TABLES_DIR / "phase3_post_eo39_sensitivity.csv")
        _, coef_rows = self._read_csv(TABLES_DIR / "phase3_post_eo39_coef_comparison.csv")
        _, res_rows = self._read_csv(TABLES_DIR / "phase3_residual_diagnostics.csv")
        _, top_rows = self._read_csv(TABLES_DIR / "phase3_top_error_weeks.csv")
        audit_json = json.loads((TABLES_DIR / "phase3_peer_audit_and_sensitivity.json").read_text(encoding="utf-8"))

        # 3 families x 2 variants (Base, Base+AllShocks) = 6 rows, 7 dropped EO 39 origins, 59 scored
        self.assertEqual(len(eo_rows), 6)
        for r in eo_rows:
            self.assertEqual(int(r["n_dropped_eo39_origins"]), 7)
            self.assertEqual(int(r["n_scored"]), 59)
            self.assertTrue(math.isfinite(float(r["mae_post_eo39"])))
            self.assertLess(abs((float(r["mae_post_eo39"]) - float(r["mae_full"])) - float(r["delta_mae_post_minus_full"])), 1e-4)

        # 18 features in ARIMAX coefficient stability table
        self.assertEqual(len(coef_rows), 18)
        # 5 models in residual diagnostics, 10 rows in top error weeks
        self.assertEqual(len(res_rows), 5)
        self.assertEqual(len(top_rows), 10)
        for r in res_rows:
            self.assertEqual(int(r["n_scored"]), 59)
            self.assertTrue(math.isfinite(float(r["mean_bias_actual_minus_pred"])))
        # Verify peer audit JSON sign-off
        self.assertTrue(audit_json["peer_audit"]["all_peer_audit_checks_passed"])
        self.assertEqual(audit_json["post_eo39_sensitivity_summary"]["post_eo39_start_origin"], "2023-11-06")


if __name__ == "__main__":
    unittest.main()
