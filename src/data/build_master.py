"""Phase 2 (Owner: Harold) — Master weekly dataset & zero-leakage feature store builder.

Contract:
- Merges da_rice_weekly.csv, doe_diesel_weekly.csv, weekly_typhoon_features.csv, and
  import_cost_weekly.csv on W-MON week_start_date.
- Builds 164 candidate origin rows (2023-09-18 to 2026-11-02):
  * Target: delta_y_target = y_{t+3} - y_{t-1} (plus y_t_minus_1, y_target, is_target_imputed).
  * Base (6): delta_y_{t-1..t-4} + sin/cos yearly Fourier terms at origin t.
  * +Typhoon (4): typhoon_intensity_score at lags t-1..t-4.
  * +Diesel (4): week-over-week delta diesel at lags t-1..t-4.
  * +ImportCost (4): week-over-week delta import_cost_php_kg at lags t-1..t-4.
- Output: data/processed/master_weekly_dataset.csv
"""
