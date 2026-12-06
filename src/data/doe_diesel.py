"""Phase 1 (Owner: Harold) — DOE NCR Regular Diesel weekly extractor.

Contract:
- Input: DOE NCR Retail Pump Prices (2023-07-24 to 2026-11-23).
- Extract Regular Diesel Common/Prevailing Price (PHP/L), excluding Diesel Plus,
  gasoline (RON 91/95/97), and kerosene.
- Handle the Feb 2024 3-day Tue-Thu -> 7-day Tue-Mon header format change and snap to W-MON.
- Record two separate flags:
  * diesel_ffill_flag=1 for the single skipped transition week (2024-02-19).
  * diesel_city_median_flag=1 for any #N/A Common Price replaced by NCR city median.
- Output: data/processed/doe_diesel_weekly.csv (175 rows) with columns:
  week_start_date, doe_report_window, ncr_regular_diesel_price,
  diesel_ffill_flag, diesel_city_median_flag
"""
