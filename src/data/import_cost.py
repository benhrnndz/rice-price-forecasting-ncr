"""Phase 1 (Owner: Lester) — BSP USD-PHP + World Bank Pink Sheet import-cost proxy.

Contract:
- Input: BSP daily PHP/USD reference rates (2023-07-24 to 2026-11-23) aggregated to W-MON
  mean (usd_php_weekly) + World Bank Pink Sheet monthly Vietnam 5% Broken Rice ($/mt).
- Enforce zero-leakage monthly lag via src.utils.leakage.world_bank_available_month
  (days 1-7 -> month M-2; day 8+ -> month M-1).
- Compute import_cost_php_kg = (vietnam_5pct_usd_mt / 1000.0) * usd_php_weekly.
- Output: data/processed/import_cost_weekly.csv (175 rows, zero missing values) with columns:
  week_start_date, usd_php_weekly, vietnam_5pct_usd_mt, wb_reference_month, import_cost_php_kg
"""
