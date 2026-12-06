"""Phase 1 (Owner: Harold) — DA Bantay Presyo Local Well-Milled Rice extractor.

Contract:
- Input: 168 Weekly Average PDFs (2023-08-21 to 2026-11-23) + 2026 Daily Price Index PDFs.
- Validate machine-readability with pdfplumber, standardize Local Well-Milled Rice labels,
  verify 2023 Mon-Fri alignment, and cross-check against PSA OpenSTAT NCR retail prices.
- Imputation rules:
  * 1 missing 2026 week filled from 2026 Daily Index after overlap check (rice_daily_imputed_flag=1).
  * 2 missing 2024 weeks filled via forward-fill only (rice_ffill_flag=1).
- Output: data/processed/da_rice_weekly.csv (171 rows) with columns:
  week_start_date, local_rice_php_kg, rice_daily_imputed_flag, rice_ffill_flag, source_file
"""
