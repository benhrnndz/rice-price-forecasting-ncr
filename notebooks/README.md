# Submission Notebooks

Keep heavy reusable logic inside `src/` and use these numbered notebooks as clean, reproducible wrappers for submission:

1. `01_data_prep_and_audit.ipynb` (Harold & Lester) — Data ingestion, imputation flags, PSA cross-check, and master dataset zero-leakage checks.
2. `02_eda_so1.ipynb` (Harold) — SO1/RQ1 historical trend, seasonal decomposition, ADF/KPSS stationarity tests, and ACF/PACF diagnostics.
3. `03_modeling_and_ablation.ipynb` (Lester) — Expanding-window walk-forward with embargo, naive baselines, 5-variant ablation (`ARIMAX+Fourier`, `RF`, `GB`), HLN-DM tests, and fold/seed spread.
4. `04_shap_error_and_sensitivity.ipynb` (Lester & Harold) — CCF, ARIMAX coefficients, out-of-sample SHAP, typhoon subgroup MAE, hyperparameter sensitivity, and post-EO 39 sensitivity check.
