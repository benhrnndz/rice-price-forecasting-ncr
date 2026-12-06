# 4-Phase Workflow & 3-Member Task Assignments

All technical specifications follow [docs/SPEC.md](SPEC.md) (locked from Tab 5) and the course rubric.

---

## Member Ownership Summary

- **Harold (Member A — Data Engineering & EDA Lead):** DA rice PDFs + PSA validation, DOE NCR diesel, `master_weekly_dataset.csv` + zero-leakage assertions, SO1 EDA, post-EO 39 sensitivity, error/residual plots, Sec. III (Data & Ethics), Sec. IV (SO1 EDA), Reproducibility packaging.
- **Lester (Member B — Shocks, Modeling & Evaluation Lead):** PAGASA 65+ PAR cyclone audit, BSP + World Bank Import-Cost proxy, walk-forward + embargo harness, Naive baselines, 5-variant ablation (`ARIMAX+Fourier`, `RF`, `GB`), HLN-DM tests, CCF/SHAP/typhoon subgroup MAE, hyperparameter sensitivity, Sec. III (Modeling/Tools/Eval), Sec. IV (SO2–SO4).
- **Myrson (Member C — Literature, Framing & ACM/Deck Lead):** ≥15 peer-reviewed studies (2022–2026) thematic synthesis, policy gazette verification, ACM Word template formatting (≤15 pp), APA 7th audit, Abstract/CCS/Keywords, Sec. I, Sec. II, Sec. IV (literature tie-back & limitations), Sec. V (Conclusion & Deployment), Sec. VI (References), Slide Deck lead (16–20 slides).

---

## Phase 1: Data Acquisition, Validation & Literature Grounding *(Parallel)*

- **Harold**
  - Run `pdfplumber` across all 168 DA Weekly Average PDFs (`2023-08-21` to `2026-11-23`), standardize `Local Well-Milled Rice`, verify 2023 Mon–Fri alignment, cross-check against PSA OpenSTAT NCR prices, impute 3 missing weeks with flags, export `data/processed/da_rice_weekly.csv`.
  - Extract DOE NCR Regular Diesel (`2023-07-24` to `2026-11-23`), handle Feb 2024 header format shift, record `diesel_ffill_flag` & `diesel_city_median_flag`, export `data/processed/doe_diesel_weekly.csv`.
- **Lester**
  - Audit all PAR cyclones (`2023-07-24` to `2026-11-23`, including 65 PAR storms from `2023-08-21`), encode `pagasa_cyclones_2023_2026.csv` and `weekly_typhoon_features.csv` under Luzon/NCR inclusion rules, report exact storm-week counts across full sample and 60-origin test window.
  - Extract BSP daily PHP/USD + World Bank Pink Sheet `Vietnam 5% Broken` (`2023-07-24` to `2026-11-23`), enforce day 1–7 (`M-2`) vs. day 8+ (`M-1`) release-lag rule, export `data/processed/import_cost_weekly.csv` (zero missing).
- **Myrson**
  - Build `docs/literature_matrix.csv` with **15–20 peer-reviewed studies (2022–2026)** grouped by theme.
  - Verify PSA FIES rice expenditure stats and official gazette dates for EO 39, EO 62, and 2025–2026 interventions.
  - Set up the ACM Review Submission Word template in Google Docs and draft **Sec. I** & **Sec. II**.

> **Phase 1 Gate:** All 4 processed CSVs share identical `W-MON` `week_start_date` keys, pass schema/missingness checks, and are merged via PR review by Harold & Lester.

---

## Phase 2: Master Dataset, Zero-Leakage Feature Store, EDA & Harness

- **Harold**
  - Build `data/processed/master_weekly_dataset.csv` (`src/data/build_master.py`) with target `Δy_t`, 6 Base features, and 12 lagged shock features; run automated zero-leakage tests (`tests/test_zero_leakage.py`).
  - Run SO1 / RQ1 EDA (`src/analysis/eda_so1.py`): decomposition plot, ADF & KPSS, ACF/PACF, outlier/missingness summary.
- **Lester**
  - Implement expanding-window walk-forward harness (`src/models/walk_forward.py`) enforcing `is_training_origin_allowed` (`s <= t - 4 weeks`).
  - Evaluate 4-week Naive Persistence and 52-week Seasonal Naive on the 60-origin common test window (`2025-09-15` to `2026-11-02`, excluding imputed targets) and lock hyperparameter search budgets + seeds.
- **Myrson**
  - Finalize **Sec. II (RRL)** justifying model families, direct change target, and metrics from gaps.
  - Co-design CRISP-DM pipeline figure with Harold and draft **Ethical Considerations + AI tool disclosure**.

> **Phase 2 Gate:** Frozen `master_weekly_dataset.csv`, CI green, baseline metrics logged, draft Sec. I–II complete.

---

## Phase 3: Modeling, 5-Variant Ablation, Attribution & Sensitivity

- **Lester**
  - Run 5-variant ablation ladder across `ARIMAX + Fourier`, `Random Forest`, and `Gradient Boosting` (`src/models/ablation.py`), logging fold/seed spread and hyperparameter tables into `outputs/tables/`.
  - Run one-sided HLN-DM tests ($\alpha = 0.05$) and check `>= 5.0%` MAE reduction threshold.
  - Run SO4 attribution (`src/analysis/shap_attribution.py`): CCF, ARIMAX coefficients, out-of-sample SHAP, typhoon subgroup MAE (with `n`), and hyperparameter sensitivity plot.
- **Harold**
  - Peer-audit Lester's modeling code/notebook for leakage & reproducibility.
  - Run post-EO 39 sensitivity check and generate error/residual plots overlaid with policy dates and typhoon weeks.
  - Draft **Sec. III (Data Understanding, Data Prep, Pipeline Figure)** and **Sec. IV (SO1 EDA)**.
- **Myrson**
  - Write **Sec. IV discussion** (1-sentence opening finding per subsection, literature comparison, SO1–SO4 evaluation, limitations) and **Sec. V (Conclusion, Deployment & Monitoring Plan, Future Research — no new results/sources)**.

> **Phase 3 Gate:** All numeric tables, plots, and notebooks frozen; 100% match between code outputs and manuscript text.

---

## Phase 4: ACM Paper, Presentation Slides & Reproducibility Package

- **Myrson:** Finalize ACM Word paper (**≤15 pages**), write **150–200 word Abstract last**, add **ACM CCS Concepts** & **4–6 Keywords**, complete **APA 7th References audit**, export final PDF into `paper/exports/`, and lead slide assembly (**16–20 slides**).
- **Harold:** Build Data/Pipeline/EDA slides (~5–6 slides), finalize numbered notebooks (`notebooks/01`–`02`), `README.md`, and pinned `requirements-lock.txt`.
- **Lester:** Build Modeling/Ablation/SHAP/Error Analysis slides (~6–7 slides), finalize `notebooks/03`–`04`, verify every metric/p-value/hyperparameter across paper and deck.
- **All 3:** Complete full rubric pre-submission audit + 1 timed presentation dry run.
