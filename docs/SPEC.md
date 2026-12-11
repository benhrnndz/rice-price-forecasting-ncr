# Technical Specification & Rubric Checklist (Locked Spec: Tab 5)

> **Single Source of Truth:** This document locks the technical methodology from **Tab 5** of the project Google Doc alongside all mandatory requirements from the Data Science Final Requirement rubric. Earlier notes in other doc tabs (spike classification, SARIMA `s=52`, 2023-08-03 diesel start, 8–12 references) are superseded.

---

## 1. Title, Goal & Specific Objectives

**Working Title:**  
*4-Week-Ahead Retail Price Forecasting of Local Well-Milled Rice in Metro Manila Using Classical Time-Series and Machine Learning Models with Lagged Supply and Cost Shocks*

**Main Goal:**  
Develop and evaluate a direct 4-week-ahead forecasting framework for retail local well-milled rice prices in Metro Manila, and assess whether incorporating lagged typhoon, diesel price, and import-cost shock indicators improves forecast accuracy over price-history-only baselines.

| ID | Specific Objective | Aligned Research Question | Analytical Output & Decision Criterion |
| --- | --- | --- | --- |
| **SO1 (Descriptive)** | Characterize trend, annual harvest seasonality, stationarity, and autocorrelation of weekly retail local well-milled rice prices in Metro Manila (`2023-08-21` to `2026-11-23`). | **RQ1:** How have weekly retail prices behaved in terms of trend, annual seasonality, and autocorrelation? | Decomposition plots, ADF/KPSS stationarity tests, ACF/PACF diagnostics. |
| **SO2 (Baseline Benchmarking)** | Evaluate 4-week-ahead accuracy of price-history-only classical (`ARIMA + Fourier`) and ML (`Random Forest`, `Gradient Boosting`) models against 4-week persistence and 52-week seasonal naive baselines. | **RQ2:** How accurately do price-history-only models forecast 4 weeks ahead vs. persistence and seasonal naive baselines? | Walk-forward MAE, RMSE, MAPE, MASE, and `% MAE Reduction` vs. Naive Persistence on the 60-origin common test split (`2025-09-15` to `2026-11-02`). |
| **SO3 (Exogenous Shock Ablation)** | Determine whether adding lagged typhoon, diesel price, and import-cost predictors—individually and combined—improves 4-week-ahead forecast accuracy over price-only models. | **RQ3:** Does adding lagged shock features improve 4-week-ahead forecast accuracy over price-only models? | 5-variant ablation comparison tested via one-sided **Harvey–Leybourne–Newbold Diebold–Mariano (HLN-DM)** test ($\alpha = 0.05$) and **$\ge 5.0\%$ MAE reduction** threshold (null improvement explicitly accepted). |
| **SO4 (Descriptive Attribution)** | Examine lag structure and relative feature contribution of typhoon, diesel, and import-cost shocks in shock-augmented models. | **RQ4:** What lag lengths and relative feature contributions do shock predictors exhibit? | Cross-correlation (CCF), ARIMAX exogenous coefficients, out-of-sample SHAP rankings, and typhoon-affected test subgroup MAE (descriptive only). |

---

## 2. Target Formulation, Windows & Zero-Leakage Protocol

- **Calendar Grid (`W-MON`):** Every week is indexed by its Monday (`week_start_date`).
- **Study Window:**
  - Exogenous predictors start: **`2023-07-24`** (4 full weeks before rice start so lags $t-1 \dots t-4$ are complete).
  - Target rice series: **171 Mondays** from **`2023-08-21`** to **`2026-11-23`** (covering week ending `2026-11-29`).
  - First valid forecast origin: **`2023-09-18`** (requires 4 prior weekly rice changes).
  - Last valid forecast origin: **`2026-11-02`** (predicting target week **`2026-11-23`**).
  - Candidate origin rows: **164** (~161 non-imputed targets).
  - **Initial Training Window:** **104 origins** (`2023-09-18` to `2025-09-08`), respecting the embargo below.
  - **Common Out-of-Sample Test Window:** **60 origins** (`2025-09-15` to `2026-11-02`, covering target weeks `2025-10-06` to `2026-11-23`), ensuring all models including 52-week Seasonal Naive are scored on the exact same weeks.
- **Direct 4-Week-Ahead Target:**
  - At Monday 08:00 PHT of forecast origin $t$, week $t$'s average price is not yet finalized; the last finalized observation is $y_{t-1}$.
  - Primary modeling target:
    $$\Delta y_t = y_{t+3} - y_{t-1}$$
  - Reconstructed price level:
    $$\hat{y}_{t+3} = y_{t-1} + \Delta \hat{y}_t$$
  - 4-week Naive Persistence baseline: $\Delta \hat{y}_t = 0$ ($\hat{y}_{t+3} = y_{t-1}$).
- **Publication "As-Of" Availability Rules ($I_t$):**
  1. **DA Local Well-Milled Rice (`local_rice_php_kg`):** Finalized weekly averages released up to week $t-1$.
  2. **DOE NCR Regular Diesel (`ncr_regular_diesel_price`):** Finalized pump reports up to week $t-1$.
  3. **PAGASA Cyclones (`typhoon_luzon_ncr_flag`, `typhoon_intensity_score`):** Completed Luzon/NCR impact records concluding on or before week $t-1$.
  4. **BSP USD–PHP Rate (`usd_php_weekly`):** Weekly mean of daily BSP reference rates finalized through Friday of week $t-1$.
  5. **World Bank Pink Sheet (`vietnam_5pct_usd_mt`):** If Monday $t$ falls on **days 1–7** of calendar month $M$, use **month $M-2$**; if Monday $t$ falls on **day 8 or later** of month $M$, use **month $M-1$** (verified against actual World Bank release dates).
- **Overlapping-Target Training Embargo:**
  - During expanding-window training at origin $t$, exclude any historical origin $s$ whose target week $s + 3\text{ weeks}$ has not closed prior to $t$ (i.e., require $s \le t - 4\text{ weeks}$).

---

## 3. Dataset Schemas & Imputation Rules

### 3.1 `data/processed/da_rice_weekly.csv` (Owner: Harold)
- Coverage: 171 rows (`2023-08-21` to `2026-11-23`; 168 Weekly PDFs + 3 imputed weeks).
- Columns: `week_start_date`, `local_rice_php_kg`, `rice_daily_imputed_flag`, `rice_ffill_flag`, `source_file`.
- Rules:
  - Fill 1 missing 2026 week from 2026 Daily Price Index *only after* verifying overlap agreement (`rice_daily_imputed_flag = 1`).
  - Fill 2 missing 2024 weeks via `ffill` only from the prior finalized week (`rice_ffill_flag = 1`; never linear interpolation).
  - **Exclude all 3 imputed target weeks when scoring forecast accuracy.**
  - Cross-check extracted series against PSA OpenSTAT NCR retail well-milled rice prices.

### 3.2 `data/processed/doe_diesel_weekly.csv` (Owner: Harold)
- Coverage: 175 rows (`2023-07-24` to `2026-11-23`).
- Columns: `week_start_date`, `doe_report_window`, `ncr_regular_diesel_price`, `diesel_ffill_flag`, `diesel_city_median_flag`.
- Rules: Regular Diesel NCR Common/Prevailing Price (₱/L) only (exclude Diesel Plus, gasoline, kerosene). Handle late-Feb 2024 3-day → 7-day header transition; `ffill` `2024-02-19` (`diesel_ffill_flag = 1`); replace any `#N/A` Common Price with NCR city median (`diesel_city_median_flag = 1`).

### 3.3 `data/processed/pagasa_cyclones_2023_2026.csv` & `weekly_typhoon_features.csv` (Owner: Lester)
- Coverage: 175 rows (`2023-07-24` to `2026-11-23`); storm log covers all PAR cyclones in window (including the 65 PAR storms from `2023-08-21` onward).
- `pagasa_cyclones_2023_2026.csv` columns: `year`, `cyclone_name`, `par_entry_date`, `par_exit_date`, `peak_category`, `landfall_or_impact_region`, `luzon_ncr_relevant`, `intensity_score`, `luzon_impact_start_date`, `luzon_impact_end_date`, `evidence_source`.
- `weekly_typhoon_features.csv` columns: `week_start_date`, `typhoon_luzon_ncr_flag`, `typhoon_intensity_score`, `active_cyclones`.
- Rules: `typhoon_luzon_ncr_flag = 1` ONLY if direct Luzon/NCR landfall (Regions I–V, CAR, NCR) per PAGASA Observed Landfalls, or TCWS No. 2+ in NCR/Central Luzon or documented Luzon highway/agricultural *Habagat* flooding per NDRRMC/DA bulletins. Intensity score (`0` = none, `1` = TD/TS, `2` = STS/TY, `3` = STY) kept separate; map actual Luzon impact dates to `W-MON` using `max(intensity_score)` on overlapping storms.

### 3.4 `data/processed/import_cost_weekly.csv` (Owner: Lester)
- Coverage: 175 rows (`2023-07-24` to `2026-11-23`), **zero missing values**.
- Columns: `week_start_date`, `usd_php_weekly`, `vietnam_5pct_usd_mt`, `wb_reference_month`, `import_cost_php_kg`.
- Formula: `import_cost_php_kg = (vietnam_5pct_usd_mt / 1000.0) * usd_php_weekly`, using `world_bank_available_month(week_start_date)` when joining at origin `t`.

### 3.5 `data/processed/master_weekly_dataset.csv` (Owner: Harold)
- One row per forecast origin `origin_date` (`2023-09-18` to `2026-11-02`, 164 rows) with `target_week_date` (`origin + 3w`), `last_finalized_week` (`origin - 1w`), `y_t_minus_1`, `y_target`, `delta_y_target`, `is_target_imputed`, the **18 predictor features**, and split indicator (`train_initial` vs. `test_60`).

---

## 4. Feature Set (18 Predictors) & 5-Variant Ablation Ladder

1. **Base (6 features):** 4 weekly rice price changes $\Delta y_{t-1}, \dots, \Delta y_{t-4}$ + 2 first-order yearly Fourier terms at origin $t$: $\sin(2\pi \cdot \text{week\_of\_year}/52.18)$ and $\cos(2\pi \cdot \text{week\_of\_year}/52.18)$.
2. **+Typhoon (4 features):** `typhoon_intensity_score` at lags $t-1, \dots, t-4$.
3. **+Diesel (4 features):** $\Delta \text{diesel}$ (₱/L week-over-week change) at lags $t-1, \dots, t-4$.
4. **+ImportCost (4 features):** $\Delta \text{import\_cost\_php\_kg}$ (₱/kg week-over-week change) at lags $t-1, \dots, t-4$.

**5-Variant Ablation Ladder** (evaluated for `ARIMAX + Fourier`, `Random Forest`, and `Gradient Boosting` under identical CV budgets and fixed random seeds):
1. `Base` (6)
2. `Base + Typhoon` (10)
3. `Base + Diesel` (10)
4. `Base + ImportCost` (10)
5. `Base + AllShocks` (18)

---

## 5. Policy Confounders (Delimitations Only — Not Modeled as Features)

- **EO No. 39 (Sept 5 – Oct 4, 2023):** Retail price ceilings (₱41/kg regular, ₱45/kg well-milled). Run a **post-EO 39 sensitivity check** comparing model weights/metrics with vs. without the Sept–Oct 2023 cap window.
- **EO No. 62 (Effective July 2024):** Reduced rice import tariffs from 35% to 15%.
- **2025–2026 Trade & Subsidy Interventions:** Verify exact official gazette dates for import suspensions, tariff adjustments, and ₱20/kg subsidized rice rollouts; log in Chapter 3 and inspect residuals around those dates.

---

## 6. Mandatory Course Rubric Compliance Checklist

- [ ] **Research Paper (PDF):** Official **ACM Conference Paper Template** (Review Submission Word format), **$\le 15$ pages total** (including abstract, figures, tables, references) *(pending Issue `#13`/`#14` final Word→PDF export; Ch. 1–2 and Sec. III/SO1 EDA drafted in `paper/`)*.
- [ ] **Front Matter:** Abstract written last (**150–200 words** covering problem, data, models, best numeric result, takeaway), **ACM CCS Concepts**, **4–6 Keywords**.
- [ ] **Exact 6-Section Outline:** *(Ch. 1–2 drafted in `paper/acm_rice_price_forecasting_ch1_ch2.md`; Sec. III & IV.1 drafted in `paper/sec3_methodology_and_so1_eda.md`)*
  - `I. Introduction (Business Understanding)`
  - `II. Review of Related Literature` (**$\ge 15$ peer-reviewed scholarly studies, 2022–2026**, grouped by **theme** not author)
  - `III. Methodology` (CRISP-DM pipeline figure, Data Understanding, Data Prep, Modeling + **hyperparameter tuning table**, Tools/versions/seeds + why Python vs. R/WEKA/KNIME/AutoML, Evaluation Design, Ethical Considerations + **AI tool disclosure**)
  - `IV. Results and Discussion` (Open each subsection with 1-sentence finding; baseline vs. models with **spread over folds/seeds**; **error/residual analysis**; **hyperparameter sensitivity + post-EO 39 sensitivity**; literature comparison; business success criteria check; plain limitations)
  - `V. Conclusion and Recommendations` (1-sentence answer per objective; **deployment & monitoring plan** with retraining/drift checks/owners; 2–3 future research directions; **no new results and no new sources**)
  - `VI. References` (Strict **APA 7th Edition**, cite only what was read and used)
- [ ] **Presentation Slides:** **16–20 slides** (PPTX or PDF) highlighting core study points *(pending Issue `#15`)*.
- [x] **Reproducibility Package:** Public GitHub repo (`benhrnndz/rice-price-forecasting-ncr`) with 4 verified end-to-end submission notebooks (`notebooks/01`–`04`, 27 code cells, 0 errors), modular `src/` pipeline scripts, pinned `requirements-lock.txt` (`Python 3.13.16`, seeds `42, 102, 202, 302, 402`), official public dataset links in `README.md` & `data/raw/README.md`, and `15/15` passing pure-stdlib CI zero-leakage unit tests.
