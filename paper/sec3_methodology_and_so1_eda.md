# Section III (Methodology) & Section IV.1 (SO1 Exploratory Data Analysis)

> **Draft Owner:** Harold (Member A — Data Engineering & EDA Lead) | **GitHub Issue:** `#11`  
> **Integration Note for Myrson (`#14`):** Subsection numbers match `paper/acm_rice_price_forecasting_ch1_ch2.md` 1-to-1 for direct drop-in assembly into the ACM Conference Paper Word template. All figures are exported at 300 DPI under `outputs/figures/` and all exact tables under `outputs/tables/`.

---

# III. METHODOLOGY (DATA UNDERSTANDING, DATA PREPARATION, MODELING)

## 3.1 Research Design

This study employs a quantitative, experimental time-series forecasting design structured around the Cross-Industry Standard Process for Data Mining (CRISP-DM) lifecycle (Figure 1, `outputs/figures/sec3_crispdm_pipeline.png`). Rather than predicting raw retail price levels recursively—which compounds multi-step estimation error—the study formulates a **direct 4-week-ahead price-change target** anchored to a canonical Monday (`W-MON`) weekly calendar grid. At Monday 08:00 PHT of each forecast origin week $t$, the current week's Department of Agriculture (DA) retail price average has not yet closed; thus, the newest finalized observation in the information set $\mathcal{I}_t$ is week $t-1$ ($y_{t-1}$). Every model predicts the cumulative 4-week retail price change from week $t-1$ to target week $t+3$:

$$\Delta y_t = y_{t+3} - y_{t-1}, \qquad \hat{y}_{t+3} = y_{t-1} + \widehat{\Delta y}_t.$$

To eliminate temporal look-ahead bias, the pipeline enforces two strict zero-leakage guarantees verified by automated continuous-integration tests (`tests/test_zero_leakage.py`): (1) **as-of publication cutoffs**, restricting every predictor feature at origin $t$ to finalized records from weeks $t-1$ through $t-4$ (with an explicit month $M-2$/$M-1$ publication lag for World Bank commodity quotes); and (2) an **overlapping-target training embargo** ($s \le t - 4\text{ weeks}$), ensuring that no historical training origin $s$ whose target week $s+3$ remains open at origin $t$ ever enters model training or hyperparameter tuning.

![Figure 1: CRISP-DM End-to-End Zero-Leakage Data Engineering, Walk-Forward Modeling & Evaluation Pipeline](../outputs/figures/sec3_crispdm_pipeline.png)

*Figure 1.* End-to-end CRISP-DM workflow mapping the four audited public-sector data sources, Monday-anchored (`W-MON`) as-of alignment, 18-feature master dataset, $s \le t-4$ embargoed walk-forward 5-variant ablation, HLN-DM / TreeSHAP / post-EO 39 verification, and weekly deployment governance.

---

## 3.2 Data Understanding

Four authoritative public-sector and multilateral data series were audited and ingested into the reproducible repository (Table 1). To ensure complete lag vectors ($t-1 \dots t-4$) from the first rice observation onward, all three exogenous series begin four weeks earlier on **July 24, 2023** (**175 Mondays** through **November 23, 2026**), whereas the target rice series spans **171 Mondays** from **August 21, 2023** to **November 23, 2026**.

**Table 1. Summary of Primary Target and Exogenous Data Sources Audited (2023–2026)**

| Dataset & Source | Frequency & Coverage | Validated Records | Imputation / Quality Audit | Validation Benchmark |
|---|---|---|---|---|
| **Local Well-Milled Rice** (`da_rice_weekly.csv`, DA Bantay Presyo NCR) | `W-MON`, 171 weeks (`2023-08-21` – `2026-11-23`) | 168 Weekly PDFs (69 digital + 99 visually verified OCR) | 3 imputed weeks (1.75%): 1 Daily-Index reconstruction (`2026-11-02`, overlap MAE = ₱0.007/kg); 2 strict forward-fill (`2024-05-27`, `2024-06-03`) | PSA OpenSTAT NCR monthly cross-check (`n = 40` months: $r = 0.7322$ full; $r = 0.8412$ post-EO 39) |
| **NCR Regular Diesel** (`doe_diesel_weekly.csv`, DOE OIMB Prevailing Pump Reports) | `W-MON`, 175 weeks (`2023-07-24` – `2026-11-23`) | 173 digital PDFs (incl. 2 CMS-recovered Feb 2024 PDFs) | 5 Mar–Apr 2024 `#N/A` common-price weeks replaced via NCR city median; 2 strict forward-fill (`2025-05-26`, `2025-06-02`) | City-median vs. official common price (`n = 168` overlap: $r = 0.9947$, MAE = ₱1.33/L) |
| **Luzon/NCR Typhoons** (`pagasa_cyclones_2023_2026.csv`, `weekly_typhoon_features.csv`, PAGASA / NDRRMC / DA) | `W-MON`, 175 weeks (`2023-07-24` – `2026-11-23`) | 67 PAR cyclones audited (2 lead-in + 65 from `2023-08-21`); 33 Luzon/NCR-relevant | 0 missing values; 35 storm-weeks across `2023-07-24`–`2026-11-23` (10 TD/TS score 1; 14 STS/TY score 2; 9 STY score 3) | Cross-verified against PAGASA Observed Landfalls, TCWS No. 2+ records, and NDRRMC/DA bulletins |
| **Landed Import-Cost Proxy** (`import_cost_weekly.csv`, World Bank Pink Sheet + BIS `WS_XRU`) | `W-MON`, 175 weeks (`2023-07-24` – `2026-11-23`) | 857 daily PHP/USD trading observations (3–5 days/week); monthly Vietnam 5% Broken Rice | 0 missing values; strict World Bank release-lag rule (days 1–7 → $M-2$; day 8+ → $M-1$) | Official BIS `D.PH.PHP.A` daily series used because `bsp.gov.ph` blocks automated clients via HTTP 403 WAF; identical currency parity |

Key source-audit findings directly informed preparation and delimitations: (1) DA Bantay Presyo shifted from scanned image PDFs in 2023–2024 (99 files) to digital PDFs in 2025–2026 (69 files), requiring a two-stage OCR parser (`pypdfium2` + `rapidocr-onnxruntime`) followed by 100% visual verification of flagged rows; (2) during Executive Order No. 39 (September 5–October 4, 2023), DA retail prices compressed abruptly toward the mandated ₱45/kg ceiling while monthly PSA OpenSTAT averages adjusted more gradually, explaining the rise in DA–PSA correlation from $r = 0.7322$ (full 40 months) to $r = 0.8412$ post-EO 39; and (3) DOE regular diesel prices exhibited an extreme 2026 supply shock (reaching ₱153.70/L in 2026 compared to a 2024–2025 mean of ₱55–57/L), testing whether severe fuel volatility passes through to local rice prices within four weeks.

---

## 3.3 Data Preparation

All four processed series were aligned onto the canonical `W-MON` grid (`src/data/build_master.py`) to construct `data/processed/master_weekly_dataset.csv`, containing **164 candidate forecast origins** from **September 18, 2023** (`FIRST_ORIGIN`, requiring four prior weekly rice observations) to **November 2, 2026** (`LAST_ORIGIN`, targeting `2026-11-23`). Preparation followed four strict rules:

1. **Non-Leaking Imputation & Scoring Exclusion:** Missing weekly observations were never filled via linear interpolation (which leaks future values). The two absent 2024 DA rice weeks (`2024-05-27`, `2024-06-03`) and two absent 2025 DOE diesel weeks (`2025-05-26`, `2025-06-02`) were strictly forward-filled from the immediately preceding finalized Monday (`*_ffill_flag = 1`). The single absent 2026 DA weekly report (`2026-11-02`) was reconstructed from the 2026 DA Daily Price Index (`rice_daily_imputed_flag = 1`) only after verifying agreement across overlapping weeks (MAE = ₱0.007/kg, max difference = ₱0.01/kg). Crucially, all three origins whose target week is imputed (`2024-05-06`, `2024-05-13` in training; `2026-10-12` in test) are **excluded from model training targets and out-of-sample error scoring** (`n = 59` scored test origins), while remaining available as historical lag inputs.
2. **Stationary Feature Transformations & Exact 18 Predictors:** Because raw rice, diesel, and import-cost levels are non-stationary (Section 4.1), continuous predictors enter as week-over-week first differences ($\Delta x_{t-k} = x_{t-k} - x_{t-k-1}$) strictly at finalized lags $k \in \{1, 2, 3, 4\}$:
   - **Base (6 features):** Four lagged weekly rice price changes (`delta_y_lag1`..`delta_y_lag4`) plus two deterministic first-order yearly Fourier seasonality terms evaluated at origin $t$: $\sin(2\pi \cdot w_t / 52.18)$ and $\cos(2\pi \cdot w_t / 52.18)$, where $w_t$ is the ISO week of year (`fourier_sin_1`, `fourier_cos_1`).
   - **+Typhoon (4 features):** Weekly maximum Luzon/NCR cyclone intensity score (`0` = none, `1` = TD/TS, `2` = STS/TY, `3` = STY) at lags $t-1 \dots t-4$ (`typhoon_score_lag1`..`typhoon_score_lag4`).
   - **+Diesel (4 features):** Lagged week-over-week NCR regular diesel changes in ₱/L (`delta_diesel_lag1`..`delta_diesel_lag4`).
   - **+ImportCost (4 features):** Lagged week-over-week peso-adjusted Vietnam 5% broken rice proxy changes in ₱/kg, computed as $(\text{Vietnam 5\% USD/MT} / 1000) \times \text{USD–PHP}$ under the strict `M-2`/`M-1` World Bank release-lag cutoff (`delta_import_cost_lag1`..`delta_import_cost_lag4`).
3. **Single Initial Boundary Cell Treatment:** Because DA rice data begin on `2023-08-21` (no `2023-08-14` bulletin exists), `delta_y_lag4` at the single earliest origin `2023-09-18` is assigned a neutral zero-change prior (`0.0`) and transparently flagged via `delta_y_lag4_boundary_flag = 1` (`0` on all other 163 rows). This preserves the locked 164-origin grid with **zero missing values across all `164 × 18 = 2,952` predictor cells** and zero future leakage.
4. **Chronological Split & Expanding Embargo:** The 164 origins are partitioned chronologically into **104 initial training origins** (`2023-09-18` – `2025-09-08`, 102 non-imputed) and a **60-origin common out-of-sample test window** (`2025-09-15` – `2026-11-02`, covering target weeks `2025-10-06` – `2026-11-23`; **59 scored non-imputed origins**). This common window guarantees that every model—including the 52-week Seasonal Naive baseline—is evaluated on identical calendar weeks. At every test origin $t$, the expanding training set retains only origins $s \le t - 4\text{ weeks}$ with non-imputed targets (ranging from **99 to 158 training rows**).

---

## 3.4 Modeling

### 3.4.1 Baselines, Model Families, and 5-Variant Ablation Ladder

To answer SO2 and SO3 cleanly without confounding model complexity with feature availability, all experiments follow a **5-variant component ablation ladder**—**`Base`** (6 features), **`Base+Typhoon`** (10), **`Base+Diesel`** (10), **`Base+ImportCost`** (10), and **`Base+AllShocks`** (18)—evaluated across three model families against two parameter-free benchmarks:

- **Benchmarks:** (1) **4-Week Naive Persistence** ($\widehat{\Delta y}_t = 0$, i.e., $\hat{y}_{t+3} = y_{t-1}$), representing a strong random-walk baseline; and (2) **52-Week Seasonal Naive** ($\hat{y}_{t+3} = y_{t-49}$), carrying forward the observed price from the exact same calendar week one year prior.
- **Classical Time Series (`ARIMAX + Fourier`):** State-space `SARIMAX(p, d, q)` fitted on the contiguous weekly origin series up to $t-4\text{ weeks}$ (with imputed training targets masked as `NaN` so the Kalman filter omits them without distorting lag spacing), exogenous regressors standardized strictly within each training fold (`StandardScaler` fit on training rows only), and forecasted 4 steps across the embargo gap using strictly finalized exogenous vectors $[X_{t-3}, X_{t-2}, X_{t-1}, X_t]$.
- **Tree-Based Machine Learning (`Random Forest` and `Gradient Boosting`):** Scikit-learn `RandomForestRegressor` (bagged variance-reducing ensembles) and `GradientBoostingRegressor` (sequential residual-boosting ensembles with `subsample = 0.8`), trained directly on embargoed non-imputed tabular rows $(X_s, \Delta y_s)$ and averaged across **five fixed random seeds** `(42, 102, 202, 302, 402)` to quantify stochastic seed stability.

### 3.4.2 Equal-Budget Hyperparameter Tuning Protocol

To prevent unfair tuning bias across classical and ML families, every family was allocated an **identical budget of 12 candidate configurations** (`HYPERPARAM_GRIDS` in `src/models/walk_forward.py`), tuned **strictly inside `train_initial` ($\le \text{2025-09-08}$)** via **3-fold embargoed expanding inner cross-validation** (`val_size = 12` weeks per fold, enforcing $s \le v_{\text{start}} - 4\text{ weeks}$; 180 total tuning evaluations across 3 families × 5 variants × 12 configs). Table 2 reports the search grid and winning lowest inner-CV MAE configuration selected prior to touching the 60-origin test window.

**Table 2. Equal 12-Configuration Hyperparameter Search Space and Selected Inner-CV Configurations**

| Model Family | 12-Config Search Grid | Selected Winning Configs (Inner-CV MAE ± Fold SD, ₱/kg) |
|---|---|---|
| **ARIMAX + Fourier** (`SARIMAX`) | `order=(p,0,q)` for $p \in \{0,1,2,3\}, q \in \{0,1\}$ (8) + `order=(p,1,q)` for $p \in \{0,1\}, q \in \{0,1\}$ (4); `trend='c'` if $d=0$ else `'n'` | `Base`: `(0,0,1)` (`0.280 ± 0.116`); `+Typhoon`: `(2,0,0)` (`0.382 ± 0.194`); `+Diesel`: `(0,0,1)` (`0.335 ± 0.146`); `+ImportCost`: `(3,0,0)` (`0.341 ± 0.119`); `+AllShocks`: `(3,0,1)` (`0.419 ± 0.142`) |
| **Random Forest** (`RandomForestRegressor`) | `n_estimators=300`, `max_depth` $\in \{3, 5, \text{None}\}$, `min_samples_leaf` $\in \{2, 5\}$, `max_features` $\in \{\text{sqrt}, 0.7\}$ | `Base`: `d=3, leaf=2, mf=sqrt` (`0.276 ± 0.120`); `+Typhoon`: `d=5, leaf=5, mf=0.7` (`0.294 ± 0.118`); `+Diesel`: `d=3, leaf=2, mf=sqrt` (`0.283 ± 0.128`); `+ImportCost`: `d=3, leaf=2, mf=sqrt` (`0.308 ± 0.129`); `+AllShocks`: `d=None, leaf=2, mf=0.7` (`0.321 ± 0.123`) |
| **Gradient Boosting** (`GradientBoostingRegressor`) | `n_estimators` $\in \{50, 100\}$, `learning_rate` $\in \{0.03, 0.10\}$, `max_depth` $\in \{2, 3, 4\}$, `min_samples_leaf=5`, `subsample=0.8` | `Base`: `n=50, lr=0.03, d=2` (`0.299 ± 0.132`); `+Typhoon`: `n=100, lr=0.03, d=2` (`0.336 ± 0.139`); `+Diesel`: `n=50, lr=0.03, d=2` (`0.338 ± 0.124`); `+ImportCost`: `n=50, lr=0.03, d=3` (`0.330 ± 0.129`); `+AllShocks`: `n=50, lr=0.03, d=4` (`0.376 ± 0.111`) |

### 3.4.3 Tools, Environment, and Platform Justification

All ingestion, OCR, statistical testing, modeling, and visualization were implemented in **Python 3.13.16** using `pandas 3.1.2`, `numpy 2.5.5`, `scipy 1.18.1`, `statsmodels 0.15.0`, `scikit-learn 1.10.0`, `shap 0.54.1`, `pdfplumber`, `pypdfium2`, `rapidocr-onnxruntime`, `matplotlib 3.11.2`, and `seaborn 0.13.2`, with fixed random seeds `(42, 102, 202, 302, 402)` and automated pure-stdlib `unittest` CI checks on GitHub Actions. Python was chosen over **R** (which excels at classical econometrics via `fable`/`forecast` but lacks unified production-grade PDF OCR and TreeSHAP workflows in one stack), **WEKA** and **KNIME** (GUI-driven tools poorly suited for programmatic `W-MON` publication-lag guards, custom overlapping-target embargoes, and Git-tracked CI unit tests), and **AutoML** platforms (black-box tuning budgets that violate controlled equal-budget ablation and risk silent temporal leakage).

---

## 3.5 Evaluation Design

Forecast accuracy is scored exclusively on the **59 non-imputed test origins** using five complementary metrics: Mean Absolute Error (**MAE**, primary decision metric in ₱/kg), Root Mean Squared Error (**RMSE**, penalizing large spike misses), Mean Absolute Percentage Error (**MAPE**, %), Mean Absolute Scaled Error (**MASE**, scaled by the in-sample 4-week persistence MAE of **₱0.6848/kg** across the 102 non-imputed `train_initial` origins), and **% MAE Reduction vs. Naive Persistence**. Metric spread is reported across three dimensions: 5 fixed random seeds, 3 inner-CV folds, and 3 chronological test blocks (~20 weeks each).

Statistical superiority is evaluated via the **one-sided Harvey–Leybourne–Newbold modified Diebold–Mariano (HLN-DM) test** ($\alpha = 0.05$) on absolute-error loss differentials ($d_t = |e_{\text{bench},t}| - |e_{\text{cand},t}|$) with Bartlett/Newey–West HAC variance up to lag $h-1 = 3$ to account for serial correlation induced by 4-week overlapping forecasts. Per SO3, a shock-augmented variant is deemed practically and statistically superior over its same-family `Base` model **only if** it achieves both **$\ge 5.0\%$ MAE reduction vs. `Base`** and **HLN-DM $p < 0.05$**; a null improvement is explicitly accepted and reported without post-hoc retuning.

Descriptive attribution (SO4) combines bivariate **Cross-Correlation Functions (CCF, lags 1–8)**, **standardized ARIMAX exogenous coefficients (95% CIs)**, strictly **out-of-sample TreeSHAP** (computed per test origin on embargoed training fits across all 59 origins × 5 seeds), and **typhoon-affected (`n = 25`) vs. non-typhoon (`n = 34`) subgroup MAE**. Robustness is further verified via (1) **hyperparameter sensitivity curves** across all 12 locked configurations per family and (2) a **post-EO 39 training sensitivity check** that drops the initial 7 origins (`2023-09-18` – `2023-10-30`) whose lags or targets overlap the September 5–October 4, 2023 price ceiling window, beginning training at `2023-11-06` while scoring on the identical 59 test origins.

---

## 3.6 Ethical Considerations and AI Tool Disclosure

All datasets originate from public-domain official government and multilateral agencies (DA, DOE, PAGASA, NDRRMC, PSA, World Bank, BIS) containing aggregate market, weather, and macroeconomic records with **zero personally identifiable information (PII)**. Potential ethical risks include over-interpreting descriptive correlations as causal policy effects or using noisy forecasts for speculative hoarding; accordingly, all SO4 shock metrics are framed strictly as associative diagnostics, imputed weeks are explicitly flagged and excluded from scoring, and outputs are scoped for public food-security monitoring and procurement planning rather than automated trading.

**AI Tool Disclosure:** In accordance with course academic integrity guidelines, AI coding assistants were used to accelerate boilerplate script scaffolding, OCR parsing verification, documentation formatting, and unit-test generation. All research design specifications, empirical modeling rules, data verifications, statistical interpretations, and final academic claims were audited, executed, and verified directly by the student authors against primary official source files and reproducible repository outputs.

---

# IV. RESULTS AND DISCUSSION (SO1 EXPLORATORY DATA ANALYSIS)

## 4.1 Historical Behavior of Metro Manila Local Well-Milled Rice Prices (SO1 / RQ1)

**Key Finding:** *Weekly Metro Manila local well-milled rice prices from August 21, 2023 to November 23, 2026 are strongly non-stationary in levels with dominant trend ($F_T = 0.9459$) and annual harvest seasonality ($F_S = 0.7793$), become strictly stationary after week-over-week first differencing ($p = 0.0001$), and exhibit high short-run autocorrelation that justifies both our differenced target formulation and yearly Fourier terms.*

Across the 171 study Mondays (168 observed DA weekly bulletins + 3 imputed weeks; 98.25% native completeness), Metro Manila local well-milled rice averaged **₱47.84/kg** (SD = ₱2.98/kg, median = ₱48.42/kg, IQR = ₱5.21/kg), spanning a ₱10.21/kg range from a **₱42.23/kg** trough in late 2025 to a **₱52.44/kg** peak in early 2024 (Figure 2, `outputs/figures/so1_price_trend_and_policy.png`). Yearly averages trace three clear market regimes: elevated post-EO 39 prices in late 2023 (mean ₱48.12/kg) and 2024 (mean ₱50.62/kg) preceding and immediately following the July 2024 EO No. 62 tariff cut from 35% to 15%; sustained disinflation across 2025 (mean ₱44.47/kg, bottoming at ₱42.23/kg during the Q4 2025 main wet-season harvest); and a sharp dry-season rebound during Q1–Q2 2026 (mean ₱48.33/kg, peaking at ₱50.61/kg).

Robust STL decomposition (`period = 52`, Figure 3, `outputs/figures/so1_stl_decomposition.png`) confirms that retail price variance is governed by both a persistent multi-year trend (**$F_T = 0.9459$**, moving between ₱43.78 and ₱51.11/kg) and strong recurring annual harvest seasonality (**$F_S = 0.7793$**, amplitude = ₱5.25/kg, residual SD = ₱0.63/kg). Monthly seasonal effects (Figure 4, `outputs/figures/so1_seasonality_and_target_dist.png`) peak in **April (+₱1.34/kg)** during the pre-dry-harvest lean period and trough in **October (−₱1.26/kg)** during the main wet-season harvest—closely corroborating prior Philippine seasonal harvest patterns (Bathan et al., 2025; Bathan, 2026).

**Table 3. Stationarity (ADF & KPSS) and Autocorrelation Diagnostics Across Price Transformations (SO1)**

| Series | $n$ | ADF Stat ($p$-value) | KPSS Stat ($p$-value) | Stationarity Verdict ($\alpha = 0.05$) | ACF Lag 1 | ACF Lag 4 | Ljung–Box $Q(12)$ $p$-value |
|---|---:|---:|---:|---|---:|---:|---:|
| Price Level ($y_t$, ₱/kg) | 171 | $-1.649$ ($0.4575$) | $0.571$ ($0.0257$) | **Non-Stationary** | $0.9797$ | $0.8963$ | $< 10^{-300}$ |
| 1-Week Change ($\Delta_1 y_t$) | 170 | $-4.568$ ($0.0001$) | $0.150$ ($>0.10$) | **Stationary** | $0.3716$ | $0.0893$ | $0.0003$ |
| 4-Week Target ($\Delta_4 y_t = y_{t+3}-y_{t-1}$) | 164 | $-2.558$ ($0.1019$) | $0.201$ ($>0.10$) | **Weak Persistence (Overlap)** | $0.9018$ | $0.4895$ | $< 10^{-89}$ |

Joint ADF and KPSS tests (Table 3) confirm that raw retail price levels are definitively **non-stationary** (ADF fails to reject unit root at $p = 0.4575$; KPSS rejects level stationarity at $p = 0.0257$), with near-unit-root autocorrelation ($\text{ACF}_1 = 0.9797$, Figure 5, `outputs/figures/so1_acf_pacf.png`). First-differencing ($\Delta_1 y_t$, mean = −₱0.013/kg, SD = ₱0.530/kg) achieves strict stationarity (ADF $p = 0.0001$, KPSS $p > 0.10$) while preserving significant short-run momentum ($\text{ACF}_1 = 0.3716$, Ljung–Box $Q(4) = 29.77, p < 10^{-5}$), directly justifying the inclusion of `delta_y_lag1`..`delta_y_lag4` as stationary Base predictors. Finally, the direct 4-week target $\Delta_4 y_t$ exhibits high lag-1 autocorrelation ($\text{ACF}_1 = 0.9018$) due to 3-week overlapping target horizons, validating our mandatory $s \le t - 4\text{ weeks}$ training embargo and HAC-corrected HLN-DM test. Zero outliers appeared in price levels, whereas 13 extreme weekly jumps and 18 extreme 4-week swings clustered around the EO 39 ceiling shock (Sept–Nov 2023) and the Q1–Q2 2026 rally—retained intentionally so models learn genuine regime transitions rather than artificially smoothed series.

![Figure 2: Weekly Metro Manila Local Well-Milled Rice Retail Prices and Policy Regimes](../outputs/figures/so1_price_trend_and_policy.png)

*Figure 2.* Weekly Metro Manila local well-milled rice retail prices (August 21, 2023–November 23, 2026; 171 Mondays) annotated with EO No. 39, EO No. 62, and flagged imputed weeks.

![Figure 3: Robust STL Decomposition of Weekly Metro Manila Local Well-Milled Rice Prices](../outputs/figures/so1_stl_decomposition.png)

*Figure 3.* Robust STL decomposition (`period = 52`) isolating multi-year trend ($F_T = 0.9459$), annual harvest seasonality ($F_S = 0.7793$), and stochastic residuals ($\text{SD} = \text{₱}0.63/\text{kg}$).

![Figure 4: Monthly Harvest Seasonality Profile and Price-Change Distributions](../outputs/figures/so1_seasonality_and_target_dist.png)

*Figure 4.* Monthly seasonal price profile (April lean-season peak +₱1.34/kg vs. October wet-harvest trough −₱1.26/kg) alongside 1-week and 4-week price-change distributions.

![Figure 5: ACF and PACF Diagnostics Across Price Transformations](../outputs/figures/so1_acf_pacf.png)

*Figure 5.* Autocorrelation (ACF) and partial autocorrelation (PACF) functions across raw price levels $P(t)$, 1-week differences $\Delta_1 P(t)$, and overlapping 4-week targets $y(t+3)$.
