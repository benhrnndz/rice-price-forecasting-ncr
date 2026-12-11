# 4-Week-Ahead Retail Price Forecasting of Local Well-Milled Rice in Metro Manila Using Classical Time-Series and Machine Learning Models with Lagged Supply and Cost Shocks

*Data Science Project Proposal — BSIT 3-5 (CRISP-DM Framework)*

**Group 2 — BSIT 3-5**

*[Author Names, Institution Affiliation, and Contact Information Placeholder]*

**ABSTRACT**

Retail price volatility in staple rice disproportionately strains low-income households in Metro Manila, a rice-deficit urban center reliant on inter-regional supply. While the Department of Agriculture (DA) Bantay Presyo bulletins track contemporaneous weekly prices, planners lack validated multi-week forward estimates. This study proposes a direct 4-week-ahead forecasting framework (y(t+3) = P(t+3) − P(t−1)) for weekly Metro Manila local well-milled rice prices from August 21, 2023 to November 23, 2026 (171 Mondays; 168 non-imputed records). Following CRISP-DM under strict Monday 08:00 PHT data-availability rules and an s ≤ t−4 overlapping-target embargo, the pipeline benchmarks ARIMA/ARIMAX with yearly Fourier terms, Random Forest, and Gradient Boosting across five ablation variants (Base, +Typhoon, +Diesel, +ImportCost, and +AllShocks) against 4-week naive persistence and 52-week seasonal naive baselines over 60 walk-forward test origins. Forecast accuracy is evaluated via MAE, RMSE, MAPE, MASE, one-sided Harvey–Leybourne–Newbold Diebold–Mariano tests (p < 0.05), a ≥ 5.0% MAE reduction threshold, and SHAP diagnostics. Sections I and II present the business understanding and literature review, Section III details the zero-leakage methodology, Section IV reports the forecasting and ablation results, and Section V concludes with deployment recommendations.

**CCS CONCEPTS:** • Computing methodologies → Machine learning; • Applied computing → Economics; • Mathematics of computing → Time series analysis.

**Additional Keywords and Phrases:** rice price forecasting, Metro Manila, time-series analysis, ARIMAX, machine learning, exogenous shocks, walk-forward validation

**ACM Reference Format:  
**Group 2 (BSIT 3-5). 2026. 4-Week-Ahead Retail Price Forecasting of Local Well-Milled Rice in Metro Manila Using Classical Time-Series and Machine Learning Models with Lagged Supply and Cost Shocks. [Course / Venue Placeholder], 15 pages.

# I. INTRODUCTION (BUSINESS UNDERSTANDING)

## 1.1 Background of the Study

Metro Manila is a rice-deficit urban center reliant on inter-regional supply, making retail rice price stability essential for low-income household food budgets (Philippine Statistics Authority [PSA], 2023; Camba, 2026). Local well-milled rice prices exhibit strong persistence, harvest seasonality, and structural shifts from policies such as Executive Order No. 39 and Executive Order No. 62 (Bathan et al., 2025; Bathan, 2026; Executive Order No. 39, 2023; Executive Order No. 62, 2024).

While the Department of Agriculture (DA) Bantay Presyo tracks current weekly retail prices, 4-week-ahead forecasting supports proactive supply, buffer-stock, and procurement planning. Specifically, forecasting models can integrate historical price behavior with lagged external pressures from Luzon typhoons, diesel transport costs, and peso-adjusted international rice benchmarks that reflect import-cost pressures (Yuen et al., 2024; Antonio et al., 2024; Ilembo, 2026).

However, strong autoregressive persistence makes naive baselines difficult to beat, while external shocks transmit unevenly across multi-week horizons (Duyapat, 2025; Tuzahra & Sulistyono, 2026). Accordingly, this study evaluates whether lagged typhoon, diesel, and import-cost indicators improve direct 4-week-ahead forecasts (y(t+3) = P(t+3) − P(t−1)) of Metro Manila local well-milled rice (2023–2026) over price-only baselines.

## 1.2 Statement of the Problem

While weekly price monitoring bulletins such as the Department of Agriculture’s Bantay Presyo track current retail prices, market monitors and supply planners lack multi-week forward estimates, and it remains uncertain whether incorporating external shock indicators improves 4-week-ahead forecasts beyond historical rice price persistence alone. Accordingly, this study addresses the following overarching business question:

*How accurately can weekly retail prices of local well-milled rice in Metro Manila be forecasted four weeks ahead (y(t+3) = P(t+3) − P(t−1)) to support proactive supply, buffer-stock, and procurement planning, and do external typhoon, diesel, and import-cost shocks add meaningful predictive value beyond price history alone?*

To answer this question, the study investigates four specific data analytics questions:

-   **RQ1 (Historical Price Behavior):** How have weekly retail prices of local well-milled rice in Metro Manila behaved from August 21, 2023 to November 23, 2026 in terms of trend, annual harvest seasonality, stationarity, and autocorrelation?

-   **RQ2 (Price-Only Model Benchmarking):** How accurately do price-history-only classical models (ARIMA with yearly Fourier terms) and tree-based machine learning models (Random Forest and Gradient Boosting) forecast Metro Manila local well-milled rice prices four weeks ahead compared to 4-week naive persistence (P̂(t+3) = P(t−1)) and 52-week seasonal naive baselines on a common walk-forward test window?

-   **RQ3 (Exogenous Shock Ablation):** Does incorporating lagged Luzon/NCR typhoon, NCR regular diesel, and peso-adjusted import-cost shock indicators—individually (+Typhoon, +Diesel, +ImportCost) or combined (+AllShocks)—improve 4-week-ahead forecast accuracy over price-history-only models, evaluated via the one-sided Harvey–Leybourne–Newbold Diebold–Mariano (HLN-DM) test at p < 0.05 and a ≥ 5.0% MAE reduction threshold?

-   **RQ4 (Lag Structure and Feature Contribution):** What lag lengths (t−1 to t−4) and relative feature contributions do typhoon, diesel price, and import-cost shock indicators exhibit within the shock-augmented models when predicting 4-week-ahead local rice price changes?

## 1.3 Objectives of the Study

**General Objective:** This study aims to develop and evaluate a direct 4-week-ahead forecasting framework (y(t+3) = P(t+3) − P(t−1)) for weekly retail prices of local well-milled rice in Metro Manila from August 21, 2023 to November 23, 2026, and to determine whether incorporating lagged typhoon, diesel, and import-cost shock indicators improves forecasting accuracy over price-only baselines under zero-leakage validation to support proactive supply, buffer-stock, and procurement planning.

Specifically, the study seeks to accomplish the following objectives:

-   **SO1 (Historical Price Behavior):** Characterize the trend, annual harvest seasonality, stationarity, and autocorrelation of weekly Metro Manila local well-milled rice prices from August 21, 2023 to November 23, 2026, verified by completed time-series decomposition, Augmented Dickey–Fuller (ADF) and Kwiatkowski–Phillips–Schmidt–Shin (KPSS) stationarity tests (α = 0.05), and ACF/PACF diagnostics across all 168 verified weekly records.

-   **SO2 (Price-Only Model Benchmarking):** Benchmark price-history-only classical models (ARIMA with yearly Fourier terms) and tree-based machine learning models (Random Forest and Gradient Boosting) against 4-week naive persistence (P̂(t+3) = P(t−1)) and 52-week seasonal naive baselines, evaluated via reproducible MAE, RMSE, MAPE, MASE, and % MAE Reduction scores across the 60-origin walk-forward test window (September 15, 2025 – November 2, 2026) under an s ≤ t−4 embargo and excluding imputed target weeks.

-   **SO3 (Exogenous Shock Ablation):** Evaluate whether adding lagged Luzon/NCR typhoon, NCR regular diesel, and peso-adjusted import-cost shock indicators individually (+Typhoon, +Diesel, +ImportCost) and combined (+AllShocks) improves 4-week-ahead forecast accuracy over price-only models under equal tuning budgets, tested using the one-sided Harvey–Leybourne–Newbold Diebold–Mariano (HLN-DM) test (p < 0.05) and a ≥ 5.0% MAE reduction threshold, while explicitly accepting a null result if these thresholds are not met.

-   **SO4 (Lag Structure and Feature Contribution):** Examine the lag lengths (t−1 to t−4) and relative feature contributions of typhoon, diesel, and import-cost shock indicators within the shock-augmented models, evidenced by complete cross-correlation function (CCF) profiles, ARIMAX coefficients, out-of-sample SHAP rankings, and subgroup MAE on typhoon-affected test origins (max(k=1..4) TyphoonFlag(t−k) = 1, reporting the exact count n).

## 1.4 Scope and Delimitations

**Scope:** This study covers weekly retail prices of local well-milled rice in Metro Manila from the Department of Agriculture’s Bantay Presyo bulletins, comprising 168 non-imputed weekly records across 171 Mondays (August 21, 2023 – November 23, 2026), supported by an exogenous feature buffer beginning July 24, 2023. The price series is paired with three lagged exogenous indicator sets (lags t−1 to t−4, aligned as of Monday 08:00 PHT): (1) Luzon and NCR typhoon storm flags (0/1) and intensity ratings (0–3) compiled from PAGASA, NDRRMC, and DA bulletins; (2) NCR regular diesel pump prices (₱/L) from the Department of Energy (DOE); and (3) a weekly landed import-cost proxy (₱/kg) derived from Bangko Sentral ng Pilipinas (BSP) USD–PHP exchange rates and World Bank Vietnam 5% broken rice quotes. This structure yields 164 candidate forecast origins, partitioned into 104 initial expanding training origins and 60 walk-forward test origins (September 15, 2025 – November 2, 2026) under an s ≤ t−4 embargo. Using a direct 4-week-ahead formulation (y(t+3) = P(t+3) − P(t−1)), the study compares ARIMA/ARIMAX (with yearly Fourier terms), Random Forest, and Gradient Boosting across five ablation variants (Base, +Typhoon, +Diesel, +ImportCost, +AllShocks) against 4-week persistence and 52-week seasonal naive baselines in Python (pandas, statsmodels, scikit-learn, scipy, shap, pdfplumber).

**Delimitations:**

-   **Commodities and Geography:** Excludes NFA rice, imported rice varieties, special or premium grades, and provincial markets outside Metro Manila.

-   **Policy Regimes:** Does not encode non-repeating interventions (Executive Order No. 39, Executive Order No. 62, and 2025–2026 trade or subsidy shifts) as model features; treats them as qualitative residual lenses, supplemented by a post-EO 39 training sensitivity check.

-   **Omitted Variables:** Excludes monthly palay farmgate prices (which do not align with a weekly forecasting design), fertilizer costs, physical import volumes, and NFA buffer-stock releases.

-   **Modeling Choices:** Excludes deep learning architectures (LSTM, GRU, TFT), 52-week SARIMA orders, recursive multi-step forecasting, and binary spike classification, and excludes the three imputed rice price weeks from out-of-sample error scoring.

## 1.5 Significance of the Study

This study offers practical, analytical, and methodological contributions across four stakeholder groups through its 4-week-ahead forecasting framework and shock-ablation evidence:

-   **Public Institutions (DA, NFA, and Food-Security Planners):** Complements contemporaneous Bantay Presyo tracking with empirical 4-week-ahead estimates (y(t+3) = P(t+3) − P(t−1)), quantifying whether typhoon, diesel, and import-cost shocks add reliable lead-time signal to support proactive supply, buffer-stock, and procurement planning.

-   **Market Practitioners (Rice Wholesalers, Retailers, and Institutional Buyers):** Provides Metro Manila rice traders, distributors, and commercial food-service buyers with an empirical reference for anticipating 4-week retail price shifts and evaluating how diesel transport and landed import-cost changes relate to local well-milled rice pricing.

-   **Data Science and Computing Students:** Demonstrates a complete, zero-leakage walk-forward workflow for applied time-series and tabular forecasting—covering Monday-anchored (W-MON) multi-source alignment, overlapping-target embargoes (s ≤ t−4), ARIMAX versus tree-ensemble tuning, and formal benchmarking (MASE, HLN-DM) against naive persistence.

-   **Future Researchers:** Supplies agricultural economists and time-series researchers studying Philippine staple markets with a reproducible baseline and component-wise shock-ablation design on weekly post-2023 Metro Manila retail data that can be extended to other rice grades, regions, rainfall-intensity indicators, or regime-switching models.

# II. REVIEW OF RELATED LITERATURE

## 2.1 Philippine Rice Market Structure, Seasonality, and Policy Regimes

Philippine retail rice prices are shaped by asymmetric vertical transmission, harvest seasonality, and spatial frictions. Using monthly national data (January 2012–June 2024), Bathan et al. (2025) find "rockets and feathers" asymmetry (downward price stickiness) in regular-milled rice, with wholesalers correcting faster (1.23 months) than retailers (6.77 months). Analyzing monthly national prices (January 2018–April 2025) and weekly Metro Manila retail prices (August–November 2023), Bathan (2026) similarly reports slower retail adjustment (2.09–2.95 months) than upstream tiers (1.34–1.70 months) and incomplete (~60%) pass-through for well-milled rice. Although these 2- to 7-month retail adjustment windows show that upstream movements matter over multi-month horizons, farmgate palay prices are excluded in this study’s delimitations because farmgate data are reported monthly and do not fit a weekly forecasting design. Seasonally, harvest dips occur in March and September–October alongside August–September retail peaks (Bathan et al., 2025; Bathan, 2026), while Camba (2026) documents nonstationarity, linear persistence, and nonlinear spatial dependence across 16 non-NCR regions (2021–2024), indicating incomplete spatial arbitrage. Policy regimes have also shifted price levels: Republic Act No. 11203 (2019) replaced import quotas with tariffs, with Estadilla’s (2022) partial equilibrium simulations indicating declines in milled rice prices and household expenditures alongside lower farmer revenues, consistent with econometric evidence of post-reform price declines (Bathan et al., 2025). Under Executive Order No. 39 (2023), weekly Metro Manila retail prices were lower during the September 2023 ceiling before rising after it was lifted (Bathan, 2026), while Executive Order No. 62 (2024) cut tariffs to 15%, an intervention left unmodeled in both Bathan et al. (2025) and Bathan (2026).

## 2.2 Exogenous Shock Pass-Through to Domestic Rice Prices

### 2.2.1 Tropical Cyclones and Supply/Transport Disruptions

Reviewed tropical cyclone studies examine physical crop damage and farm productivity rather than retail prices. Yuen et al. (2024) report that damaging Philippine typhoons (1970–2018) averaged 83,571 ha and 190,227 t in rice losses per event (US$ 42 million), yet landfall wind speed poorly explained damage (adjusted R² ≤ 0.23), pointing to rainfall and crop growth stage. In coastal China, Ren (2024) similarly finds typhoons reduce planting net income per mu by 11% and planting total factor productivity by 3.72% through crop loss and input misallocation.

### 2.2.2 Fuel and Transport Cost Transmission

Evidence from monthly time-series studies suggests short-lived fuel cost pass-through to rice prices. Using a monthly panel VAR across 17 Philippine regions (January 1994–March 2023, prior to EO 39 and EO 62), Antonio et al. (2024, working paper) find domestic fuel shocks cause the largest immediate rice inflation spike before dissipating in 2–3 months, while ENSO shocks affect rice-sufficient regions for ~3 months. Using monthly data in Tanzania (2004–2025), Ilembo (2026) likewise finds diesel prices Granger-cause rice prices (p = 0.026), with a 1% diesel rise associated with a 1.22% rice price increase.

### 2.2.3 Exchange Rate and International Rice Price Pass-Through

External transmission studies rely primarily on aggregate Consumer Price Index (CPI) series rather than retail rice prices, alongside one regional rice inflation benchmark. Antonio et al. (2024) show Thai 5% broken rice shocks exert the largest, most persistent effect on Philippine rice inflation (peaking at 1 month, lasting 5–6 months), nearly doubling in rice-insufficient regions such as NCR (self-sufficiency index = 0.00). This study uses Vietnam export quotes instead because Vietnam supplied more than half of Philippine rice imports from 2010 to 2022 (DA-PhilRice, 2024) and significantly affects Philippine wholesale prices whereas Thai quotes do not (Bathan et al., 2025). Macroeconomic CPI studies further suggest incomplete, asymmetric exchange rate pass-through—a 1% peso depreciation raises CPI by 0.4752% long-run versus an insignificant appreciation effect (Widarjono et al., 2023)—while annual data from 2000 to 2019 (~20 observations) indicate that trade openness (p = 0.0317) and lower tariffs (significant at 10%, p = 0.0709) dampen pass-through (Fauziah & Kurnia, 2024).

## 2.3 Forecasting Model Comparisons and Methodological Benchmarks

Forecasting benchmarks indicate that accuracy depends on data frequency, sample size, and baseline selection. On monthly Philippine wholesale regular-milled rice (1990–2025, 80/20 split), Duyapat (2025) finds Random Forest (MAE = 3.60) and XGBoost (3.68) beat the Seasonal Naïve baseline (3.88) by only ~7% with no significance test, whereas ETS performed far worse (MAE = 20.22). Across 16 Philippine regions (2021–2024, rolling-origin), Camba (2026) shows XGBoost beats the Naïve baseline in 15 of 16 regions in Diebold-Mariano tests and achieves the lowest RMSE in 12 regions, with shallow LSTM leading in four volatile Mindanao regions. Conversely, on daily Indonesian rice (2023–2025) with rainfall features (without a no-rainfall ablation), Tuzahra and Sulistyono (2026) find the Naïve baseline outperforms SVR, Linear Regression, and ARIMAX. On 14 years of daily Indian wholesale prices, Manogna et al. (2025) show LSTM and GRU outperform ARIMA, SVR, and XGBoost in one-day-ahead Diebold-Mariano tests (paddy LSTM MAE = 57.27 vs. ARIMA = 614.12), though without a naïve baseline. In addition, Wang and Zhang (2026, preprint) test 17 models on monthly U.S. crops (1997–2025, 16 walk-forward splits) and find deep learning trained from scratch ranks 10th–16th—worse than Naïve (rank 6)—due to overfitting on 120–250 observations per commodity, whereas zero-shot time-series foundation models (outside the present study’s design) rank 1st–5th.

## 2.4 Synthesis, Gaps, and Model Justification

Across these studies, findings show downward price stickiness and multi-month adjustment alongside mixed evidence on whether models beat persistence—with Camba (2026) finding XGBoost beats Naïve in 15 of 16 regions, Duyapat (2025) finding only a ~7% gain over Seasonal Naïve, and Tuzahra and Sulistyono (2026) finding Naïve best. Among the 14 empirical studies reviewed, Bathan (2026) examined weekly Metro Manila retail prices only over 4 months (August–November 2023) without forecasting; Camba (2026) excluded NCR; no reviewed study linked typhoons to retail rice prices (Section 2.2.1 includes only physical damage and farm productivity studies); Antonio et al. (2024) modeled fuel, world rice price, and ENSO at monthly frequency without forecasting; and only Tuzahra and Sulistyono (2026) tested exogenous predictors in an out-of-sample forecasting model (daily rainfall, without an ablation). Thus, it remains unclear from the reviewed studies whether exogenous shock features add forecasting accuracy beyond price history at multi-week horizons in Metro Manila. These findings motivate our three-tier comparison under leak-free chronological validation and Diebold-Mariano testing: (1) a multi-step persistence baseline carrying the last finalized price forward four weeks, P(t−1) for target t+3, alongside a 52-week seasonal naïve baseline (Duyapat, 2025) to benchmark against short-term persistence and annual seasonality (Tuzahra & Sulistyono, 2026; Camba, 2026); (2) a classical ARIMA/ARIMAX model (Camba, 2026; Tuzahra & Sulistyono, 2026) augmented with Fourier terms following Hyndman and Athanasopoulos (2021), as detailed in Chapter 3, to capture linear autocorrelation, smooth annual seasonality, and exogenous covariates; and (3) tree-based machine learning (Random Forest or Gradient Boosting with lag and shock features), which Duyapat (2025) and Camba (2026) show can compete on short-to-medium tabular price series without the small-sample overfitting seen in deep learning trained from scratch (Wang & Zhang, 2026), enabling a direct test of whether shock features improve multi-week forecasts.

# III. METHODOLOGY (DATA UNDERSTANDING, DATA PREPARATION, MODELING)

## 3.1 Research Design

This study employs a quantitative, experimental time-series forecasting design structured around the Cross-Industry Standard Process for Data Mining (CRISP-DM) lifecycle (Figure 1). Rather than predicting raw retail price levels recursively—which compounds multi-step estimation error—the study formulates a **direct 4-week-ahead price-change target** anchored to a canonical Monday (`W-MON`) weekly calendar grid. At Monday 08:00 PHT of each forecast origin week $t$, the current week's Department of Agriculture (DA) retail price average has not yet closed; thus, the newest finalized observation in the information set $\mathcal{I}_t$ is week $t-1$ ($y_{t-1}$). Every model predicts the cumulative 4-week retail price change from week $t-1$ to target week $t+3$:

$$\Delta y_t = y_{t+3} - y_{t-1}, \qquad \hat{y}_{t+3} = y_{t-1} + \widehat{\Delta y}_t.$$

To eliminate temporal look-ahead bias, the pipeline enforces two strict zero-leakage guarantees verified by automated continuous-integration tests (`tests/test_zero_leakage.py`): (1) **as-of publication cutoffs**, restricting every predictor feature at origin $t$ to finalized records from weeks $t-1$ through $t-4$ (with an explicit month $M-2$/$M-1$ publication lag for World Bank commodity quotes); and (2) an **overlapping-target training embargo** ($s \le t - 4\text{ weeks}$), ensuring that no historical training origin $s$ whose target week $s+3$ remains open at origin $t$ ever enters model training or hyperparameter tuning.

*Figure 1. CRISP-DM End-to-End Zero-Leakage Data Engineering, Walk-Forward Modeling & Evaluation Pipeline.*

![Figure 1. CRISP-DM End-to-End Zero-Leakage Data Engineering, Walk-Forward Modeling & Evaluation Pipeline](../outputs/figures/sec3_crispdm_pipeline.png)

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

## 3.4 Modeling

### 3.4.1 Baselines, Model Families, and 5-Variant Ablation Ladder

To answer SO2 and SO3 cleanly without confounding model complexity with feature availability, all experiments follow a **5-variant component ablation ladder**—**`Base`** (6 features), **`Base+Typhoon`** (10), **`Base+Diesel`** (10), **`Base+ImportCost`** (10), and **`Base+AllShocks`** (18)—evaluated across three model families against two parameter-free benchmarks:

- **Benchmarks:** (1) **4-Week Naive Persistence** ($\widehat{\Delta y}_t = 0$, i.e., $\hat{y}_{t+3} = y_{t-1}$), representing a strong random-walk baseline; and (2) **52-Week Seasonal Naive** ($\hat{y}_{t+3} = y_{t-49}$), carrying forward the observed price from the exact same calendar week one year prior.
- **Classical Time Series (`ARIMAX + Fourier`):** State-space `SARIMAX(p, d, q)` fitted on the contiguous weekly origin series up to $t-4\text{ weeks}$ (with imputed training targets masked as `NaN` so the Kalman filter omits them without distorting lag spacing), exogenous regressors standardized strictly within each training fold (`StandardScaler` fit on training rows only), and forecasted 4 steps across the embargo gap using strictly finalized exogenous vectors $[X_{t-3}, X_{t-2}, X_{t-1}, X_t]$.
- **Tree-Based Machine Learning (`Random Forest` and `Gradient Boosting`):** Scikit-learn `RandomForestRegressor` (bagged variance-reducing ensembles) and `GradientBoostingRegressor` (sequential residual-boosting ensembles with `subsample = 0.8`), trained directly on embargoed non-imputed tabular rows $(X_s, \Delta y_s)$ and averaged across **five fixed random seeds** `(42, 102, 202, 302, 402)` to quantify stochastic seed stability.

### 3.4.2 Equal-Budget Hyperparameter Tuning Protocol

To prevent unfair tuning bias across classical and ML families, every family was allocated an **identical budget of 12 candidate configurations** (`HYPERPARAM_GRIDS` in `src/models/walk_forward.py`), tuned **strictly inside `train_initial` ($\le \text{2025-09-08}$)** via **3-fold embargoed expanding inner cross-validation** (`val_size = 12` weeks per fold, enforcing $s \le v_{\text{start}} - 4\text{ weeks}$; 180 total tuning evaluations across 3 families × 5 variants × 12 configs). Table 2 reports the search grid and the winning lowest-inner-CV-MAE configuration selected prior to touching the 60-origin test window.

**Table 2. Equal 12-Configuration Hyperparameter Search Space and Selected Inner-CV Configurations**

| Model Family | 12-Config Search Grid | Selected Winning Configs (Inner-CV MAE ± Fold SD, ₱/kg) |
|---|---|---|
| **ARIMAX + Fourier** (`SARIMAX`) | `order=(p,0,q)` for $p \in \{0,1,2,3\}, q \in \{0,1\}$ (8) + `order=(p,1,q)` for $p \in \{0,1\}, q \in \{0,1\}$ (4); `trend='c'` if $d=0$ else `'n'` | `Base`: `(0,0,1)` (`0.280 ± 0.116`); `+Typhoon`: `(2,0,0)` (`0.382 ± 0.194`); `+Diesel`: `(0,0,1)` (`0.335 ± 0.146`); `+ImportCost`: `(3,0,0)` (`0.341 ± 0.119`); `+AllShocks`: `(3,0,1)` (`0.419 ± 0.142`) |
| **Random Forest** (`RandomForestRegressor`) | `n_estimators=300`, `max_depth` $\in \{3, 5, \text{None}\}$, `min_samples_leaf` $\in \{2, 5\}$, `max_features` $\in \{\text{sqrt}, 0.7\}$ | `Base`: `d=3, leaf=2, mf=sqrt` (`0.276 ± 0.120`); `+Typhoon`: `d=5, leaf=5, mf=0.7` (`0.294 ± 0.118`); `+Diesel`: `d=3, leaf=2, mf=sqrt` (`0.283 ± 0.128`); `+ImportCost`: `d=3, leaf=2, mf=sqrt` (`0.308 ± 0.129`); `+AllShocks`: `d=None, leaf=2, mf=0.7` (`0.321 ± 0.123`) |
| **Gradient Boosting** (`GradientBoostingRegressor`) | `n_estimators` $\in \{50, 100\}$, `learning_rate` $\in \{0.03, 0.10\}$, `max_depth` $\in \{2, 3, 4\}$, `min_samples_leaf=5`, `subsample=0.8` | `Base`: `n=50, lr=0.03, d=2` (`0.299 ± 0.132`); `+Typhoon`: `n=100, lr=0.03, d=2` (`0.336 ± 0.139`); `+Diesel`: `n=50, lr=0.03, d=2` (`0.338 ± 0.124`); `+ImportCost`: `n=50, lr=0.03, d=3` (`0.330 ± 0.129`); `+AllShocks`: `n=50, lr=0.03, d=4` (`0.376 ± 0.111`) |

### 3.4.3 Tools, Environment, and Platform Justification

All ingestion, OCR, statistical testing, modeling, and visualization were implemented in **Python 3.13.16** using `pandas 3.1.2`, `numpy 2.5.5`, `scipy 1.18.1`, `statsmodels 0.15.0`, `scikit-learn 1.10.0`, `shap 0.54.1`, `pdfplumber`, `pypdfium2`, `rapidocr-onnxruntime`, `matplotlib 3.11.2`, and `seaborn 0.13.2`, with fixed random seeds `(42, 102, 202, 302, 402)` and automated pure-stdlib `unittest` CI checks on GitHub Actions. Python was chosen over **R** (which excels at classical econometrics via `fable`/`forecast` but lacks unified production-grade PDF OCR and TreeSHAP workflows in one stack), **WEKA** and **KNIME** (GUI-driven tools poorly suited for programmatic `W-MON` publication-lag guards, custom overlapping-target embargoes, and Git-tracked CI unit tests), and **AutoML** platforms (black-box tuning budgets that violate controlled equal-budget ablation and risk silent temporal leakage).

## 3.5 Evaluation Design

Forecast accuracy is scored exclusively on the **59 non-imputed test origins** using five complementary metrics: Mean Absolute Error (**MAE**, primary decision metric in ₱/kg), Root Mean Squared Error (**RMSE**, penalizing large spike misses), Mean Absolute Percentage Error (**MAPE**, %), Mean Absolute Scaled Error (**MASE**, scaled by the in-sample 4-week persistence MAE of **₱0.6848/kg** across the 102 non-imputed `train_initial` origins), and **% MAE Reduction vs. Naive Persistence**. Metric spread is reported across three dimensions: 5 fixed random seeds, 3 inner-CV folds, and 3 chronological test blocks (~20 weeks each).

Statistical superiority is evaluated via the **one-sided Harvey–Leybourne–Newbold modified Diebold–Mariano (HLN-DM) test** ($\alpha = 0.05$) on absolute-error loss differentials ($d_t = |e_{\text{bench},t}| - |e_{\text{cand},t}|$) with Bartlett/Newey–West HAC variance up to lag $h-1 = 3$ to account for serial correlation induced by 4-week overlapping forecasts. Per SO3, a shock-augmented variant is deemed practically and statistically superior over its same-family `Base` model **only if** it achieves both **$\ge 5.0\%$ MAE reduction vs. `Base`** and **HLN-DM $p < 0.05$**; a null improvement is explicitly accepted and reported without post-hoc retuning.

Descriptive attribution (SO4) combines bivariate **Cross-Correlation Functions (CCF, lags 1–8)**, **standardized ARIMAX exogenous coefficients (95% CIs)**, strictly **out-of-sample TreeSHAP** (computed per test origin on embargoed training fits across all 59 origins × 5 seeds), and **typhoon-affected (`n = 25`) vs. non-typhoon (`n = 34`) subgroup MAE**. Robustness is further verified via (1) **hyperparameter sensitivity curves** across all 12 locked configurations per family and (2) a **post-EO 39 training sensitivity check** that drops the initial 7 origins (`2023-09-18` – `2023-10-30`) whose lags or targets overlap the September 5–October 4, 2023 price-ceiling window, beginning training at `2023-11-06` while scoring on the identical 59 test origins.

## 3.6 Ethical Considerations and AI Tool Disclosure

All datasets originate from public-domain official government and multilateral agencies (DA, DOE, PAGASA, NDRRMC, PSA, World Bank, BIS) containing aggregate market, weather, and macroeconomic records with **zero personally identifiable information (PII)**. Potential ethical risks include over-interpreting descriptive correlations as causal policy effects or using noisy forecasts for speculative hoarding; accordingly, all SO4 shock metrics are framed strictly as associative diagnostics, imputed weeks are explicitly flagged and excluded from scoring, and outputs are scoped for public food-security monitoring and procurement planning rather than automated trading.

**AI Tool Disclosure:** In accordance with course academic integrity guidelines, AI coding assistants were used to accelerate boilerplate script scaffolding, OCR parsing verification, documentation formatting, and unit-test generation. All research design specifications, empirical modeling rules, data verifications, statistical interpretations, and final academic claims were audited, executed, and verified directly by the student authors against primary official source files and reproducible repository outputs.
# IV. RESULTS AND DISCUSSION (EVALUATION)

## 4.1 Historical Price Behavior of Metro Manila Local Well-Milled Rice (SO1 / RQ1)

Weekly Metro Manila retail prices of local well-milled rice from August 21, 2023 to November 23, 2026 are strongly non-stationary in levels with dominant multi-year trend ( = 0.9459$) and recurring annual harvest seasonality ( = 0.7793$), achieve strict stationarity after week-over-week first differencing (ADF  = 0.0001$, KPSS  > 0.10$), and display high short-run autocorrelation.

Across the 171 study Mondays (168 observed Department of Agriculture *Bantay Presyo* weekly bulletins plus 3 flagged imputed weeks; 98.25% native completeness), Metro Manila local well-milled rice averaged ₱47.84/kg (SD = ₱2.98/kg, median = ₱48.42/kg, IQR = ₱5.21/kg), spanning ₱10.21/kg from a ₱42.23/kg trough in late 2025 to a ₱52.44/kg peak in early 2024 (Figure 2). Yearly averages trace three distinct market regimes: elevated post-Executive Order (EO) No. 39 prices in late 2023 (mean ₱48.12/kg) and 2024 (mean ₱50.62/kg) surrounding the July 2024 EO No. 62 tariff reduction from 35% to 15%; prolonged disinflation throughout 2025 (mean ₱44.47/kg, bottoming at ₱42.23/kg during the Q4 wet-season harvest); and a rapid dry-season price rebound across Q1–Q2 2026 (mean ₱48.33/kg, peaking at ₱50.61/kg).

Robust Seasonal-Trend decomposition using Loess (period = 52, Figure 3) confirms that retail price variance is governed by both a persistent trend ( = 0.9459$, moving from ₱43.78/kg to ₱51.11/kg) and pronounced annual harvest seasonality ( = 0.7793$, peak-to-trough amplitude = ₱5.25/kg, residual SD = ₱0.63/kg). Monthly seasonal effects peak in April (+₱1.34/kg) during the pre-dry-harvest lean period and trough in October (−₱1.26/kg) during the main wet-season harvest, directly corroborating earlier Philippine rice seasonality findings (Bathan et al., 2025; Bathan, 2026).

**Table 3. Stationarity (ADF & KPSS) and Autocorrelation Diagnostics Across Price Transformations (SO1)**

| Series | $ | ADF Stat ($-value) | KPSS Stat ($-value) | Stationarity Verdict ($\alpha = 0.05$) | ACF Lag 1 | ACF Lag 4 | Ljung–Box (12)$ $-value |
|---|---:|---:|---:|---|---:|---:|---:|
| Price Level, (t)$ (₱/kg) | 171 | $-1.649$ (.4575$) | .571$ (.0257$) | Non-Stationary | .9797$ | .8963$ | $< 10^{-300}$ |
| 1-Week Change, $\Delta_1 P(t)$ | 170 | $-4.568$ (.0001$) | .150$ ($> 0.10$) | Stationary | .3716$ | .0893$ | .0003$ |
| 4-Week Target, (t+3) = P(t+3) - P(t-1)$ | 164 | $-2.558$ (.1019$) | .201$ ($> 0.10$) | Weak Persistence (Overlap) | .9018$ | .4895$ | $< 10^{-89}$ |

Joint Augmented Dickey–Fuller (ADF) and Kwiatkowski–Phillips–Schmidt–Shin (KPSS) tests (Table 3) confirm that raw retail price levels contain a unit root (ADF  = 0.4575$; KPSS  = 0.0257$) with near-unit-root lag-1 autocorrelation ($\text{ACF}_1 = 0.9797$). Week-over-week first differencing ($\Delta_1 P(t)$, mean = −₱0.013/kg, SD = ₱0.530/kg) achieves strict stationarity (ADF  = 0.0001$, KPSS  > 0.10$) while retaining meaningful short-run momentum ($\text{ACF}_1 = 0.3716$, Ljung–Box (4) = 29.77, p < 10^{-5}$), directly justifying lagged 1-week price changes (delta_y_lag1–lag4) as stationary baseline predictors. Furthermore, the direct 4-week target (t+3)$ displays strong lag-1 autocorrelation ($\text{ACF}_1 = 0.9018$) induced by 3-week overlapping forecast horizons, validating both the mandatory  \le t - 4$ overlapping-target training embargo and autocorrelation-robust Harvey–Leybourne–Newbold Diebold–Mariano (HLN-DM) testing.

*Figure 2. Weekly Metro Manila local well-milled rice retail prices (August 21, 2023–November 23, 2026; 171 Mondays) overlaid with major policy regimes (EO No. 39, EO No. 62) and flagged imputed weeks.*

![Figure 2. Weekly Metro Manila Local Well-Milled Rice Retail Prices and Policy Regimes](../outputs/figures/so1_price_trend_and_policy.png)

*Figure 3. Robust STL decomposition (period = 52) confirming strong multi-year trend ( = 0.9459$) and recurring annual harvest seasonality ( = 0.7793$).*

![Figure 3. Robust STL Decomposition of Weekly Local Well-Milled Rice Prices](../outputs/figures/so1_stl_decomposition.png)

*Figure 4. Monthly harvest seasonality profile (April peak +₱1.34/kg; October trough −₱1.26/kg) and distributions of 1-week and 4-week price changes.*

![Figure 4. Monthly Harvest Seasonality and Price-Change Distributions](../outputs/figures/so1_seasonality_and_target_dist.png)

*Figure 5. Autocorrelation (ACF) and partial autocorrelation (PACF) diagnostics across raw price levels, stationary 1-week differences, and overlapping 4-week targets.*

![Figure 5. ACF and PACF Diagnostics Across Price Transformations](../outputs/figures/so1_acf_pacf.png)

## 4.2 Comparative Forecasting and 5-Variant Shock Ablation Results (SO2 & SO3 / RQ2 & RQ3)

Parsimonious price-only **ARIMAX+Fourier (Base)** achieves the strongest 4-week-ahead accuracy across the 59 scored walk-forward test origins (**MAE = ₱0.688/kg**, a statistically significant **14.83% MAE reduction** over 4-week naive persistence, HLN-DM  = 0.0473$), whereas adding lagged typhoon, diesel, or import-cost shocks fails to clear the locked SO3 criterion ($\ge 5.0\%$ MAE reduction over same-family Base and  < 0.05$) in any model family.

Table 4 compares both parameter-free baselines and all 15 ablation models (3 model families × 5 feature variants) evaluated on identical non-imputed test weeks ( = 59$, targeting October 6, 2025–November 23, 2026; excluding 2026-10-12 $\rightarrow$ 2026-11-02), alongside metric dispersion across the five fixed random seeds, three inner expanding-CV folds, and three chronological test blocks.

**Table 4. Out-of-Sample 4-Week-Ahead Accuracy and Spread Across Baselines and the 5-Variant Ablation Ladder ( = 59$ Scored Test Origins)**

| Model Family | Variant (Feat.) | MAE (₱/kg) | RMSE (₱/kg) | MAPE (%) | MASE | % vs. Naive | HLN-DM $ (vs. Naive) | % vs. Base | HLN-DM $ (vs. Base) | Seed MAE SD | Inner-CV MAE ± SD | Test-Block MAE SD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive Persistence | Baseline (0) | 0.808 | 1.081 | 1.71 | 1.180 | 0.00% | 1.0000 | — | — | 0.000 | — | 0.463 |
| Seasonal Naive (52w) | Baseline (0) | 4.454 | 4.810 | 9.43 | 6.504 | −451.11% | 1.0000 | — | — | 0.000 | — | 0.901 |
| **ARIMAX+Fourier** | **Base (6)** | **0.688** | **0.995** | **1.46** | **1.005** | **+14.83%** | **0.0473\*** | 0.00% | 1.0000 | 0.000 | 0.280 ± 0.115 | 0.316 |
| ARIMAX+Fourier | +Typhoon (10) | 0.730 | 0.989 | 1.55 | 1.066 | +9.65% | 0.2071 | −6.09% | 0.7224 | 0.000 | 0.310 ± 0.210 | 0.328 |
| ARIMAX+Fourier | +Diesel (10) | 0.778 | 1.148 | 1.64 | 1.135 | +3.79% | 0.3717 | −12.97% | 0.8470 | 0.000 | 0.345 ± 0.146 | 0.479 |
| ARIMAX+Fourier | +ImportCost (10) | 0.712 | 0.985 | 1.51 | 1.040 | +11.90% | 0.1471 | −3.44% | 0.6368 | 0.000 | 0.322 ± 0.249 | 0.312 |
| ARIMAX+Fourier | +AllShocks (18) | 0.782 | 1.030 | 1.67 | 1.142 | +3.19% | 0.3957 | −13.67% | 0.8569 | 0.000 | 0.419 ± 0.121 | 0.312 |
| **Random Forest** | **Base (6)** | **0.748** | **1.015** | **1.59** | **1.092** | +7.44% | 0.2417 | 0.00% | 1.0000 | 0.006 | 0.276 ± 0.119 | 0.320 |
| Random Forest | +Typhoon (10) | 0.760 | 1.037 | 1.61 | 1.109 | +6.02% | 0.3093 | −1.53% | 0.7218 | 0.007 | 0.305 ± 0.085 | 0.321 |
| Random Forest | +Diesel (10) | 0.753 | 1.010 | 1.60 | 1.099 | +6.86% | 0.2174 | −0.62% | 0.5868 | 0.009 | 0.295 ± 0.107 | 0.336 |
| Random Forest | +ImportCost (10) | 0.754 | 1.026 | 1.60 | 1.101 | +6.67% | 0.2217 | −0.83% | 0.5904 | 0.003 | 0.311 ± 0.134 | 0.325 |
| Random Forest | +AllShocks (18) | 0.751 | 1.032 | 1.59 | 1.097 | +7.06% | 0.2410 | −0.41% | 0.5347 | 0.008 | 0.321 ± 0.123 | 0.340 |
| Gradient Boosting | Base (6) | 0.781 | 1.035 | 1.66 | 1.140 | +3.39% | 0.3592 | 0.00% | 1.0000 | 0.009 | 0.299 ± 0.132 | 0.354 |
| Gradient Boosting | +Typhoon (10) | 0.767 | 1.046 | 1.62 | 1.120 | +5.12% | 0.3216 | +1.79% | 0.3525 | 0.011 | 0.337 ± 0.099 | 0.319 |
| Gradient Boosting | +Diesel (10) | 0.787 | 1.030 | 1.67 | 1.149 | +2.62% | 0.3803 | −0.80% | 0.6492 | 0.006 | 0.330 ± 0.136 | 0.342 |
| Gradient Boosting | +ImportCost (10) | 0.767 | 1.046 | 1.62 | 1.120 | +5.12% | 0.2900 | +1.79% | 0.2003 | 0.006 | 0.372 ± 0.171 | 0.357 |
| **Gradient Boosting** | **+AllShocks (18)** | **0.753** | **1.029** | **1.59** | **1.099** | +6.87% | 0.2197 | **+3.60%** | 0.1328 | 0.012 | 0.376 ± 0.111 | 0.356 |

*Note: \*Statistically significant improvement over 4-Week Naive Persistence at $\alpha = 0.05$ (one-sided HLN-DM test,  = 4$). MASE denominator = ₱0.6848/kg (in-sample 4-week persistence MAE across 102 non-imputed initial training origins). Zero shock-augmented variants satisfy the locked SO3 gate ($\ge 5.0\%$ MAE reduction vs. Base and  < 0.05$).*

Three empirical patterns stand out clearly in Table 4 and Figures 6–7. First, answering **SO2**, every trained model outperforms both baselines. Whereas 52-week Seasonal Naive suffers severe degradation (MAE = ₱4.454/kg, −451.11% vs. Naive) because the multi-year post-EO 62 level shift separates 2024 (~₱50.6/kg) from 2025 (~₱44.5/kg), 4-week Naive Persistence proves a strong benchmark (MAE = ₱0.808/kg). Among price-only models, ARIMAX+Fourier (Base) (order = (0, 0, 1)) achieves the lowest MAE (₱0.688/kg), RMSE (₱0.995/kg), MAPE (1.46%), and MASE (1.005), delivering a statistically significant +14.83% MAE reduction over Naive Persistence (HLN-DM  = 1.70, p = 0.0473$). Random Forest (Base) (₱0.748/kg, +7.44%,  = 0.2417$) and Gradient Boosting (Base) (₱0.781/kg, +3.39%,  = 0.3592$) improve numerically over persistence but do not reach statistical significance.

Second, answering **SO3**, the component ablation reveals a validated **null incremental shock effect** at the 4-week horizon. In ARIMAX+Fourier, introducing 4 to 12 exogenous regressors consistently raises out-of-sample MAE (−3.44% for +ImportCost down to −13.67% for +AllShocks, all  > 0.63$), reflecting classic parameter-estimation variance on 99–158 training observations. In Random Forest, shock features leave accuracy virtually unchanged (−0.41% to −1.53% vs. Base, all  > 0.53$). Only Gradient Boosting extracts modest positive reductions from shocks (+1.79% for +Typhoon and +ImportCost; +3.60% for +AllShocks, MAE = ₱0.753/kg,  = 0.1328$), yet even its best shock variant falls short of both the 5.0% /  < 0.05$ SO3 threshold and price-only ARIMAX+Fourier (Base).

Third, dispersion diagnostics confirm that **temporal regime shifts dominate algorithmic variance**. Across the five random seeds, tree ensembles are tightly reproducible (seed MAE SD = ₱0.003–0.009/kg for Random Forest; ₱0.006–0.012/kg for Gradient Boosting), whereas chronological test-block SD spans ₱0.312–0.479/kg across all families—nearly two orders of magnitude larger than seed noise.

*Figure 6. Out-of-sample 4-week-ahead MAE across all 15 ablation models vs. 4-week Naive Persistence (dashed red line, ₱0.808/kg) over the  = 59$ scored test origins. Error bars show SD across five fixed random seeds; * denotes statistically significant superiority over Naive Persistence (one-sided HLN-DM  < 0.05$).*

![Figure 6. Out-of-Sample MAE Across the 5-Variant Shock Ablation Ladder](../outputs/figures/so2_so3_ablation_mae_comparison.png)

*Figure 7. Actual vs. 4-week-ahead predicted Metro Manila local well-milled rice prices (October 2025–November 2026) for 4-week Naive Persistence and the best model from each family, shaded by typhoon-affected test origins ( = 25$).*

![Figure 7. Out-of-Sample 4-Week-Ahead Forecasts vs. Actual Metro Manila Retail Price](../outputs/figures/so2_so3_forecast_trajectories.png)

## 4.3 Error Analysis, Sensitivity Checks, and Shock Attribution (SO4 / RQ4)

Forecast errors across all models concentrate in the non-typhoon January–May 2026 dry-season price rally (peaking at +₱3.38/kg on April 6, 2026), out-of-sample TreeSHAP confirms that own-price lags and Fourier seasonality account for 68–70% of predictive signal, and sensitivity checks reveal pronounced ARIMAX sensitivity to over-differencing ($d = 1$) and to truncating the late-2023 post-EO 39 rebound.

### 4.3.1 Out-of-Sample Residual Diagnostics and Policy Context

Across the 59 scored test origins (Figure 8), all models display moderate positive mean bias ($P(t+3) - \hat{P}(t+3)$: +₱0.298/kg for `ARIMAX Base`, +₱0.272/kg for `RF Base`, +₱0.242/kg for `GB AllShocks`, and +₱0.388/kg for `Naive Persistence`) and positive skewness (+0.80 to +1.14), indicating asymmetric under-prediction during rapid upward moves. Every model exhibits its single largest miss on target week **April 6, 2026** (`origin = 2026-03-16`), when Metro Manila retail rice surged +₱3.45/kg in four weeks (₱46.40 $\rightarrow$ ₱49.85/kg): `ARIMAX Base` under-predicted by +₱3.38/kg (vs. Naive +₱3.45/kg, RF Base +₱3.33/kg, and GB AllShocks +₱3.68/kg). Outside this dry-season tightening window—while EO No. 62's 15% tariff and 2025–2026 DA price-stabilization measures remained active—rolling 8-week MAE for `ARIMAX Base` stayed tightly controlled between ₱0.18 and ₱0.50/kg during July–November 2026. Significant Ljung–Box $Q(4)$ autocorrelation ($p < 0.001$ across all models) confirms the theoretical MA(3) serial dependence of 4-week overlapping forecast errors, reinforcing the necessity of HAC-corrected HLN-DM inference.

*Figure 8. Out-of-sample 4-week forecast residual diagnostics ($n = 59$ scored weeks): (A) signed forecast errors overlaid with typhoon-affected windows ($n = 25$), EO No. 62 / 2025–2026 policy context, and the April 6, 2026 dry-season rally peak miss (+₱3.38/kg); (B) rolling 8-week MAE trajectory; and (C) residual distribution for `ARIMAX+Fourier (Base)`.*

![Figure 8. Out-of-Sample Error and Residual Analysis Overlaid with Typhoon and Market Context](../outputs/figures/phase3_error_and_residual_analysis.png)

### 4.3.2 Hyperparameter Sensitivity and Post-EO 39 Training Sensitivity

Hyperparameter sensitivity curves across the equal 12-configuration budgets (Figure 9) highlight sharp structural differences across families. `ARIMAX+Fourier` is highly sensitive to differencing order: stationary `d = 0` specifications yield strong inner-CV performance (₱0.280–0.509/kg on Base), whereas over-differencing an already-differenced target (`d = 1`) induces severe forecast drift (₱0.756–0.874/kg on Base; ₱0.836–0.992/kg on Base+AllShocks; total spread = ₱0.594/kg). Conversely, `Random Forest` is remarkably insensitive across all 12 depth, leaf, and feature-subsampling settings (Base CV MAE spread = ₱0.027/kg; Base+AllShocks = ₱0.058/kg), while `Gradient Boosting` exhibits moderate sensitivity (spread = ₱0.130/kg Base, ₱0.095/kg Base+AllShocks) and consistently favors slow shrinkage (`learning_rate = 0.03`) with shallow trees (`max_depth = 2–4`).

To assess sensitivity to the September 5–October 4, 2023 EO No. 39 price ceiling, all three families (`Base` and `Base+AllShocks`) were re-evaluated on the identical 59 test origins after dropping the initial 7 training origins (`2023-09-18`–`2023-10-30`, starting training at `2023-11-06`). Excluding EO No. 39 **worsens out-of-sample MAE across all six models** by +3.17% to +15.85%: `ARIMAX Base` shifts from ₱0.688 to ₱0.797/kg (+15.85%, HLN-DM vs. Naive $p = 0.4488$), `ARIMAX AllShocks` from ₱0.782 to ₱0.834/kg (+6.64%), `RF Base` from ₱0.748 to ₱0.809/kg (+8.20%), `GB Base` from ₱0.781 to ₱0.829/kg (+6.13%), and `GB AllShocks` from ₱0.753 to ₱0.796/kg (+5.79%). `Random Forest (Base+AllShocks)` is the most resilient to sample truncation (₱0.751 $\rightarrow$ ₱0.775/kg, +3.17%), becoming the lowest-MAE model under the post-EO 39 window. Standardized `ARIMAX Base+AllShocks` coefficients remain highly stable between the full ($n = 158$) and post-EO 39 ($n = 151$) windows (Pearson $r = 0.983$, 16 of 18 features retaining identical sign). Crucially, accuracy degrades under truncation because the October–November 2023 post-ceiling rebound (₱45 $\rightarrow$ ₱51/kg) represents the **sole sustained upward rally** inside `train_initial` (2024–2025 was flat to declining); removing it deprives every model of upward-transition training examples immediately prior to the Q1–Q2 2026 rally.

*Figure 9. Inner-CV MAE ± fold SD across all 12 locked configurations per model family for `Base` (6 features) and `Base+AllShocks` (18 features), with red stars denoting the lowest inner-CV MAE configuration selected strictly inside `train_initial`.*

![Figure 9. Hyperparameter Sensitivity Analysis Across Equal 12-Config Budgets](../outputs/figures/so4_hyperparam_sensitivity.png)

*Figure 10. Post-EO 39 training sensitivity check comparing Full training (`origin >= 2023-09-18`) vs. Post-EO 39 training (`origin >= 2023-11-06`, dropping 7 EO 39 origins): (A) out-of-sample MAE shift across all six evaluated models; (B) standardized `ARIMAX Base+AllShocks` coefficient stability (Pearson $r = 0.983$).*

![Figure 10. Post-EO 39 Training Sensitivity and ARIMAX Coefficient Stability](../outputs/figures/phase3_post_eo39_sensitivity.png)

### 4.3.3 SO4 Descriptive Attribution and Typhoon Subgroup Analysis

Answering **SO4 / RQ4**, strictly out-of-sample TreeSHAP ($n = 59$ scored origins × 5 seeds) confirms that own-price history and yearly Fourier seasonality account for **69.74%** of total attribution in `Random Forest` and **68.28%** in `Gradient Boosting`, led in both models by `delta_y_lag1` (20.72% RF, 22.81% GB) and `fourier_cos_1` / `fourier_sin_1`. Among the 12 shock predictors, **Import Cost** carries the largest descriptive share (13.70% RF, 15.95% GB, led by `delta_import_cost_lag4`), ahead of **Diesel** (11.54% RF, 9.45% GB, led by `delta_diesel_lag1`) and **Typhoon** (5.01% RF, 6.32% GB). Standardized `ARIMAX Base+AllShocks` estimates ($n = 158$) corroborate this hierarchy: only own-price lags (`delta_y_lag1 = −0.402, p < 0.001`; `delta_y_lag2 = −0.347, p < 0.001`; `delta_y_lag4 = −0.112, p = 0.035`) are statistically significant at $\alpha = 0.05$, while all 12 exogenous shock 95% confidence intervals cross zero once autoregressive and moving-average dynamics are controlled for. Bivariate cross-correlation functions (CCF, lags 1–8) show modest positive associations between $y(t+3)$ and `delta_diesel_lag1` ($r = +0.206, p = 0.009$) and `delta_import_cost_lag3–4` ($r = +0.169$ to $+0.172, p < 0.033$), alongside negative correlations for `typhoon_score_lag1–4` ($r = −0.193$ to $-0.226, p < 0.015$) because Luzon's peak cyclone season overlaps the wet-season harvest downward drift rather than triggering immediate retail spikes.

Disaggregating the 59 scored test weeks into **typhoon-affected (`n = 25`)** versus **non-typhoon (`n = 34`)** origins uncovers a striking regime contrast: **non-typhoon MAE (₱0.803–1.029/kg) substantially exceeds typhoon-affected MAE (₱0.508–0.672/kg)** across every model family. Because the steep January–May 2026 rally unfolded during the dry, non-typhoon season, `ARIMAX+Fourier (Base)` delivers its strongest real-world gain on non-typhoon origins—cutting Naive Persistence MAE by **+21.7%** (₱1.029 $\rightarrow$ ₱0.806/kg). Conversely, during typhoon-affected wet-season weeks ($n = 25$), shock-augmented tree ensembles (`RF Base+AllShocks` = ₱0.532/kg, +10.7% vs. `RF Base`; `GB Base+AllShocks` = ₱0.539/kg, +7.9% vs. `GB Base`) descriptively narrow error relative to their own price-only variants, yet remain slightly above simple `Naive Persistence` (₱0.508/kg).

*Figure 11. SO4 descriptive attribution: (A) strictly out-of-sample TreeSHAP top-12 feature importance across $n = 59$ scored test origins and 5 fixed seeds (`Random Forest` vs. `Gradient Boosting` `Base+AllShocks`); (B) weekly lagged shock Cross-Correlation Function (CCF, lags 1–8) against $\Delta_1 P(t)$ with 95% Bartlett bounds.*

![Figure 11. Out-of-Sample TreeSHAP Feature Importance and Lagged Shock CCF](../outputs/figures/so4_shap_and_ccf.png)

*Figure 12. SO4 subgroup and linear shock diagnostics: (A) Typhoon-affected ($n = 25$) vs. Non-typhoon ($n = 34$) scored test MAE across key ablation models; (B) standardized `ARIMAX+Fourier (Base+AllShocks)` exogenous shock coefficients with 95% confidence intervals ($n = 158$).*

![Figure 12. Typhoon-Affected Subgroup MAE and Standardized ARIMAX Shock Coefficients](../outputs/figures/so4_typhoon_subgroup_and_arimax.png)

## 4.4 Interpretation, Literature Comparison, and Real-World Business Application

Parsimonious `ARIMAX+Fourier (Base)` outperforms tree ensembles on our 3.3-year NCR sample because compact linear-seasonal structure avoids small-sample overfitting, while the null 4-week shock ablation directly aligns with Philippine vertical price-transmission literature documenting 2- to 7-month retail adjustment lags.

**Why the Best Model Won and Where It Fails:** With 99 to 158 expanding weekly training rows, `ARIMAX(0, 0, 1) + Fourier (Base)` estimates a smooth, low-dimensional linear-seasonal relationship (6 predictors plus one moving-average correction) without fragmenting scarce observations into high-variance tree partitions. Its primary failure mode occurs during abrupt, non-seasonal structural inflections such as the March–April 2026 dry-season supply rally (+₱3.38/kg peak miss), where smooth autoregressive and seasonal terms lag sudden market tightening.

**Comparison with Reviewed Literature:** Our empirical findings synthesize and extend four strands of Chapter 2 literature:
- *Vertical Transmission & Retail Stickiness:* Our April lean-season peak, October wet-harvest trough, and null 4-week shock pass-through directly support **Bathan et al. (2025)** and **Bathan (2026)**, who documented downward price stickiness and 2.09- to 6.77-month retail adjustment horizons—explaining why 1- to 4-week shock lags have not yet transmitted fully into Metro Manila retail shelves.
- *Typhoon & Cost Shocks:* The weak predictive contribution of cyclone intensity ratings (5–6% TreeSHAP share; non-significant ARIMAX coefficients) corroborates **Yuen et al. (2024)**, who showed wind-speed categories poorly predict Philippine rice losses (adjusted $R^2 \le 0.23$) relative to rainfall and crop stage. Likewise, while monthly structural studies detect diesel (**Antonio et al., 2024**; **Ilembo, 2026**) and world-rice (**Antonio et al., 2024**) inflation pass-through over 1–6 months, our weekly out-of-sample forecast test demonstrates that these monthly-to-weekly proxies do not yield statistically significant 4-week retail accuracy gains under EO No. 62's lower 15% tariff regime, consistent with muted pass-through under trade liberalization (**Widarjono et al., 2023**; **Fauziah & Kurnia, 2024**).
- *Forecasting Model Benchmarks:* Whereas **Tuzahra and Sulistyono (2026)** found Naive outperformed ARIMAX on daily Indonesian rice with weather features, our direct-differenced `ARIMAX+Fourier (Base)` beats 4-week Naive Persistence significantly (+14.83%, $p = 0.0473$). Conversely, while **Camba (2026)** and **Duyapat (2025)** saw XGBoost and Random Forest lead on provincial or multi-decade monthly series, our strictly embargoed weekly NCR benchmark shows classical `ARIMAX+Fourier` outperforming both RF (+7.44%) and GB (+3.39%–+6.87%), echoing **Wang and Zhang's (2026)** finding that higher-complexity nonlinear models overfit compact 120–250 observation agricultural series.

**Business Application and Success Criteria Evaluation:** Mapped against Chapter 1's business objectives, the study **meets SO1 and SO2** and delivers an **actionable, evidence-based answer for SO3**. For DA, NFA, and Metro Manila institutional buyers, `ARIMAX+Fourier (Base)` provides a validated, low-maintenance 4-week-ahead price estimate averaging ₱0.688/kg error (1.46% MAPE) and cutting status-quo persistence error by 21.7% during volatile dry-season months—supporting earlier buffer-stock prepositioning and procurement scheduling. Equally important for operational engineering, our validated null SO3 result advises food-security agencies **not** to build fragile, multi-agency real-time weather/fuel/FX ingestion pipelines purely for 4-week retail forecasting; instead, agencies should deploy parsimonious price-and-seasonality forecasts in production while tracking diesel and import-cost benchmarks qualitatively for longer 2- to 3-month supply outlooks.

## 4.5 Limitations and Threats to Validity

These empirical conclusions are bounded by sample size, single-market scope, proxy measurement fidelity, short 1–4 week lag horizons, and unmodeled 2025–2026 policy interventions.

1. **Small Sample Size and Statistical Power:** Spanning 171 Mondays yields 59 scored overlapping test origins (roughly 15 non-overlapping 4-week blocks), limiting HLN-DM statistical power and rendering `ARIMAX Base`'s significance over persistence sensitive to excluding the late-2023 EO No. 39 rebound.
2. **Single Market, Single Grade, and One Chronological Split:** Findings are specific to Metro Manila local well-milled rice (`DA Bantay Presyo`) evaluated over one chronological 104/60 split and do not automatically generalize to imported varieties, regular-milled grades, or provincial markets.
3. **Data Quality and Exogenous Proxy Constraints:** Ninety-nine of 168 DA bulletins required OCR extraction (mitigated through two-stage parsing and visual verification of all flagged rows); 3 rice weeks and 7 diesel weeks required flagged imputation or city-median replacement; automated HTTP 403 WAF blocks on `bsp.gov.ph` necessitated official BIS `WS_XRU` daily PHP/USD rates; World Bank Vietnam 5% quotes reflect monthly FOB export prices rather than weekly Metro Manila landed wholesale costs; and PAGASA storm scores capture cyclone intensity rather than field-level rainfall totals or physical crop damage.
4. **Short Lag Window and Unmodeled Policy Regimes:** Restricting shocks to lags $t-1$ through $t-4$ cannot capture 2- to 7-month vertical pass-through, and non-repeating 2025–2026 tariff, subsidy, and import-suspension shifts were deliberately excluded as model features and treated only as qualitative residual lenses.

# V. CONCLUSION AND RECOMMENDATIONS (DEPLOYMENT)

## 5.1 Major Findings and Answers to Objectives

- **General Objective:** This study developed and validated a zero-leakage direct 4-week-ahead forecasting framework for Metro Manila local well-milled rice prices, establishing that a parsimonious classical price-and-seasonality model significantly outperforms 4-week naive persistence, whereas lagged typhoon, diesel, and import-cost indicators do not deliver statistically significant incremental accuracy.
- **SO1 (Historical Price Behavior):** Weekly Metro Manila local well-milled rice prices (August 2023–November 2026) are non-stationary in levels with strong trend ($F_T = 0.9459$) and recurring annual harvest seasonality ($F_S = 0.7793$, peaking in April and troughing in October), becoming strictly stationary after week-over-week first differencing with strong short-run autocorrelation.
- **SO2 (Price-Only Model Benchmarking):** Among price-only models evaluated across the 59 scored walk-forward origins, **ARIMAX+Fourier (Base)** achieves the lowest error (MAE = ₱0.688/kg, RMSE = ₱0.995/kg, MAPE = 1.46%), outperforming 4-week naive persistence by a statistically significant 14.83% (HLN-DM $p = 0.0473$) and surpassing both Random Forest and Gradient Boosting.
- **SO3 (Exogenous Shock Ablation):** Adding lagged Luzon/NCR typhoon, NCR regular diesel, and import-cost shock indicators individually or combined fails to satisfy the pre-specified accuracy criterion ($\ge 5.0\%$ MAE reduction over same-family Base and HLN-DM $p < 0.05$) in any model family, establishing a validated null incremental shock effect at the 4-week horizon.
- **SO4 (Lag Structure and Feature Contribution):** Out-of-sample TreeSHAP and ARIMAX diagnostics show that own-price lags and yearly Fourier seasonality account for roughly 68–70% of predictive attribution, while import-cost lags lead among exogenous predictors (~14–16%) ahead of diesel (~9–12%) and typhoon intensity (~5–6%), with non-typhoon dry-season weeks exhibiting larger forecast errors than typhoon-affected wet-season weeks.

## 5.2 Recommendations and Deployment / Monitoring Plan

Public food-security planners and institutional buyers should deploy **ARIMAX+Fourier (Base)** as a lightweight, weekly 4-week-ahead decision-support supplement alongside contemporaneous *Bantay Presyo* monitoring bulletins, while running `Gradient Boosting (Base+AllShocks)` strictly in **shadow mode** so analysts can track long-run exogenous signal evolution without exposing production forecasts to multi-agency feed failures.

To operationalize this framework reliably within the Department of Agriculture–Agribusiness and Marketing Assistance Service (DA-AMAS) and the National Food Authority (NFA), we recommend a four-stage weekly deployment and governance workflow:

1. **Automated Monday 08:00 PHT Ingestion and Schema Verification (Owner: DA-AMAS Data Engineering Team):** Execute the Python ingestion pipeline and automated zero-leakage unit test suite (`tests/test_zero_leakage.py`) every Monday morning immediately after week $t-1$'s bulletin closes, enforcing `W-MON` alignment, as-of date cutoffs, and explicit flags for any delayed or missing bulletin.
2. **Weekly Forecast Generation and Procurement Alerts (Owner: DA-AMAS / NFA Supply Planning Analysts):** Produce updated 4-week-ahead level forecasts $\hat{P}(t+3)$ and projected price changes $\hat{y}(t+3)$ every Monday; trigger proactive stock-review briefings whenever the projected 4-week rise exceeds +₱1.00/kg—especially during the historically volatile January–May dry-season window.
3. **Continuous Drift Monitoring and Retraining Cadence (Owner: Analytics Lead):** Monitor rolling 8-week out-of-sample MAE and signed forecast bias weekly; execute scheduled **quarterly expanding-window retraining** (preserving the $s \le t - 4$ embargo), and trigger out-of-cycle inner-CV re-validation whenever rolling 8-week MAE breaches the ₱0.80/kg persistence threshold or two consecutive target weeks exceed ₱1.50/kg absolute error.
4. **Human-in-the-Loop Policy Override Governance (Owner: DA Policy & Food-Security Planners):** Require explicit manual override annotations whenever non-repeating government interventions—such as retail price ceilings, tariff revisions, temporary import suspensions, or subsidized rice rollouts—take effect, ensuring planners do not blindly rely on historical price-only extrapolations during structural policy breaks.

## 5.3 Directions for Future Research

1. **Extended Shock Lag Horizons and Physical Agro-Climate Indicators:** Once five or more years of weekly observations accumulate, extend exogenous shock lags from 1–4 weeks to **8–16 weeks** to align with multi-month retail adjustment horizons, and replace categorical cyclone intensity ratings with quantitative Luzon basin rainfall totals, palay crop-stage calendars, and field-level agricultural damage estimates.
2. **Multi-Region and Multi-Grade Spatial Expansion:** Broaden the zero-leakage `W-MON` walk-forward benchmark beyond Metro Manila local well-milled rice to imported well-milled and regular-milled grades alongside major Luzon surplus-producing regions (Central Luzon, Cagayan Valley, and Ilocos) to model inter-regional spatial price transmission explicitly.
3. **Regime-Switching and Zero-Shot Time-Series Foundation Models:** Evaluate explicit policy-regime indicators (as repeated policy observations become available) alongside Markov regime-switching models and zero-shot time-series foundation models to improve turning-point accuracy during abrupt, non-seasonal supply rallies.

# VI. REFERENCES

Antonio, R. J., Valera, H. G., Mishra, A. K., Pede, V., Yamano, T., & Vieira, B. O. (2024). Rice price inflation dynamics in the Philippines (MPRA Paper No. 123641) [Working paper]. Munich Personal RePEc Archive. https://mpra.ub.uni-muenchen.de/123641/

Bathan, B. M. (2026). Vertical price transmission in the Philippine rice supply chain: Responses to shocks in the post-tariffication period. The Philippine Agricultural Scientist, 109(1), 35-46. https://doi.org/10.62550/GK22125025

Bathan, B. M., Daloonpate, A., & Mahathanseth, I. (2025). The dynamics of price transmission in the Philippine rice supply chain. Journal of the International Society for Southeast Asian Agricultural Sciences (J. ISSAAS), 31(1), 63-82.

Camba, A. L. (2026). Persistent supply-chain frictions and incomplete price adjustment in Philippine rice markets: A distribution science perspective using ARIMA and machine learning models. Journal of Distribution Science, 24(4), 1-14. https://doi.org/10.15722/jds.24.04.202604.1

Department of Agriculture - Philippine Rice Research Institute. (2024). Imports and exports [Data set]. Ricelytics. https://www.philrice.gov.ph/ricelytics/impexports

Duyapat, C. (2025). Forecasting Philippine rice prices: Comparison of traditional time series and machine learning models. Journal of Mathematics and Statistics Studies, 6(6), 18-27. https://doi.org/10.32996/jmss.2025.6.6.3

Estadilla, R. J. C. (2022). Economic impacts of Rice Tariffication Law on the Philippine rice domestic market. Journal of the International Society for Southeast Asian Agricultural Sciences (J. ISSAAS), 28(1), 76-92.

Executive Order No. 39. (2023, August 31). Imposition of mandated price ceiling on rice. LawPhil. https://lawphil.net/executive/execord/eo2023/eo_39_2023.html

Executive Order No. 62. (2024, June 20). Modifying the nomenclature and rates of import duty on various products. Bureau of Customs. https://customs.gov.ph/wp-content/uploads/2024/07/20240620-EO-62-FRM.pdf

Fauziah, S., & Kurnia, A. S. (2024). Exchange rate pass-through in ITF adopting countries: Indonesia, Thailand, Philippines comparative study. Efficient: Indonesian Journal of Development Economics, 7(3), 220-228. https://doi.org/10.15294/b18cp014

Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3rd ed.). OTexts.

Ilembo, B. (2026). The nexus between fuel and food prices: A time series regression with Newey-West standard errors. African Quarterly Social Science Review, 3(2), 391-403. https://doi.org/10.51867/AQSSR.3.2.35

Manogna, R. L., Dharmaji, V., & Sarang, S. (2025). Enhancing agricultural commodity price forecasting with deep learning. Scientific Reports, 15, 20903. https://doi.org/10.1038/s41598-025-05103-z

Philippine Statistics Authority. (2023). *Family income and expenditure survey*. Philippine Statistics Authority.

Ren, W. (2024). The Impact of Typhoons on Agricultural Productivity—Evidence from Coastal Regions of China. Agricultural & Rural Studies, 2(4), 0024. https://doi.org/10.59978/ar02040024

Republic Act No. 11203. (2019, February 14). An act liberalizing the importation, exportation, and trading of rice, lifting for the purpose the quantitative import restriction on rice, and for other purposes (Rice Tariffication Law). Supreme Court E-Library. https://elibrary.judiciary.gov.ph/thebookshelf/showdocs/2/86311

Tuzahra, F., & Sulistyono, M. Y. T. (2026). Comparative analysis of ARIMAX, Support Vector Regression, and Linear Regression for rice price prediction using weather-based time series features. Journal of Applied Informatics and Computing (JAIC), 10(2), 2099-2109.

Wang, L., & Zhang, B. (2026). The promise of time-series foundation models for agricultural forecasting: Evidence from commodity prices (arXiv:2601.06371v3) [Preprint]. arXiv. https://arxiv.org/abs/2601.06371

Widarjono, A., Alam, M. M., Atmadji, E., Suseno, P., & Artiani, L. E. (2023). The asymmetric exchange rate pass-through to inflation in the selected ASEAN countries. Bulletin of Monetary Economics and Banking, 26(1), 105-124. https://doi.org/10.59091/1410-8046.2047

Yuen, K. W., Switzer, A. D., Teng, P. P. S., & Lee, J. S. H. (2024). Statistics on typhoon intensity and rice damage in Vietnam and the Philippines. GeoHazards, 5(1), 22-37. https://doi.org/10.3390/geohazards5010002
