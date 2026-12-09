# 4-Week-Ahead Retail Price Forecasting of Local Well-Milled Rice in Metro Manila Using Classical Time-Series and Machine Learning Models with Lagged Supply and Cost Shocks

*Data Science Project Proposal — BSIT 3-5 (CRISP-DM Framework)*

**Group 2 — BSIT 3-5**

*[Author Names, Institution Affiliation, and Contact Information Placeholder]*

**ABSTRACT**

Retail price volatility in staple rice disproportionately strains low-income households in Metro Manila, a rice-deficit urban center reliant on inter-regional supply. While the Department of Agriculture (DA) Bantay Presyo bulletins track contemporaneous weekly prices, planners lack validated multi-week forward estimates. This study proposes a direct 4-week-ahead forecasting framework (y(t+3) = P(t+3) − P(t−1)) for weekly Metro Manila local well-milled rice prices from August 21, 2023 to November 23, 2026 (171 Mondays; 168 non-imputed records). Following CRISP-DM under strict Monday 08:00 PHT data-availability rules and an s ≤ t−4 overlapping-target embargo, the pipeline benchmarks ARIMA/ARIMAX with yearly Fourier terms, Random Forest, and Gradient Boosting across five ablation variants (Base, +Typhoon, +Diesel, +ImportCost, and +AllShocks) against 4-week naive persistence and 52-week seasonal naive baselines over 60 walk-forward test origins. Forecast accuracy is evaluated via MAE, RMSE, MAPE, MASE, one-sided Harvey–Leybourne–Newbold Diebold–Mariano tests (p < 0.05), a ≥ 5.0% MAE reduction threshold, and SHAP diagnostics. Sections I and II present the business understanding and literature review; Sections III through V are placeholders pending execution.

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

| **[SECTION PLACEHOLDER — CHAPTER 3 PENDING EXECUTION]** *This section will be populated upon completion of data extraction, cleaning, and walk-forward modeling.* |
|---------------------------------------------------------------------------------------------------------------------------------------------------------------------|

## 3.1 Research Design

*[Placeholder: Detail the experimental, quantitative time-series forecasting design following the CRISP-DM lifecycle, including the direct 4-week-ahead target y(t+3) = P(t+3) − P(t−1) and zero-leakage protocol.]*

## 3.2 Data Understanding

*[Placeholder: Document source audits, sample size (171 Mondays, 168 non-imputed DA Bantay Presyo records), variable definitions, missing-week quality checks, and exploratory decomposition / ADF / KPSS / ACF / PACF findings.]*

## 3.3 Data Preparation

*[Placeholder: Detail W-MON alignment, missing-value handling (1 daily-imputed 2026 week; 2 ffill 2024 weeks), week-over-week Δ transformations, lag engineering (t−1 to t−4), Fourier seasonality terms, and the 104-origin expanding training / 60-origin test split with the s ≤ t−4 embargo.]*

## 3.4 Modeling

*[Placeholder: Specify the 4-week persistence and 52-week seasonal naive baselines, ARIMA/ARIMAX with Fourier terms, Random Forest, Gradient Boosting, equal hyperparameter tuning budgets, and Python environment (pandas, statsmodels, scikit-learn, scipy, shap, pdfplumber).]*

## 3.5 Evaluation Design

*[Placeholder: Specify MAE, RMSE, MAPE, MASE, % MAE Reduction, one-sided HLN-DM test (p < 0.05), ≥ 5.0% MAE threshold, post-EO 39 sensitivity check, and SHAP / CCF attribution.]*

## 3.6 Ethical Considerations

*[Placeholder: Address public-domain government and institutional data licenses (DA, DOE, PAGASA, BSP, World Bank), absence of personally identifiable information, potential reporting bias, and responsible use as a decision-support tool.]*

# IV. RESULTS AND DISCUSSION (EVALUATION)

| **[SECTION PLACEHOLDER — CHAPTER 4 PENDING MODELING]** *Results tables, figures, statistical tests, and residual diagnostics will be inserted after walk-forward evaluation.* |
|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|

## 4.1 Comparative Forecasting Results

*[Placeholder: Present side-by-side performance tables and forecast plots comparing 4-week persistence, 52-week seasonal naive, ARIMA/ARIMAX, Random Forest, and Gradient Boosting across Base, +Typhoon, +Diesel, +ImportCost, and +AllShocks.]*

## 4.2 Error Analysis, Sensitivity, and Feature Attribution

*[Placeholder: Analyze HLN-DM test outcomes, why model families differ, subgroup errors on typhoon-affected origins, post-EO 39 training sensitivity, and CCF / ARIMAX / SHAP diagnostics.]*

## 4.3 Real-World Application

*[Placeholder: Discuss practical implications of the forecasting results for DA, NFA, and Metro Manila market participants in proactive supply, buffer-stock, and procurement planning.]*

## 4.4 Limitations and Threats to Validity

*[Placeholder: Evaluate internal, external, and statistical-power limitations arising from the 60-origin overlapping test window, sparse Luzon typhoon occurrences, and unmodeled 2025–2026 policy shifts.]*

# V. CONCLUSION AND RECOMMENDATIONS (DEPLOYMENT)

| **[SECTION PLACEHOLDER — CHAPTER 5 PENDING EVALUATION]** *Final conclusions, deployment architecture, and future research directions will be completed after Chapter 4.* |
|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|

## 5.1 Major Findings and Answers to Objectives

*[Placeholder: Synthesize major empirical findings mapped directly to General Objective and SO1–SO4.]*

## 5.2 Recommendations and Deployment/Monitoring Plan

*[Placeholder: Outline actionable recommendations for food-security planners and specify a weekly W-MON automated ingestion, forecasting, and drift-monitoring workflow.]*

## 5.3 Directions for Future Research

*[Placeholder: Recommend extensions to other rice grades, provincial markets, quantitative rainfall-intensity indices, or explicit regime-switching / foundation-model architectures.]*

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
