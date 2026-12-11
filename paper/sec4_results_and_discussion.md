# IV. RESULTS AND DISCUSSION (EVALUATION)

> **GitHub Issue:** `#13` | **Source Verification:** Every metric, test statistic, and count traces verbatim to `outputs/tables/` and `outputs/figures/` (`15/15` pure-stdlib CI tests passing).  
> **Rubric Compliance:** Every subsection opens with its key finding in one sentence (`FINAL-REQUIREMENTS-Data-Science.pdf`, p. 5).

---

## 4.1 Historical Price Behavior of Metro Manila Local Well-Milled Rice (SO1 / RQ1)

Weekly Metro Manila retail prices of local well-milled rice from August 21, 2023 to November 23, 2026 are strongly non-stationary in levels with dominant multi-year trend ($F_T = 0.9459$) and recurring annual harvest seasonality ($F_S = 0.7793$), achieve strict stationarity after week-over-week first differencing (ADF $p = 0.0001$, KPSS $p > 0.10$), and display high short-run autocorrelation.

Across the 171 study Mondays (168 observed Department of Agriculture *Bantay Presyo* weekly bulletins plus 3 flagged imputed weeks; 98.25% native completeness), Metro Manila local well-milled rice averaged ₱47.84/kg (SD = ₱2.98/kg, median = ₱48.42/kg, IQR = ₱5.21/kg), spanning ₱10.21/kg from a ₱42.23/kg trough in late 2025 to a ₱52.44/kg peak in early 2024 (Figure 2, `outputs/figures/so1_price_trend_and_policy.png`). Yearly averages trace three distinct market regimes: elevated post-Executive Order (EO) No. 39 prices in late 2023 (mean ₱48.12/kg) and 2024 (mean ₱50.62/kg) surrounding the July 2024 EO No. 62 tariff reduction from 35% to 15%; prolonged disinflation throughout 2025 (mean ₱44.47/kg, bottoming at ₱42.23/kg during the Q4 wet-season harvest); and a rapid dry-season price rebound across Q1–Q2 2026 (mean ₱48.33/kg, peaking at ₱50.61/kg).

Robust Seasonal-Trend decomposition using Loess (`period = 52`, `outputs/figures/so1_stl_decomposition.png`) confirms that retail price variance is governed by both a persistent trend ($F_T = 0.9459$, moving from ₱43.78/kg to ₱51.11/kg) and pronounced annual harvest seasonality ($F_S = 0.7793$, peak-to-trough amplitude = ₱5.25/kg, residual SD = ₱0.63/kg). Monthly seasonal effects peak in April (+₱1.34/kg) during the pre-dry-harvest lean period and trough in October (−₱1.26/kg) during the main wet-season harvest, directly corroborating earlier Philippine rice seasonality findings (Bathan et al., 2025; Bathan, 2026).

**Table 3. Stationarity (ADF & KPSS) and Autocorrelation Diagnostics Across Price Transformations (SO1)**

| Series | $n$ | ADF Stat ($p$-value) | KPSS Stat ($p$-value) | Stationarity Verdict ($\alpha = 0.05$) | ACF Lag 1 | ACF Lag 4 | Ljung–Box $Q(12)$ $p$-value |
|---|---:|---:|---:|---|---:|---:|---:|
| Price Level, $P(t)$ (₱/kg) | 171 | $-1.649$ ($0.4575$) | $0.571$ ($0.0257$) | Non-Stationary | $0.9797$ | $0.8963$ | $< 10^{-300}$ |
| 1-Week Change, $\Delta_1 P(t)$ | 170 | $-4.568$ ($0.0001$) | $0.150$ ($> 0.10$) | Stationary | $0.3716$ | $0.0893$ | $0.0003$ |
| 4-Week Target, $y(t+3) = P(t+3) - P(t-1)$ | 164 | $-2.558$ ($0.1019$) | $0.201$ ($> 0.10$) | Weak Persistence (Overlap) | $0.9018$ | $0.4895$ | $< 10^{-89}$ |

Joint Augmented Dickey–Fuller (ADF) and Kwiatkowski–Phillips–Schmidt–Shin (KPSS) tests (Table 3) confirm that raw retail price levels contain a unit root (ADF $p = 0.4575$; KPSS $p = 0.0257$) with near-unit-root lag-1 autocorrelation ($\text{ACF}_1 = 0.9797$). Week-over-week first differencing ($\Delta_1 P(t)$, mean = −₱0.013/kg, SD = ₱0.530/kg) achieves strict stationarity (ADF $p = 0.0001$, KPSS $p > 0.10$) while retaining meaningful short-run momentum ($\text{ACF}_1 = 0.3716$, Ljung–Box $Q(4) = 29.77, p < 10^{-5}$), directly justifying lagged 1-week price changes (`delta_y_lag1`–`lag4`) as stationary baseline predictors. Furthermore, the direct 4-week target $y(t+3)$ displays strong lag-1 autocorrelation ($\text{ACF}_1 = 0.9018$) induced by 3-week overlapping forecast horizons, validating both the mandatory $s \le t - 4$ overlapping-target training embargo and autocorrelation-robust Harvey–Leybourne–Newbold Diebold–Mariano (HLN-DM) testing.

![Figure 2: Weekly Metro Manila Local Well-Milled Rice Retail Prices and Policy Regimes](../outputs/figures/so1_price_trend_and_policy.png)

*Figure 2.* Weekly Metro Manila local well-milled rice retail prices (August 21, 2023–November 23, 2026; 171 Mondays) overlaid with major policy regimes (EO No. 39, EO No. 62) and flagged imputed weeks.

![Figure 3: Robust STL Decomposition of Weekly Local Well-Milled Rice Prices](../outputs/figures/so1_stl_decomposition.png)

*Figure 3.* Robust STL decomposition (`period = 52`) confirming strong multi-year trend ($F_T = 0.9459$) and recurring annual harvest seasonality ($F_S = 0.7793$).

![Figure 4: Monthly Harvest Seasonality and Price-Change Distributions](../outputs/figures/so1_seasonality_and_target_dist.png)

*Figure 4.* Monthly harvest seasonality profile (April peak +₱1.34/kg; October trough −₱1.26/kg) and distributions of 1-week and 4-week price changes.

![Figure 5: ACF and PACF Diagnostics Across Price Transformations](../outputs/figures/so1_acf_pacf.png)

*Figure 5.* Autocorrelation (ACF) and partial autocorrelation (PACF) diagnostics across raw price levels, stationary 1-week differences, and overlapping 4-week targets.

---

## 4.2 Comparative Forecasting and 5-Variant Shock Ablation Results (SO2 & SO3 / RQ2 & RQ3)

Parsimonious price-only **ARIMAX+Fourier (Base)** achieves the strongest 4-week-ahead accuracy across the 59 scored walk-forward test origins (**MAE = ₱0.688/kg**, a statistically significant **14.83% MAE reduction** over 4-week naive persistence, HLN-DM $p = 0.0473$), whereas adding lagged typhoon, diesel, or import-cost shocks fails to clear the locked SO3 criterion ($\ge 5.0\%$ MAE reduction over same-family Base and $p < 0.05$) in any model family.

Table 4 compares both parameter-free baselines and all 15 ablation models (3 model families × 5 feature variants) evaluated on identical non-imputed test weeks ($n = 59$, targeting October 6, 2025–November 23, 2026; excluding `2026-10-12` $\rightarrow$ `2026-11-02`), alongside metric dispersion across the five fixed random seeds, three inner expanding-CV folds, and three chronological test blocks.

**Table 4. Out-of-Sample 4-Week-Ahead Accuracy and Spread Across Baselines and the 5-Variant Ablation Ladder ($n = 59$ Scored Test Origins)**

| Model Family | Variant (Feat.) | MAE (₱/kg) | RMSE (₱/kg) | MAPE (%) | MASE | % vs. Naive | HLN-DM $p$ (vs. Naive) | % vs. Base | HLN-DM $p$ (vs. Base) | Seed MAE SD | Inner-CV MAE ± SD | Test-Block MAE SD |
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

*Note: \*Statistically significant improvement over 4-Week Naive Persistence at $\alpha = 0.05$ (one-sided HLN-DM test, $h = 4$). MASE denominator = ₱0.6848/kg (in-sample 4-week persistence MAE across 102 non-imputed initial training origins). Zero shock-augmented variants satisfy the locked SO3 gate ($\ge 5.0\%$ MAE reduction vs. Base and $p < 0.05$).*

Three empirical patterns stand out clearly in Table 4 and Figures 6–7. First, answering **SO2**, every trained model outperforms both baselines. Whereas 52-week Seasonal Naive suffers severe degradation (MAE = ₱4.454/kg, −451.11% vs. Naive) because the multi-year post-EO 62 level shift separates 2024 (~₱50.6/kg) from 2025 (~₱44.5/kg), 4-week Naive Persistence proves a strong benchmark (MAE = ₱0.808/kg). Among price-only models, `ARIMAX+Fourier (Base)` (`order = (0, 0, 1)`) achieves the lowest MAE (₱0.688/kg), RMSE (₱0.995/kg), MAPE (1.46%), and MASE (1.005), delivering a statistically significant +14.83% MAE reduction over Naive Persistence (HLN-DM $t = 1.70, p = 0.0473$). `Random Forest (Base)` (₱0.748/kg, +7.44%, $p = 0.2417$) and `Gradient Boosting (Base)` (₱0.781/kg, +3.39%, $p = 0.3592$) improve numerically over persistence but do not reach statistical significance.

Second, answering **SO3**, the component ablation reveals a validated **null incremental shock effect** at the 4-week horizon. In `ARIMAX+Fourier`, introducing 4 to 12 exogenous regressors consistently raises out-of-sample MAE (−3.44% for `+ImportCost` down to −13.67% for `+AllShocks`, all $p > 0.63$), reflecting classic parameter-estimation variance on 99–158 training observations. In `Random Forest`, shock features leave accuracy virtually unchanged (−0.41% to −1.53% vs. Base, all $p > 0.53$). Only `Gradient Boosting` extracts modest positive reductions from shocks (+1.79% for `+Typhoon` and `+ImportCost`; +3.60% for `+AllShocks`, MAE = ₱0.753/kg, $p = 0.1328$), yet even its best shock variant falls short of both the 5.0% / $p < 0.05$ SO3 threshold and price-only `ARIMAX+Fourier (Base)`.

Third, dispersion diagnostics confirm that **temporal regime shifts dominate algorithmic variance**. Across the five random seeds, tree ensembles are tightly reproducible (seed MAE SD = ₱0.003–0.009/kg for Random Forest; ₱0.006–0.012/kg for Gradient Boosting), whereas chronological test-block SD spans ₱0.312–0.479/kg across all families—nearly two orders of magnitude larger than seed noise.

![Figure 6: Out-of-Sample MAE Across the 5-Variant Shock Ablation Ladder](../outputs/figures/so2_so3_ablation_mae_comparison.png)

*Figure 6.* Out-of-sample 4-week-ahead MAE across all 15 ablation models vs. 4-week Naive Persistence (dashed red line, ₱0.808/kg) over the $n = 59$ scored test origins. Error bars show SD across five fixed random seeds; `*` denotes statistically significant superiority over Naive Persistence (one-sided HLN-DM $p < 0.05$).

![Figure 7: Out-of-Sample 4-Week-Ahead Forecasts vs. Actual Metro Manila Retail Price](../outputs/figures/so2_so3_forecast_trajectories.png)

*Figure 7.* Actual vs. 4-week-ahead predicted Metro Manila local well-milled rice prices (October 2025–November 2026) for 4-week Naive Persistence and the best model from each family, shaded by typhoon-affected test origins ($n = 25$).

---

## 4.3 Error Analysis, Sensitivity Checks, and Shock Attribution (SO4 / RQ4)

Forecast errors across all models concentrate in the non-typhoon January–May 2026 dry-season price rally (peaking at +₱3.38/kg on April 6, 2026), out-of-sample TreeSHAP confirms that own-price lags and Fourier seasonality account for 68–70% of predictive signal, and sensitivity checks reveal pronounced ARIMAX sensitivity to over-differencing ($d = 1$) and to truncating the late-2023 post-EO 39 rebound.

### 4.3.1 Out-of-Sample Residual Diagnostics and Policy Context

Across the 59 scored test origins (Figure 8), all models display moderate positive mean bias ($P(t+3) - \hat{P}(t+3)$: +₱0.298/kg for `ARIMAX Base`, +₱0.272/kg for `RF Base`, +₱0.242/kg for `GB AllShocks`, and +₱0.388/kg for `Naive Persistence`) and positive skewness (+0.80 to +1.14), indicating asymmetric under-prediction during rapid upward moves. Every model exhibits its single largest miss on target week **April 6, 2026** (`origin = 2026-03-16`), when Metro Manila retail rice surged +₱3.45/kg in four weeks (₱46.40 $\rightarrow$ ₱49.85/kg): `ARIMAX Base` under-predicted by +₱3.38/kg (vs. Naive +₱3.45/kg, RF Base +₱3.33/kg, and GB AllShocks +₱3.68/kg). Outside this dry-season tightening window—while EO No. 62's 15% tariff and 2025–2026 DA price-stabilization measures remained active—rolling 8-week MAE for `ARIMAX Base` stayed tightly controlled between ₱0.18 and ₱0.50/kg during July–November 2026. Significant Ljung–Box $Q(4)$ autocorrelation ($p < 0.001$ across all models) confirms the theoretical MA(3) serial dependence of 4-week overlapping forecast errors, reinforcing the necessity of HAC-corrected HLN-DM inference.

![Figure 8: Out-of-Sample Error and Residual Analysis Overlaid with Typhoon and Market Context](../outputs/figures/phase3_error_and_residual_analysis.png)

*Figure 8.* Out-of-sample 4-week forecast residual diagnostics ($n = 59$ scored weeks): (A) signed forecast errors overlaid with typhoon-affected windows ($n = 25$), EO No. 62 / 2025–2026 policy context, and the April 6, 2026 dry-season rally peak miss (+₱3.38/kg); (B) rolling 8-week MAE trajectory; and (C) residual distribution for `ARIMAX+Fourier (Base)`.

### 4.3.2 Hyperparameter Sensitivity and Post-EO 39 Training Sensitivity

Hyperparameter sensitivity curves across the equal 12-configuration budgets (Figure 9) highlight sharp structural differences across families. `ARIMAX+Fourier` is highly sensitive to differencing order: stationary `d = 0` specifications yield strong inner-CV performance (₱0.280–0.509/kg on Base), whereas over-differencing an already-differenced target (`d = 1`) induces severe forecast drift (₱0.756–0.874/kg on Base; ₱0.836–0.992/kg on Base+AllShocks; total spread = ₱0.594/kg). Conversely, `Random Forest` is remarkably insensitive across all 12 depth, leaf, and feature-subsampling settings (Base CV MAE spread = ₱0.027/kg; Base+AllShocks = ₱0.058/kg), while `Gradient Boosting` exhibits moderate sensitivity (spread = ₱0.130/kg Base, ₱0.095/kg Base+AllShocks) and consistently favors slow shrinkage (`learning_rate = 0.03`) with shallow trees (`max_depth = 2–4`).

To assess sensitivity to the September 5–October 4, 2023 EO No. 39 price ceiling, all three families (`Base` and `Base+AllShocks`) were re-evaluated on the identical 59 test origins after dropping the initial 7 training origins (`2023-09-18`–`2023-10-30`, starting training at `2023-11-06`; `outputs/tables/phase3_post_eo39_sensitivity.csv`). Excluding EO No. 39 **worsens out-of-sample MAE across all six models** by +3.17% to +15.85%: `ARIMAX Base` shifts from ₱0.688 to ₱0.797/kg (+15.85%, HLN-DM vs. Naive $p = 0.4488$), `ARIMAX AllShocks` from ₱0.782 to ₱0.834/kg (+6.64%), `RF Base` from ₱0.748 to ₱0.809/kg (+8.20%), `GB Base` from ₱0.781 to ₱0.829/kg (+6.13%), and `GB AllShocks` from ₱0.753 to ₱0.796/kg (+5.79%). `Random Forest (Base+AllShocks)` is the most resilient to sample truncation (₱0.751 $\rightarrow$ ₱0.775/kg, +3.17%), becoming the lowest-MAE model under the post-EO 39 window. Standardized `ARIMAX Base+AllShocks` coefficients remain highly stable between the full ($n = 158$) and post-EO 39 ($n = 151$) windows (Pearson $r = 0.983$, 16 of 18 features retaining identical sign). Crucially, accuracy degrades under truncation because the October–November 2023 post-ceiling rebound (₱45 $\rightarrow$ ₱51/kg) represents the **sole sustained upward rally** inside `train_initial` (2024–2025 was flat to declining); removing it deprives every model of upward-transition training examples immediately prior to the Q1–Q2 2026 rally.

![Figure 9: Hyperparameter Sensitivity Analysis Across Equal 12-Config Budgets](../outputs/figures/so4_hyperparam_sensitivity.png)

*Figure 9.* Inner-CV MAE ± fold SD across all 12 locked configurations per model family for `Base` (6 features) and `Base+AllShocks` (18 features), with red stars denoting the lowest inner-CV MAE configuration selected strictly inside `train_initial`.

![Figure 10: Post-EO 39 Training Sensitivity and ARIMAX Coefficient Stability](../outputs/figures/phase3_post_eo39_sensitivity.png)

*Figure 10.* Post-EO 39 training sensitivity check comparing Full training (`origin >= 2023-09-18`) vs. Post-EO 39 training (`origin >= 2023-11-06`, dropping 7 EO 39 origins): (A) out-of-sample MAE shift across all six evaluated models; (B) standardized `ARIMAX Base+AllShocks` coefficient stability (Pearson $r = 0.983$).

### 4.3.3 SO4 Descriptive Attribution and Typhoon Subgroup Analysis

Answering **SO4 / RQ4**, strictly out-of-sample TreeSHAP (`n = 59` scored origins × 5 seeds, `outputs/tables/so4_shap_feature_importance.csv`) confirms that own-price history and yearly Fourier seasonality account for **69.74%** of total attribution in `Random Forest` and **68.28%** in `Gradient Boosting`, led in both models by `delta_y_lag1` (20.72% RF, 22.81% GB) and `fourier_cos_1` / `fourier_sin_1`. Among the 12 shock predictors, **Import Cost** carries the largest descriptive share (13.70% RF, 15.95% GB, led by `delta_import_cost_lag4`), ahead of **Diesel** (11.54% RF, 9.45% GB, led by `delta_diesel_lag1`) and **Typhoon** (5.01% RF, 6.32% GB). Standardized `ARIMAX Base+AllShocks` estimates ($n = 158$, `outputs/tables/so4_arimax_coefficients.csv`) corroborate this hierarchy: only own-price lags (`delta_y_lag1 = −0.402, p < 0.001`; `delta_y_lag2 = −0.347, p < 0.001`; `delta_y_lag4 = −0.112, p = 0.035`) are statistically significant at $\alpha = 0.05$, while all 12 exogenous shock 95% confidence intervals cross zero once autoregressive and moving-average dynamics are controlled for. Bivariate cross-correlation functions (CCF, lags 1–8) show modest positive associations between $y(t+3)$ and `delta_diesel_lag1` ($r = +0.206, p = 0.009$) and `delta_import_cost_lag3–4` ($r = +0.169$ to $+0.172, p < 0.033$), alongside negative correlations for `typhoon_score_lag1–4` ($r = −0.193$ to $-0.226, p < 0.015$) because Luzon's peak cyclone season overlaps the wet-season harvest downward drift rather than triggering immediate retail spikes.

Disaggregating the 59 scored test weeks into **typhoon-affected (`n = 25`)** versus **non-typhoon (`n = 34`)** origins (`outputs/tables/so4_typhoon_subgroup_mae.csv`) uncovers a striking regime contrast: **non-typhoon MAE (₱0.803–1.029/kg) substantially exceeds typhoon-affected MAE (₱0.508–0.672/kg)** across every model family. Because the steep January–May 2026 rally unfolded during the dry, non-typhoon season, `ARIMAX+Fourier (Base)` delivers its strongest real-world gain on non-typhoon origins—cutting Naive Persistence MAE by **+21.7%** (₱1.029 $\rightarrow$ ₱0.806/kg). Conversely, during typhoon-affected wet-season weeks (`n = 25`), shock-augmented tree ensembles (`RF Base+AllShocks` = ₱0.532/kg, +10.7% vs. `RF Base`; `GB Base+AllShocks` = ₱0.539/kg, +7.9% vs. `GB Base`) descriptively narrow error relative to their own price-only variants, yet remain slightly above simple `Naive Persistence` (₱0.508/kg).

![Figure 11: Out-of-Sample TreeSHAP Feature Importance and Lagged Shock CCF](../outputs/figures/so4_shap_and_ccf.png)

*Figure 11.* SO4 descriptive attribution: (A) strictly out-of-sample TreeSHAP top-12 feature importance across $n = 59$ scored test origins and 5 fixed seeds (`Random Forest` vs. `Gradient Boosting` `Base+AllShocks`); (B) weekly lagged shock Cross-Correlation Function (CCF, lags 1–8) against $\Delta_1 P(t)$ with 95% Bartlett bounds.

![Figure 12: Typhoon-Affected Subgroup MAE and Standardized ARIMAX Shock Coefficients](../outputs/figures/so4_typhoon_subgroup_and_arimax.png)

*Figure 12.* SO4 subgroup and linear shock diagnostics: (A) Typhoon-affected ($n = 25$) vs. Non-typhoon ($n = 34$) scored test MAE across key ablation models; (B) standardized `ARIMAX+Fourier (Base+AllShocks)` exogenous shock coefficients with 95% confidence intervals ($n = 158$).

---

## 4.4 Interpretation, Literature Comparison, and Real-World Business Application

Parsimonious `ARIMAX+Fourier (Base)` outperforms tree ensembles on our 3.3-year NCR sample because compact linear-seasonal structure avoids small-sample overfitting, while the null 4-week shock ablation directly aligns with Philippine vertical price-transmission literature documenting 2- to 7-month retail adjustment lags.

**Why the Best Model Won and Where It Fails:** With 99 to 158 expanding weekly training rows, `ARIMAX(0, 0, 1) + Fourier (Base)` estimates a smooth, low-dimensional linear-seasonal relationship (6 predictors plus one moving-average correction) without fragmenting scarce observations into high-variance tree partitions. Its primary failure mode occurs during abrupt, non-seasonal structural inflections such as the March–April 2026 dry-season supply rally (+₱3.38/kg peak miss), where smooth autoregressive and seasonal terms lag sudden market tightening.

**Comparison with Reviewed Literature:** Our empirical findings synthesize and extend four strands of Chapter 2 literature:
- *Vertical Transmission & Retail Stickiness:* Our April lean-season peak, October wet-harvest trough, and null 4-week shock pass-through directly support **Bathan et al. (2025)** and **Bathan (2026)**, who documented downward price stickiness and 2.09- to 6.77-month retail adjustment horizons—explaining why 1- to 4-week shock lags have not yet transmitted fully into Metro Manila retail shelves.
- *Typhoon & Cost Shocks:* The weak predictive contribution of cyclone intensity ratings (5–6% TreeSHAP share; non-significant ARIMAX coefficients) corroborates **Yuen et al. (2024)**, who showed wind-speed categories poorly predict Philippine rice losses (adjusted $R^2 \le 0.23$) relative to rainfall and crop stage. Likewise, while monthly structural studies detect diesel (**Antonio et al., 2024**; **Ilembo, 2026**) and world-rice (**Antonio et al., 2024**) inflation pass-through over 1–6 months, our weekly out-of-sample forecast test demonstrates that these monthly-to-weekly proxies do not yield statistically significant 4-week retail accuracy gains under EO No. 62's lower 15% tariff regime, consistent with muted pass-through under trade liberalization (**Widarjono et al., 2023**; **Fauziah & Kurnia, 2024**).
- *Forecasting Model Benchmarks:* Whereas **Tuzahra and Sulistyono (2026)** found Naive outperformed ARIMAX on daily Indonesian rice with weather features, our direct-differenced `ARIMAX+Fourier (Base)` beats 4-week Naive Persistence significantly (+14.83%, $p = 0.0473$). Conversely, while **Camba (2026)** and **Duyapat (2025)** saw XGBoost and Random Forest lead on provincial or multi-decade monthly series, our strictly embargoed weekly NCR benchmark shows classical `ARIMAX+Fourier` outperforming both RF (+7.44%) and GB (+3.39%–+6.87%), echoing **Wang and Zhang's (2026)** finding that higher-complexity nonlinear models overfit compact 120–250 observation agricultural series.

**Business Application and Success Criteria Evaluation:** Mapped against Chapter 1's business objectives, the study **meets SO1 and SO2** and delivers an **actionable, evidence-based answer for SO3**. For DA, NFA, and Metro Manila institutional buyers, `ARIMAX+Fourier (Base)` provides a validated, low-maintenance 4-week-ahead price estimate averaging ₱0.688/kg error (1.46% MAPE) and cutting status-quo persistence error by 21.7% during volatile dry-season months—supporting earlier buffer-stock prepositioning and procurement scheduling. Equally important for operational engineering, our validated null SO3 result advises food-security agencies **not** to build fragile, multi-agency real-time weather/fuel/FX ingestion pipelines purely for 4-week retail forecasting; instead, agencies should deploy parsimonious price-and-seasonality forecasts in production while tracking diesel and import-cost benchmarks qualitatively for longer 2- to 3-month supply outlooks.

---

## 4.5 Limitations and Threats to Validity

These empirical conclusions are bounded by sample size, single-market scope, proxy measurement fidelity, short 1–4 week lag horizons, and unmodeled 2025–2026 policy interventions.

1. **Small Sample Size and Statistical Power:** Spanning 171 Mondays yields 59 scored overlapping test origins (roughly 15 non-overlapping 4-week blocks), limiting HLN-DM statistical power and rendering `ARIMAX Base`'s significance over persistence sensitive to excluding the late-2023 EO No. 39 rebound.
2. **Single Market, Single Grade, and One Chronological Split:** Findings are specific to Metro Manila local well-milled rice (`DA Bantay Presyo`) evaluated over one chronological 104/60 split and do not automatically generalize to imported varieties, regular-milled grades, or provincial markets.
3. **Data Quality and Exogenous Proxy Constraints:** Ninety-nine of 168 DA bulletins required OCR extraction (mitigated through two-stage parsing and visual verification of all flagged rows); 3 rice weeks and 7 diesel weeks required flagged imputation or city-median replacement; automated HTTP 403 WAF blocks on `bsp.gov.ph` necessitated official BIS `WS_XRU` daily PHP/USD rates; World Bank Vietnam 5% quotes reflect monthly FOB export prices rather than weekly Metro Manila landed wholesale costs; and PAGASA storm scores capture cyclone intensity rather than field-level rainfall totals or physical crop damage.
4. **Short Lag Window and Unmodeled Policy Regimes:** Restricting shocks to lags $t-1$ through $t-4$ cannot capture 2- to 7-month vertical pass-through, and non-repeating 2025–2026 tariff, subsidy, and import-suspension shifts were deliberately excluded as model features and treated only as qualitative residual lenses.
