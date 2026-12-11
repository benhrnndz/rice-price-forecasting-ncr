# V. CONCLUSION AND RECOMMENDATIONS (DEPLOYMENT)

> **GitHub Issue:** `#13` | **Rubric Compliance:** Answers each objective in one sentence, presents an operational deployment and monitoring plan, provides three future research directions, and introduces **no new results and no new sources** (`FINAL-REQUIREMENTS-Data-Science.pdf`, p. 5).

---

## 5.1 Major Findings and Answers to Objectives

- **General Objective:** This study developed and validated a zero-leakage direct 4-week-ahead forecasting framework for Metro Manila local well-milled rice prices, establishing that a parsimonious classical price-and-seasonality model significantly outperforms 4-week naive persistence whereas lagged typhoon, diesel, and import-cost indicators do not deliver statistically significant incremental accuracy.
- **SO1 (Historical Price Behavior):** Weekly Metro Manila local well-milled rice prices (August 2023–November 2026) are non-stationary in levels with strong trend ($F_T = 0.9459$) and recurring annual harvest seasonality ($F_S = 0.7793$, peaking in April and troughing in October), becoming strictly stationary after week-over-week first differencing with strong short-run autocorrelation.
- **SO2 (Price-Only Model Benchmarking):** Among price-only models evaluated across the 59 scored walk-forward origins, **ARIMAX+Fourier (Base)** achieves the lowest error (MAE = ₱0.688/kg, RMSE = ₱0.995/kg, MAPE = 1.46%), outperforming 4-week naive persistence by a statistically significant 14.83% (HLN-DM $p = 0.0473$) and surpassing both Random Forest and Gradient Boosting.
- **SO3 (Exogenous Shock Ablation):** Adding lagged Luzon/NCR typhoon, NCR regular diesel, and import-cost shock indicators individually or combined fails to satisfy the pre-specified accuracy criterion ($\ge 5.0\%$ MAE reduction over same-family Base and HLN-DM $p < 0.05$) in any model family, establishing a validated null incremental shock effect at the 4-week horizon.
- **SO4 (Lag Structure and Feature Contribution):** Out-of-sample TreeSHAP and ARIMAX diagnostics show that own-price lags and yearly Fourier seasonality account for roughly 68–70% of predictive attribution, while import-cost lags lead among exogenous predictors (~14–16%) ahead of diesel (~9–12%) and typhoon intensity (~5–6%), with non-typhoon dry-season weeks exhibiting larger forecast errors than typhoon-affected wet-season weeks.

---

## 5.2 Recommendations and Deployment / Monitoring Plan

Public food-security planners and institutional buyers should deploy **ARIMAX+Fourier (Base)** as a lightweight, weekly 4-week-ahead decision-support supplement alongside contemporaneous *Bantay Presyo* monitoring bulletins, while running `Gradient Boosting (Base+AllShocks)` strictly in **shadow mode** so analysts can track long-run exogenous signal evolution without exposing production forecasts to multi-agency feed failures.

To operationalize this framework reliably within the Department of Agriculture–Agribusiness and Marketing Assistance Service (DA-AMAS) and the National Food Authority (NFA), we recommend a four-stage weekly deployment and governance workflow:

1. **Automated Monday 08:00 PHT Ingestion and Schema Verification (Owner: DA-AMAS Data Engineering Team):** Execute the Python ingestion pipeline and automated zero-leakage unit test suite (`tests/test_zero_leakage.py`) every Monday morning immediately after week $t-1$'s bulletin closes, enforcing `W-MON` alignment, as-of date cutoffs, and explicit flags for any delayed or missing bulletin.
2. **Weekly Forecast Generation and Procurement Alerts (Owner: DA-AMAS / NFA Supply Planning Analysts):** Produce updated 4-week-ahead level forecasts $\hat{P}(t+3)$ and projected price changes $\hat{y}(t+3)$ every Monday; trigger proactive stock-review briefings whenever the projected 4-week rise exceeds +₱1.00/kg—especially during the historically volatile January–May dry-season window.
3. **Continuous Drift Monitoring and Retraining Cadence (Owner: Analytics Lead):** Monitor rolling 8-week out-of-sample MAE and signed forecast bias weekly; execute scheduled **quarterly expanding-window retraining** (preserving the $s \le t - 4$ embargo), and trigger out-of-cycle inner-CV re-validation whenever rolling 8-week MAE breaches the ₱0.80/kg persistence threshold or two consecutive target weeks exceed ₱1.50/kg absolute error.
4. **Human-in-the-Loop Policy Override Governance (Owner: DA Policy & Food-Security Planners):** Require explicit manual override annotations whenever non-repeating government interventions—such as retail price ceilings, tariff revisions, temporary import suspensions, or subsidized rice rollouts—take effect, ensuring planners do not rely blindly on historical price-only extrapolations during structural policy breaks.

---

## 5.3 Directions for Future Research

1. **Extended Shock Lag Horizons and Physical Agro-Climate Indicators:** Once five or more years of weekly observations accumulate, extend exogenous shock lags from 1–4 weeks to **8–16 weeks** to align with multi-month retail adjustment horizons, and replace categorical cyclone intensity ratings with quantitative Luzon basin rainfall totals, palay crop-stage calendars, and field-level agricultural damage estimates.
2. **Multi-Region and Multi-Grade Spatial Expansion:** Broaden the zero-leakage `W-MON` walk-forward benchmark beyond Metro Manila local well-milled rice to imported well-milled and regular-milled grades alongside major Luzon surplus-producing regions (Central Luzon, Cagayan Valley, and Ilocos) to model inter-regional spatial price transmission explicitly.
3. **Regime-Switching and Zero-Shot Time-Series Foundation Models:** Evaluate explicit policy-regime indicators (as repeated policy observations become available) alongside Markov regime-switching models and zero-shot time-series foundation models to improve turning-point accuracy during abrupt, non-seasonal supply rallies.
