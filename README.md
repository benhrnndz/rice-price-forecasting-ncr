# 4-Week-Ahead Retail Price Forecasting of Local Well-Milled Rice in Metro Manila

Using Classical Time-Series and Machine Learning Models with Lagged Supply and Cost Shocks (CRISP-DM).

## Verified Key Findings (`n = 59` Scored Walk-Forward Test Origins, Oct 2025 – Nov 2026)

| Objective | Key Verified Result | Primary Artifacts |
|---|---|---|
| **SO1 (EDA)** | Retail prices (`171` Mondays, `2023-08-21`–`2026-11-23`; mean ₱47.84/kg, range ₱42.23–₱52.44/kg) are non-stationary in levels (`ADF p = 0.4575`, `KPSS p = 0.0257`), stationary in 1-week differences (`ADF p = 0.0001`), with strong trend ($F_T = 0.9459$) and harvest seasonality ($F_S = 0.7793$; Apr peak +₱1.34/kg, Oct trough −₱1.26/kg). | `notebooks/02_eda_so1.ipynb`, `outputs/tables/so1_*`, `outputs/figures/so1_*` |
| **SO2 (Baselines)** | All 15 models beat 4-week Naive Persistence (`MAE = ₱0.808/kg`) and 52-week Seasonal Naive (`MAE = ₱4.454/kg`). Best overall & price-only model: **`ARIMAX + Fourier (Base)`** (`order=(0,0,1)`): **MAE = ₱0.688/kg** (`RMSE = ₱0.995/kg`, `MAPE = 1.46%`, **`+14.83%` MAE reduction vs. Naive**, one-sided HLN-DM **`p = 0.0473 < 0.05`**). | `notebooks/03_modeling_and_ablation.ipynb`, `outputs/tables/phase3_ablation_summary.csv`, `outputs/figures/so2_so3_*` |
| **SO3 (Ablation)** | Validated null incremental shock effect at $h = 4$ weeks: **0 of 12** shock-augmented variants clear the locked dual gate ($\ge 5.0\%$ MAE reduction vs. same-family `Base` & HLN-DM $p < 0.05$). Best shock gain: `Gradient Boosting (Base+AllShocks)` (`+3.60%` vs. `GB Base`, `p = 0.1328`). | `src/models/ablation.py`, `outputs/tables/phase3_ablation_summary.csv` |
| **SO4 & Sensitivity** | Out-of-sample TreeSHAP (`59 origins × 5 seeds`) attributes `68–70%` to `Base` (`delta_y_lag1` #1), `13.7–16.0%` to ImportCost, `9.5–11.5%` to Diesel, `5.0–6.3%` to Typhoon. Non-typhoon MAE (`n = 34`, ₱0.80–1.03) exceeds typhoon MAE (`n = 25`, ₱0.51–0.67) due to the Jan–May 2026 dry-season rally (peak miss `+₱3.38/kg` on `2026-04-06`). Post-EO 39 truncation worsens all models (`+3.2%`–`+15.9%`) by removing the sole late-2023 upward training rebound (`ARIMAX` coef stability `r = 0.983`). | `notebooks/04_shap_error_and_sensitivity.ipynb`, `outputs/tables/so4_*`, `outputs/tables/phase3_post_eo39_*`, `outputs/figures/so4_*`, `outputs/figures/phase3_*` |

## Team Roles & Ownership

| Member | Role | Technical Ownership | Paper & Slide Ownership |
| --- | --- | --- | --- |
| **Harold** (`@benhrnndz`) | Member A — Data Engineering & EDA Lead | DA Bantay Presyo extraction & PSA check, DOE NCR Diesel extraction, `master_weekly_dataset.csv` + zero-leakage assertions, SO1 EDA, Phase 3 peer audit & post-EO 39 sensitivity, Reproducibility QA | Sec. III (CRISP-DM diagram, Data Understanding & Prep, Modeling, Ethics), Sec. IV (SO1 EDA, Error & Sensitivity), Data/EDA slides |
| **Lester** (`@lester27`) | Member B — Shocks, Modeling & Evaluation Lead | PAGASA 67-cyclone audit, World Bank + BIS Import-Cost proxy, Walk-Forward + Embargo harness & Phase 2 baselines, 5-variant ablation, HLN-DM, SHAP, hyperparameter sensitivity | Sec. III–IV (Modeling, Ablation, HLN-DM, SO4 attribution), Modeling/Results slides |
| **Myrson** (`@myrson2`) | Member C — Literature, Research Framing & ACM/Deck Lead | 15+ peer-reviewed studies (2022–2026) thematic synthesis, policy timeline verification (EO 39, EO 62, 2025–2026 interventions), ACM Word formatting ($\le 15$ pp), APA 7th audit | Abstract, CCS Concepts, Keywords, Sec. I, Sec. II (RRL), Sec. IV (Literature Comparison, Real-World Meaning, Limitations), Sec. V (Conclusion & Deployment), Sec. VI (APA 7th References), Deck Lead (16–20 slides) |

## Repository Structure

```text
rice-price-forecasting-ncr/
├── README.md
├── requirements.txt                   # Core dependency bounds
├── requirements-lock.txt              # Exact pinned Python 3.13.16 environment (pip freeze)
├── docs/
│   ├── SPEC.md                        # Locked Tab 5 spec + course rubric QA checklist
│   ├── WORKFLOW_AND_ASSIGNMENTS.md    # 4-phase orchestration & handoff gates
│   └── literature_matrix.csv          # Thematic synthesis matrix (2022–2026 studies)
├── data/
│   ├── raw/                           # Raw PDFs/XLS (gitignored; see data/raw/README.md)
│   └── processed/                     # Validated CSVs & master_weekly_dataset.csv (164 x 31)
├── src/
│   ├── utils/leakage.py               # W-MON snapping, as-of availability & s <= t-4 embargo
│   ├── data/                          # Phase 1–2 extractors & build_master.py
│   ├── models/                        # walk_forward.py & ablation.py (15 models + 2 baselines)
│   └── analysis/                      # eda_so1.py, shap_attribution.py & audit_and_sensitivity.py
├── notebooks/                         # 4 verified end-to-end submission notebooks (01–04)
├── tests/
│   └── test_zero_leakage.py           # 15 pure-stdlib CI tests (zero leakage, schemas, parity)
├── outputs/
│   ├── figures/                       # 12 publication-ready 300 DPI figures
│   └── tables/                        # All verified audit JSONs, metrics, SHAP & sensitivity CSVs
├── paper/                             # Ch. 1–2, Sec. 3 & SO1 draft, ACM exports
└── slides/                            # 16–20 slide presentation deck
```

## Official Public Dataset Links

All datasets are public-domain government and multilateral sources (zero PII):
1. **DA *Bantay Presyo* Weekly & Daily Price Index (Metro Manila Local Well-Milled Rice):** https://www.da.gov.ph/price-monitoring/
2. **PSA OpenSTAT (Monthly NCR Retail Rice Cross-Validation):** https://openstat.psa.gov.ph/
3. **DOE OIMB NCR Retail Pump Prices (Regular Diesel):** https://doe.gov.ph/data-and-prices/liquid-fuels/retail-pump-prices/ncr-pump-prices
4. **PAGASA Tropical Cyclone Reports & Landfall Records:** https://bagong.pagasa.dost.gov.ph/tropical-cyclone/publications/preliminary-report
5. **World Bank Commodity Markets ("Pink Sheet" — Vietnam 5% Broken Rice):** https://www.worldbank.org/en/research/commodity-markets
6. **Bank for International Settlements (`BIS WS_XRU`, Series `D.PH.PHP.A` — Daily PHP/USD Reference Rate):** https://stats.bis.org/api/v2/data/dataflow/BIS/WS_XRU/1.0/D.PH.PHP.A *(used in place of `bsp.gov.ph` due to HTTP 403 Akamai WAF blocks on automated clients; identical currency parity)*

## Reproducibility Environment & Exact Execution Steps

- **Verified Environment:** `Python 3.13.16`, `pandas 3.1.2`, `numpy 2.5.5`, `scipy 1.18.1`, `statsmodels 0.15.0`, `scikit-learn 1.10.0`, `shap 0.54.1`, `pdfplumber 0.11.11`, `pypdfium2 5.15.2`, `rapidocr-onnxruntime 1.2.3`, `matplotlib 3.11.2`, `seaborn 0.13.2` (full freeze in [`requirements-lock.txt`](requirements-lock.txt)).
- **Fixed Random Seeds:** `(42, 102, 202, 302, 402)`.

```bash
# 1. Create virtual environment & install exact locked versions
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt

# 2. Reproduce full Phase 2–3 pipeline from validated Phase 1 CSVs
python -m src.data.build_master --run
python -m src.analysis.eda_so1 --run
python -m src.models.walk_forward
python -m src.models.ablation --run
python -m src.analysis.shap_attribution --run
python -m src.analysis.audit_and_sensitivity --run

# 3. Run all 15 automated zero-leakage, schema & metric-parity CI tests (pure stdlib)
python3 -m unittest discover -s tests -v
```

## Git Collaboration Workflow

1. **Keep `main` clean:** Never push experimental work directly to `main`.
2. **Branch per Issue:** Create short-lived branches named `<area>/<short-task>` with Conventional Commits.
3. **Pull Requests & Peer Review:** Open a PR linked to the GitHub Issue (`Closes #<N>`).
4. **CI Verification:** GitHub Actions runs `python -m unittest discover -s tests -v` (**15/15 passing, 0 skipped**) on every push and PR to `main`.

## Reference Links

- **Project Working Doc (Tab 5 Active Spec):** [Google Doc — Tab 5](https://docs.google.com/document/d/1OPgOwrjoWmuvlb0Umn7iQo-lxepV0gC8jm0VE3mMSOE/edit?tab=t.t571y66m1ci)
- **Formatting Standard:** [ACM Submission Template (Review Submission Format)](https://www.acm.org/publications/authors/submissions)
