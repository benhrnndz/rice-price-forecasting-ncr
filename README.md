# 4-Week-Ahead Retail Price Forecasting of Local Well-Milled Rice in Metro Manila

Using Classical Time-Series and Machine Learning Models with Lagged Supply and Cost Shocks (CRISP-DM).

## Team Roles & Ownership

| Member | Role | Technical Ownership | Paper & Slide Ownership |
| --- | --- | --- | --- |
| **Harold** | Member A — Data Engineering & EDA Lead | DA Bantay Presyo extraction & PSA check, DOE NCR Diesel extraction, `master_weekly_dataset.csv` + zero-leakage assertions, SO1 EDA diagnostics | Sec. III (Research Design, CRISP-DM diagram, Data Understanding & Prep, Ethics), Sec. IV (SO1 EDA), Data/EDA slides |
| **Lester** | Member B — Shocks, Modeling & Evaluation Lead | PAGASA 65+ PAR cyclone audit, BSP + World Bank Import-Cost proxy, Walk-Forward + Embargo harness, 5-variant ablation, HLN-DM, SHAP, sensitivity | Sec. III (Modeling, Hyperparameter Table, Tools/Seeds, Evaluation Design), Sec. IV (SO2–SO4, Tables/Figures, Error & Sensitivity), Modeling/Results slides |
| **Myrson** | Member C — Literature, Research Framing & ACM/Deck Lead | 15+ peer-reviewed studies (2022–2026) thematic synthesis, policy timeline verification (EO 39, EO 62, 2025–2026 interventions), ACM Word formatting (≤15 pp), APA 7th audit | Abstract, CCS Concepts, Keywords, Sec. I, Sec. II (RRL), Sec. IV (Literature Comparison, Real-World Meaning, Limitations), Sec. V (Conclusion & Deployment), Sec. VI (APA 7th References), Deck Lead (16–20 slides) |

## Repository Structure

```text
rice-price-forcasting-ncr/
├── README.md
├── requirements.txt
├── docs/
│   ├── SPEC.md                        # Locked Tab 5 spec + course rubric checklist
│   ├── WORKFLOW_AND_ASSIGNMENTS.md    # 4-phase orchestration & handoff gates
│   └── literature_matrix.csv          # Thematic synthesis matrix (>=15 studies, 2022-2026)
├── data/
│   ├── raw/                           # Raw PDFs/XLS (gitignored; see data/raw/README.md)
│   └── processed/                     # Clean CSVs & master_weekly_dataset.csv
├── src/
│   ├── utils/leakage.py               # W-MON snapping, as-of availability & embargo checks
│   ├── data/                          # Phase 1–2 extraction & master dataset builders
│   ├── models/                        # Phase 2–3 walk-forward, baselines & ablation
│   └── analysis/                      # EDA (SO1), EO 39 sensitivity & SHAP attribution
├── notebooks/                         # Clean numbered submission notebooks
├── tests/
│   └── test_zero_leakage.py           # Automated zero-leakage & date-alignment tests
├── outputs/
│   ├── figures/                       # Publication-ready plots (300 DPI)
│   └── tables/                        # Metric, hyperparameter & statistical test tables
├── paper/                             # Word/Google Docs workflow & milestone exports
└── slides/                            # 16–20 slide presentation deck
```

## Local Setup & Verification

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run zero-leakage & schema tests
python3 -m unittest discover -s tests -v
```

## Git Collaboration Workflow

1. **Keep `main` clean:** Never push experimental work directly to `main`.
2. **Branch per Issue:** Create short-lived branches named `<area>/<short-task>` (e.g., `data/da-rice`, `data/pagasa-cyclones`, `modeling/ablation`).
3. **Pull Requests & Peer Review:** Open a PR linked to the GitHub Issue. Require **1 teammate review** before merging—especially Harold ↔ Lester reviewing data and modeling PRs for zero-leakage compliance.
4. **CI Check:** GitHub Actions runs `python -m unittest discover -s tests -v` on every push and PR to `main`.

## Reference Links

- **Project Working Doc (Tab 5 Active Spec):** [Google Doc — Tab 5](https://docs.google.com/document/d/1OPgOwrjoWmuvlb0Umn7iQo-lxepV0gC8jm0VE3mMSOE/edit?tab=t.t571y66m1ci)
- **Formatting Standard:** [ACM Submission Template (Review Submission Format)](https://www.acm.org/publications/authors/submissions)
