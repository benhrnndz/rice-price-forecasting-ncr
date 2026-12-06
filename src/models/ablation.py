"""Phase 3 (Owner: Lester) — 5-variant shock ablation across ARIMAX+Fourier, RF, and GB.

Contract:
- Ablation ladder: Base, Base+Typhoon, Base+Diesel, Base+ImportCost, Base+AllShocks.
- Use identical inner expanding-window CV hyperparameter budgets and fixed random seeds
  across all variants, recording fold/seed metric spread and hyperparameter tables.
"""
