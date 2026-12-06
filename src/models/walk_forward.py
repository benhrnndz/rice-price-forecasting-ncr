"""Phase 2-3 (Owner: Lester) — Expanding-window walk-forward harness & naive baselines.

Contract:
- Enforce overlapping-target training embargo via src.utils.leakage.is_training_origin_allowed.
- Evaluate 4-week Naive Persistence and 52-week Seasonal Naive across the 60-origin common
  test window (2025-09-15 to 2026-11-02), excluding imputed target weeks from scoring.
- Compute MAE, RMSE, MAPE, MASE, % MAE reduction vs. Naive Persistence, and one-sided
  Harvey-Leybourne-Newbold Diebold-Mariano (HLN-DM) tests (alpha=0.05).
"""
