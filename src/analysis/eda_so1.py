"""Phase 2 (Owner: Harold) — SO1 / RQ1 Exploratory Data Analysis for Metro Manila Rice Prices.

Characterizes the historical trend, annual harvest seasonality, stationarity (ADF & KPSS),
autocorrelation (ACF & PACF, Ljung-Box), missingness/imputation flags, and outliers of
weekly retail Local Well-Milled Rice prices in Metro Manila (2023-08-21 to 2026-11-23).

Outputs:
- outputs/tables/so1_descriptive_summary.csv
- outputs/tables/so1_outlier_and_imputation_audit.csv
- outputs/tables/so1_stationarity_tests.csv
- outputs/tables/so1_monthly_seasonality.csv
- outputs/tables/so1_acf_pacf_values.csv
- outputs/tables/so1_eda_summary.json
- outputs/figures/so1_price_trend_and_policy.png (300 DPI)
- outputs/figures/so1_stl_decomposition.png (300 DPI)
- outputs/figures/so1_acf_pacf.png (300 DPI)
- outputs/figures/so1_seasonality_and_target_dist.png (300 DPI)
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

from src.utils.leakage import (
    FIRST_ORIGIN,
    INITIAL_TRAIN_END_ORIGIN,
    LAST_ORIGIN,
    TEST_START_ORIGIN,
)

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[2]
RICE_CSV_PATH = REPO_ROOT / "data" / "processed" / "da_rice_weekly.csv"
TABLES_DIR = REPO_ROOT / "outputs" / "tables"
FIGURES_DIR = REPO_ROOT / "outputs" / "figures"

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def load_rice_series(csv_path: Path = RICE_CSV_PATH) -> pd.DataFrame:
    """Load da_rice_weekly.csv and compute 1-week and direct 4-week price changes."""
    df = pd.read_csv(csv_path, parse_dates=["week_start_date"])
    df = df.sort_values("week_start_date").reset_index(drop=True)
    df["local_rice_php_kg"] = df["local_rice_php_kg"].astype(float)
    df["is_imputed"] = (
        (df["rice_daily_imputed_flag"].astype(int) == 1)
        | (df["rice_ffill_flag"].astype(int) == 1)
    ).astype(int)
    df["year"] = df["week_start_date"].dt.year
    df["month"] = df["week_start_date"].dt.month

    # 1-week change: y_t - y_{t-1}
    df["delta_1w"] = df["local_rice_php_kg"].diff(1)

    # Direct 4-week modeling target aligned to forecast origin t:
    # delta_4w(t) = y_{t+3} - y_{t-1}
    df["y_t_minus_1"] = df["local_rice_php_kg"].shift(1)
    df["y_t_plus_3"] = df["local_rice_php_kg"].shift(-3)
    df["target_week_date"] = df["week_start_date"].shift(-3)
    df["is_target_imputed"] = df["is_imputed"].shift(-3)
    df["delta_4w_target"] = df["y_t_plus_3"] - df["y_t_minus_1"]
    return df


def _series_stats(s: pd.Series, label: str, subset: str) -> dict[str, Any]:
    clean = s.dropna()
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    return {
        "series": label,
        "subset": subset,
        "n": int(len(clean)),
        "mean": round(float(clean.mean()), 4),
        "std": round(float(clean.std(ddof=1)), 4),
        "min": round(float(clean.min()), 4),
        "q1": round(q1, 4),
        "median": round(float(clean.median()), 4),
        "q3": round(q3, 4),
        "max": round(float(clean.max()), 4),
        "iqr": round(q3 - q1, 4),
        "skewness": round(float(clean.skew()), 4),
        "kurtosis": round(float(clean.kurt()), 4),
    }


def build_descriptive_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics for y_t, delta_1w, and direct 4-week target delta_4w."""
    rows: list[dict[str, Any]] = [
        _series_stats(df["local_rice_php_kg"], "price_level_php_kg", "all_171_weeks"),
        _series_stats(
            df.loc[df["is_imputed"] == 0, "local_rice_php_kg"],
            "price_level_php_kg",
            "observed_168_weeks",
        ),
    ]
    for yr, grp in df.groupby("year"):
        rows.append(_series_stats(grp["local_rice_php_kg"], "price_level_php_kg", f"year_{yr}"))

    rows.append(_series_stats(df["delta_1w"], "delta_1w_php_kg", "all_170_diffs"))

    # Direct 4-week target on the exact 164 candidate forecast origins (2023-09-18..2026-11-02)
    origins = df[
        (df["week_start_date"] >= pd.Timestamp(FIRST_ORIGIN))
        & (df["week_start_date"] <= pd.Timestamp(LAST_ORIGIN))
    ]
    train_origins = origins[origins["week_start_date"] <= pd.Timestamp(INITIAL_TRAIN_END_ORIGIN)]
    test_origins = origins[origins["week_start_date"] >= pd.Timestamp(TEST_START_ORIGIN)]
    test_non_imputed = test_origins[test_origins["is_target_imputed"] == 0]

    rows.extend(
        [
            _series_stats(origins["delta_4w_target"], "delta_4w_target_php_kg", "all_164_origins"),
            _series_stats(
                train_origins["delta_4w_target"], "delta_4w_target_php_kg", "initial_train_104_origins"
            ),
            _series_stats(
                test_origins["delta_4w_target"], "delta_4w_target_php_kg", "common_test_60_origins"
            ),
            _series_stats(
                test_non_imputed["delta_4w_target"],
                "delta_4w_target_php_kg",
                "common_test_59_non_imputed",
            ),
        ]
    )
    return pd.DataFrame(rows)


def build_outlier_and_imputation_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Flag IQR (1.5x) and z-score (|z|>3) outliers on level, 1w diff, and 4w target, plus imputed rows."""
    records: list[dict[str, Any]] = []

    for col, label in (
        ("local_rice_php_kg", "price_level_php_kg"),
        ("delta_1w", "delta_1w_php_kg"),
        ("delta_4w_target", "delta_4w_target_php_kg"),
    ):
        s = df[col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mean, std = s.mean(), s.std(ddof=1)
        for idx, val in s.items():
            z = (val - mean) / std if std > 0 else 0.0
            iqr_flag = (val < lo) or (val > hi)
            z_flag = abs(z) > 3.0
            if iqr_flag or z_flag:
                records.append(
                    {
                        "week_start_date": df.loc[idx, "week_start_date"].strftime("%Y-%m-%d"),
                        "audit_type": "outlier",
                        "series": label,
                        "value": round(float(val), 4),
                        "z_score": round(float(z), 3),
                        "iqr_outlier": bool(iqr_flag),
                        "z_gt_3_outlier": bool(z_flag),
                        "notes": (
                            "EO 39 price-ceiling window (Sept-Oct 2023)"
                            if "2023-08-21" <= df.loc[idx, "week_start_date"].strftime("%Y-%m-%d") <= "2023-10-30"
                            else "High-volatility market transition"
                        ),
                    }
                )

    for _, row in df[df["is_imputed"] == 1].iterrows():
        flag_note = (
            "2026 Daily Price Index imputation (7/7 days, overlap MAE=0.007)"
            if int(row["rice_daily_imputed_flag"]) == 1
            else "Strict forward-fill from 2024-05-20 (no Daily Index in 2024)"
        )
        records.append(
            {
                "week_start_date": row["week_start_date"].strftime("%Y-%m-%d"),
                "audit_type": "imputed_week",
                "series": "price_level_php_kg",
                "value": round(float(row["local_rice_php_kg"]), 4),
                "z_score": np.nan,
                "iqr_outlier": False,
                "z_gt_3_outlier": False,
                "notes": flag_note,
            }
        )

    return pd.DataFrame(records)


def run_stationarity_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Run ADF and KPSS tests (constant and constant+trend) on level, delta_1w, and delta_4w."""
    origins = df[
        (df["week_start_date"] >= pd.Timestamp(FIRST_ORIGIN))
        & (df["week_start_date"] <= pd.Timestamp(LAST_ORIGIN))
    ]
    series_map = [
        ("price_level_php_kg", df["local_rice_php_kg"].dropna()),
        ("delta_1w_php_kg", df["delta_1w"].dropna()),
        ("delta_4w_target_php_kg", origins["delta_4w_target"].dropna()),
    ]

    rows: list[dict[str, Any]] = []
    for name, s in series_map:
        for reg, reg_label in (("c", "constant"), ("ct", "constant_and_trend")):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                adf_stat, adf_p, adf_lags, adf_nobs, adf_crit, _ = adfuller(
                    s, regression=reg, autolag="AIC"
                )
                kpss_stat, kpss_p, kpss_lags, kpss_crit = kpss(s, regression=reg, nlags="auto")

            adf_stationary = adf_p < 0.05
            kpss_stationary = kpss_p >= 0.05
            if adf_stationary and kpss_stationary:
                verdict = "Stationary" if reg == "c" else "Trend-Stationary"
            elif (not adf_stationary) and (not kpss_stationary):
                verdict = "Non-Stationary"
            elif adf_stationary and (not kpss_stationary):
                verdict = "Difference/Trend-Mixed (ADF rejects unit root; KPSS rejects level stationarity)"
            else:
                verdict = "Inconclusive / Weak Persistence (neither rejects at 5%)"

            rows.append(
                {
                    "series": name,
                    "specification": reg_label,
                    "n_obs": int(len(s)),
                    "adf_stat": round(float(adf_stat), 4),
                    "adf_pvalue": round(float(adf_p), 6),
                    "adf_lags_used": int(adf_lags),
                    "adf_crit_5pct": round(float(adf_crit["5%"]), 4),
                    "kpss_stat": round(float(kpss_stat), 4),
                    "kpss_pvalue": round(float(kpss_p), 4),
                    "kpss_lags_used": int(kpss_lags),
                    "kpss_crit_5pct": round(float(kpss_crit["5%"]), 4),
                    "verdict_alpha_05": verdict,
                }
            )
    return pd.DataFrame(rows)


def run_stl_decomposition(df: pd.DataFrame) -> tuple[Any, dict[str, float], pd.DataFrame]:
    """Run smooth annual STL decomposition (period=52, seasonal=13, trend=53) and compute strengths."""
    series = df.set_index("week_start_date")["local_rice_php_kg"]
    stl_res = STL(series, period=52, seasonal=13, trend=53, robust=False).fit()

    resid_var = float(np.var(stl_res.resid, ddof=1))
    trend_resid_var = float(np.var(stl_res.trend + stl_res.resid, ddof=1))
    seas_resid_var = float(np.var(stl_res.seasonal + stl_res.resid, ddof=1))

    trend_strength = max(0.0, 1.0 - resid_var / trend_resid_var)
    seasonal_strength = max(0.0, 1.0 - resid_var / seas_resid_var)

    df_seas = df[["week_start_date", "month", "local_rice_php_kg"]].copy()
    df_seas["stl_seasonal"] = stl_res.seasonal.values

    monthly_rows: list[dict[str, Any]] = []
    for mo in range(1, 13):
        sub = df_seas[df_seas["month"] == mo]
        monthly_rows.append(
            {
                "month_num": mo,
                "month_name": MONTH_NAMES[mo - 1],
                "n_weeks": int(len(sub)),
                "mean_price_php_kg": round(float(sub["local_rice_php_kg"].mean()), 3),
                "std_price_php_kg": round(float(sub["local_rice_php_kg"].std(ddof=1)), 3),
                "median_price_php_kg": round(float(sub["local_rice_php_kg"].median()), 3),
                "min_price_php_kg": round(float(sub["local_rice_php_kg"].min()), 2),
                "max_price_php_kg": round(float(sub["local_rice_php_kg"].max()), 2),
                "stl_seasonal_mean_php_kg": round(float(sub["stl_seasonal"].mean()), 3),
            }
        )

    strengths = {
        "stl_period": 52,
        "trend_strength_FT": round(trend_strength, 4),
        "seasonal_strength_FS": round(seasonal_strength, 4),
        "trend_min_php_kg": round(float(stl_res.trend.min()), 2),
        "trend_max_php_kg": round(float(stl_res.trend.max()), 2),
        "seasonal_amplitude_php_kg": round(float(stl_res.seasonal.max() - stl_res.seasonal.min()), 3),
        "resid_std_php_kg": round(float(np.std(stl_res.resid, ddof=1)), 3),
    }
    return stl_res, strengths, pd.DataFrame(monthly_rows)


def compute_acf_pacf_and_ljungbox(df: pd.DataFrame, max_lag: int = 52) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute ACF, PACF (lags 1..52), and Ljung-Box tests for level, delta_1w, and delta_4w."""
    origins = df[
        (df["week_start_date"] >= pd.Timestamp(FIRST_ORIGIN))
        & (df["week_start_date"] <= pd.Timestamp(LAST_ORIGIN))
    ]
    series_map = [
        ("price_level_php_kg", df["local_rice_php_kg"].dropna().values),
        ("delta_1w_php_kg", df["delta_1w"].dropna().values),
        ("delta_4w_target_php_kg", origins["delta_4w_target"].dropna().values),
    ]

    rows: list[dict[str, Any]] = []
    lb_summary: dict[str, Any] = {}

    for name, arr in series_map:
        n = len(arr)
        nlags = min(max_lag, n // 2 - 2)
        acf_vals = acf(arr, nlags=nlags, fft=False)
        pacf_vals = pacf(arr, nlags=nlags, method="ywm")
        ci95 = 1.96 / np.sqrt(n)

        for lag in range(1, nlags + 1):
            rows.append(
                {
                    "series": name,
                    "lag": lag,
                    "acf": round(float(acf_vals[lag]), 4),
                    "pacf": round(float(pacf_vals[lag]), 4),
                    "ci_95_bound": round(float(ci95), 4),
                    "acf_significant_95": bool(abs(acf_vals[lag]) > ci95),
                    "pacf_significant_95": bool(abs(pacf_vals[lag]) > ci95),
                }
            )

        lb = acorr_ljungbox(arr, lags=[4, 12, 26, 52], return_df=True)
        lb_summary[name] = {
            "n": int(n),
            "ci_95_bound": round(float(ci95), 4),
            "acf_lag1": round(float(acf_vals[1]), 4),
            "acf_lag4": round(float(acf_vals[4]), 4),
            "acf_lag52": round(float(acf_vals[52]), 4) if nlags >= 52 else None,
            "pacf_lag1": round(float(pacf_vals[1]), 4),
            "pacf_lag4": round(float(pacf_vals[4]), 4),
            "ljung_box": {
                f"lag_{int(lag)}": {
                    "lb_stat": round(float(r["lb_stat"]), 3),
                    "lb_pvalue": float(f"{r['lb_pvalue']:.3e}"),
                }
                for lag, r in lb.iterrows()
            },
        }
    return pd.DataFrame(rows), lb_summary


def plot_price_trend_and_policy(df: pd.DataFrame, out_path: Path) -> None:
    """Plot 171-week price series with 4-week MA, EO 39, EO 62, test window, and imputed points."""
    fig, ax = plt.subplots(figsize=(11, 4.8))

    dates = df["week_start_date"]
    prices = df["local_rice_php_kg"]
    ma4 = prices.rolling(4).mean()

    # Highlight EO 39 cap window & 60-origin common test window
    ax.axvspan(
        pd.Timestamp("2023-09-05"),
        pd.Timestamp("2023-10-04"),
        color="#d62728",
        alpha=0.14,
        label="EO 39 Price Ceiling (Sep 5–Oct 4, 2023)",
    )
    ax.axvline(
        pd.Timestamp("2024-07-06"),
        color="#ff7f0e",
        linestyle="--",
        linewidth=1.5,
        label="EO 62 Tariff Cut 35%→15% (Jul 2024)",
    )
    ax.axvspan(
        pd.Timestamp(TEST_START_ORIGIN),
        pd.Timestamp("2026-11-23"),
        color="#1f77b4",
        alpha=0.09,
        label="60-Origin Test Window (Sep 2025–Nov 2026)",
    )

    ax.plot(dates, prices, color="#1f4e79", linewidth=1.8, label="Weekly Retail Price (DA Local Well-Milled)")
    ax.plot(dates, ma4, color="#2ca02c", linewidth=1.3, linestyle=":", label="4-Week Moving Average")

    # Mark the 3 imputed weeks explicitly
    ffill_pts = df[df["rice_ffill_flag"] == 1]
    daily_pts = df[df["rice_daily_imputed_flag"] == 1]
    ax.scatter(
        ffill_pts["week_start_date"],
        ffill_pts["local_rice_php_kg"],
        color="#e377c2",
        edgecolor="black",
        zorder=5,
        s=45,
        marker="s",
        label="Imputed via ffill (2024-05-27, 06-03; excluded from scoring)",
    )
    ax.scatter(
        daily_pts["week_start_date"],
        daily_pts["local_rice_php_kg"],
        color="#bcbd22",
        edgecolor="black",
        zorder=5,
        s=55,
        marker="D",
        label="Imputed via 2026 Daily Index (2026-11-02; excluded from scoring)",
    )

    ax.set_title("Metro Manila Local Well-Milled Rice Weekly Retail Prices (Aug 2023 – Nov 2026)")
    ax.set_xlabel("Week Start Date (W-MON)")
    ax.set_ylabel("Retail Price (PHP / kg)")
    ax.set_ylim(41.0, 54.0)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.30),
        fontsize=8.5,
        frameon=True,
        framealpha=0.95,
        ncol=2,
    )

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_stl_decomposition(stl_res: Any, strengths: dict[str, float], out_path: Path) -> None:
    """Plot 4-panel robust STL decomposition (Observed, Trend, Seasonal, Remainder)."""
    fig, axes = plt.subplots(4, 1, figsize=(10.5, 7.6), sharex=True)
    idx = stl_res.observed.index

    panels = [
        (stl_res.observed, "Observed Price (PHP/kg)", "#1f4e79"),
        (
            stl_res.trend,
            f"Trend Component (Strength $F_T$ = {strengths['trend_strength_FT']:.3f})",
            "#d95f02",
        ),
        (
            stl_res.seasonal,
            f"Annual Seasonal Component, period=52 (Strength $F_S$ = {strengths['seasonal_strength_FS']:.3f})",
            "#1b9e77",
        ),
        (stl_res.resid, f"Remainder (SD = {strengths['resid_std_php_kg']:.2f} PHP/kg)", "#7570b3"),
    ]

    for ax, (series, title, color) in zip(axes, panels):
        if "Remainder" in title:
            ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
            ax.vlines(idx, 0.0, series.values, color=color, linewidth=1.2, alpha=0.85)
        else:
            if "Seasonal" in title:
                ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
            ax.plot(idx, series.values, color=color, linewidth=1.6)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_ylabel("PHP/kg")

    axes[-1].set_xlabel("Week Start Date (W-MON)")
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(axes[-1].get_xticklabels(), rotation=25, ha="right")

    fig.suptitle(
        "STL Time-Series Decomposition (period=52, seasonal=13, trend=53) — Metro Manila Rice",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_acf_pacf_grid(acf_df: pd.DataFrame, out_path: Path) -> None:
    """Plot 3x2 ACF/PACF grid for Price Level, 1-Week Change, and Direct 4-Week Target."""
    fig, axes = plt.subplots(3, 2, figsize=(11.5, 8.2), sharex=True)

    specs = [
        ("price_level_php_kg", "Raw Price Level ($y_t$)"),
        ("delta_1w_php_kg", "1-Week Price Change ($\\Delta_1 y_t = y_t - y_{t-1}$)"),
        ("delta_4w_target_php_kg", "Direct 4-Week Target ($\\Delta_4 y_t = y_{t+3} - y_{t-1}$)"),
    ]

    for row_idx, (key, title_prefix) in enumerate(specs):
        sub = acf_df[acf_df["series"] == key]
        lags = sub["lag"].values
        ci = float(sub["ci_95_bound"].iloc[0])

        for col_idx, (metric, col_label, color) in enumerate(
            [("acf", "ACF", "#1f4e79"), ("pacf", "PACF", "#b22222")]
        ):
            ax = axes[row_idx, col_idx]
            vals = sub[metric].values
            ax.axhline(0.0, color="black", linewidth=0.8)
            ax.axhspan(-ci, ci, color="#1f77b4", alpha=0.12)
            ax.axhline(ci, color="#1f77b4", linestyle="--", linewidth=0.8, alpha=0.7)
            ax.axhline(-ci, color="#1f77b4", linestyle="--", linewidth=0.8, alpha=0.7)
            ax.vlines(lags, 0.0, vals, color=color, linewidth=1.4)
            ax.scatter(lags, vals, color=color, s=14, zorder=3)
            ax.set_ylim(-0.6, 1.05)
            ax.set_title(f"{title_prefix} — {col_label}", fontsize=10.2)
            if col_idx == 0:
                ax.set_ylabel("Correlation")

    axes[-1, 0].set_xlabel("Lag (Weeks)")
    axes[-1, 1].set_xlabel("Lag (Weeks)")
    axes[-1, 0].set_xticks([1, 4, 8, 12, 16, 20, 26, 32, 39, 46, 52])

    fig.suptitle(
        "Autocorrelation (ACF) & Partial Autocorrelation (PACF) Diagnostics (Lags 1–52)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_seasonality_and_target_dist(df: pd.DataFrame, out_path: Path) -> None:
    """Plot calendar-month price boxplots and Train vs Test distribution of direct 4-week target."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel A: Monthly price boxplots across 2023-2026
    monthly_data = [df.loc[df["month"] == m, "local_rice_php_kg"].values for m in range(1, 13)]
    bp = ax1.boxplot(
        monthly_data,
        tick_labels=MONTH_NAMES,
        patch_artist=True,
        medianprops={"color": "#d62728", "linewidth": 1.6},
        boxprops={"facecolor": "#aec7e8", "edgecolor": "#1f4e79", "alpha": 0.8},
        whiskerprops={"color": "#1f4e79"},
        capprops={"color": "#1f4e79"},
        flierprops={"marker": "o", "markersize": 4, "markerfacecolor": "#d62728", "alpha": 0.7},
    )
    _ = bp
    means = [float(np.mean(vals)) for vals in monthly_data]
    ax1.plot(range(1, 13), means, color="#1f4e79", marker="o", markersize=4, linewidth=1.2, label="Monthly Mean")
    ax1.set_title("Calendar-Month Retail Price Distribution (2023–2026)")
    ax1.set_xlabel("Calendar Month")
    ax1.set_ylabel("Retail Price (PHP / kg)")
    ax1.legend(loc="lower left", fontsize=8.5)

    # Panel B: Direct 4-week change target (Train 104 vs Test 59 non-imputed)
    origins = df[
        (df["week_start_date"] >= pd.Timestamp(FIRST_ORIGIN))
        & (df["week_start_date"] <= pd.Timestamp(LAST_ORIGIN))
    ]
    train_y = origins.loc[origins["week_start_date"] <= pd.Timestamp(INITIAL_TRAIN_END_ORIGIN), "delta_4w_target"].dropna()
    test_y = origins.loc[
        (origins["week_start_date"] >= pd.Timestamp(TEST_START_ORIGIN))
        & (origins["is_target_imputed"] == 0),
        "delta_4w_target",
    ].dropna()

    bins = np.linspace(-3.0, 4.0, 20)
    ax2.hist(train_y, bins=bins, density=True, alpha=0.55, color="#1f4e79", edgecolor="white", label=f"Initial Train (n={len(train_y)})")
    ax2.hist(test_y, bins=bins, density=True, alpha=0.55, color="#ff7f0e", edgecolor="white", label=f"Common Test Non-Imputed (n={len(test_y)})")
    ax2.axvline(0.0, color="black", linestyle="--", linewidth=1.0, label="Zero Change (Naive Persistence)")
    ax2.set_title("Direct 4-Week Price Change Target ($\\Delta_4 y_t$) by Split")
    ax2.set_xlabel("4-Week Retail Price Change (PHP / kg)")
    ax2.set_ylabel("Density")
    ax2.legend(loc="upper right", fontsize=8.3)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_so1_eda() -> dict[str, Any]:
    """Execute full SO1/RQ1 exploratory analysis and export all tables and 300 DPI figures."""
    _configure_plot_style()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_rice_series()
    desc_df = build_descriptive_summary(df)
    outlier_df = build_outlier_and_imputation_audit(df)
    stat_df = run_stationarity_tests(df)
    stl_res, stl_strengths, monthly_df = run_stl_decomposition(df)
    acf_df, lb_summary = compute_acf_pacf_and_ljungbox(df, max_lag=52)

    desc_df.to_csv(TABLES_DIR / "so1_descriptive_summary.csv", index=False)
    outlier_df.to_csv(TABLES_DIR / "so1_outlier_and_imputation_audit.csv", index=False)
    stat_df.to_csv(TABLES_DIR / "so1_stationarity_tests.csv", index=False)
    monthly_df.to_csv(TABLES_DIR / "so1_monthly_seasonality.csv", index=False)
    acf_df.to_csv(TABLES_DIR / "so1_acf_pacf_values.csv", index=False)

    plot_price_trend_and_policy(df, FIGURES_DIR / "so1_price_trend_and_policy.png")
    plot_stl_decomposition(stl_res, stl_strengths, FIGURES_DIR / "so1_stl_decomposition.png")
    plot_acf_pacf_grid(acf_df, FIGURES_DIR / "so1_acf_pacf.png")
    plot_seasonality_and_target_dist(df, FIGURES_DIR / "so1_seasonality_and_target_dist.png")

    peak_month = monthly_df.loc[monthly_df["stl_seasonal_mean_php_kg"].idxmax()]
    trough_month = monthly_df.loc[monthly_df["stl_seasonal_mean_php_kg"].idxmin()]

    summary = {
        "study_window": {
            "start_monday": df["week_start_date"].min().strftime("%Y-%m-%d"),
            "end_monday": df["week_start_date"].max().strftime("%Y-%m-%d"),
            "total_weeks": int(len(df)),
            "observed_weekly_pdfs": int((df["is_imputed"] == 0).sum()),
            "imputed_weeks": int((df["is_imputed"] == 1).sum()),
            "completeness_pct": round(float((df["is_imputed"] == 0).mean() * 100.0), 2),
        },
        "stl_decomposition": {
            **stl_strengths,
            "seasonal_peak_month": str(peak_month["month_name"]),
            "seasonal_peak_effect_php_kg": float(peak_month["stl_seasonal_mean_php_kg"]),
            "seasonal_trough_month": str(trough_month["month_name"]),
            "seasonal_trough_effect_php_kg": float(trough_month["stl_seasonal_mean_php_kg"]),
        },
        "stationarity_tests": stat_df.to_dict(orient="records"),
        "autocorrelation_and_ljung_box": lb_summary,
        "outlier_counts": {
            "total_outlier_records": int((outlier_df["audit_type"] == "outlier").sum()),
            "level_outliers": int(
                ((outlier_df["audit_type"] == "outlier") & (outlier_df["series"] == "price_level_php_kg")).sum()
            ),
            "delta_1w_outliers": int(
                ((outlier_df["audit_type"] == "outlier") & (outlier_df["series"] == "delta_1w_php_kg")).sum()
            ),
            "delta_4w_outliers": int(
                ((outlier_df["audit_type"] == "outlier") & (outlier_df["series"] == "delta_4w_target_php_kg")).sum()
            ),
        },
    }
    (TABLES_DIR / "so1_eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== SO1 / RQ1 EDA Completed ===")
    print("STL strengths:", stl_strengths)
    print("\nStationarity Tests:")
    print(stat_df[["series", "specification", "adf_stat", "adf_pvalue", "kpss_stat", "kpss_pvalue", "verdict_alpha_05"]].to_string(index=False))
    print("\nAutocorrelation highlights:")
    for k, v in lb_summary.items():
        print(f"  {k}: ACF(1)={v['acf_lag1']}, ACF(4)={v['acf_lag4']}, ACF(52)={v['acf_lag52']}, PACF(1)={v['pacf_lag1']}, LB(4) p={v['ljung_box']['lag_4']['lb_pvalue']}")
    print("\nOutlier & Imputation Audit:")
    print(outlier_df.to_string(index=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SO1/RQ1 exploratory diagnostics on DA rice prices")
    parser.add_argument("--run", action="store_true", help="Run full SO1 EDA and export tables/figures")
    args = parser.parse_args()
    if args.run or True:
        run_so1_eda()


if __name__ == "__main__":
    main()
