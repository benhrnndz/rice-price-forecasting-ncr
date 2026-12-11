"""Phase 1 (Owner: Lester) — BSP USD-PHP + World Bank Pink Sheet import-cost proxy.

Contract:
- Input: Daily PHP/USD reference exchange rates (2023-07-24 to 2026-11-23 week end)
  aggregated to W-MON mean (`usd_php_weekly`) + World Bank Pink Sheet monthly
  `Rice, Viet Namese 5%` ($/mt).
  Note on FX source: `bsp.gov.ph` blocks automated HTTP requests with an Akamai WAF
  403 Access Denied response, so by default this module fetches the official Bank for
  International Settlements (BIS) SDMX daily bilateral exchange rate series
  (`WS_XRU`, `D.PH.PHP.A`, matching ECB/Frankfurter), with automatic fallback to
  Frankfurter (`api.frankfurter.dev`) and support for a local manual BSP export via
  `--bsp-file` or `data/raw/import_cost/bsp_daily_usd_php.{csv,xlsx,xls}`.
- Enforce zero-leakage monthly lag via `src.utils.leakage.world_bank_available_month`
  (days 1-7 -> month M-2; day 8+ -> month M-1).
- Compute `import_cost_php_kg = (vietnam_5pct_usd_mt / 1000.0) * usd_php_weekly`.
- Output:
  * `data/processed/import_cost_weekly.csv` (175 rows, zero missing values)
    Columns: `week_start_date, usd_php_weekly, vietnam_5pct_usd_mt, wb_reference_month, import_cost_php_kg`
  * `outputs/tables/import_cost_audit_summary.json`
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import openpyxl
import requests

from src.utils.leakage import (
    EXOG_START,
    EXPECTED_EXOG_WEEKS,
    STUDY_END_MONDAY,
    generate_monday_grid,
    snap_to_w_mon,
    world_bank_available_month,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw" / "import_cost"
PROCESSED_CSV_PATH = REPO_ROOT / "data" / "processed" / "import_cost_weekly.csv"
AUDIT_JSON_PATH = REPO_ROOT / "outputs" / "tables" / "import_cost_audit_summary.json"

WORLD_BANK_PAGE_URL = "https://www.worldbank.org/en/research/commodity-markets"
WORLD_BANK_XLSX_PATH = RAW_DIR / "CMO-Historical-Data-Monthly.xlsx"

BIS_FX_URL = (
    "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_XRU/1.0/D.PH.PHP.A"
    f"?startPeriod={EXOG_START.isoformat()}&endPeriod={(STUDY_END_MONDAY + timedelta(days=6)).isoformat()}&format=csv"
)
BIS_FX_CACHE_PATH = RAW_DIR / "bis_ws_xru_php_usd.csv"

FRANKFURTER_FX_URL = (
    f"https://api.frankfurter.dev/v1/{EXOG_START.isoformat()}..{(STUDY_END_MONDAY + timedelta(days=6)).isoformat()}"
    "?base=USD&symbols=PHP"
)
FRANKFURTER_FX_CACHE_PATH = RAW_DIR / "frankfurter_usd_php_daily.json"

MANUAL_BSP_CANDIDATES = (
    RAW_DIR / "bsp_daily_usd_php.csv",
    RAW_DIR / "bsp_daily_usd_php.xlsx",
    RAW_DIR / "bsp_daily_usd_php.xls",
)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


def _discover_world_bank_xlsx_url() -> str:
    resp = requests.get(WORLD_BANK_PAGE_URL, headers={"User-Agent": USER_AGENT}, timeout=30)
    resp.raise_for_status()
    matches = re.findall(
        r'https?://[^\s"\'<>]*CMO-Historical-Data-Monthly\.xlsx[^\s"\'<>]*',
        resp.text,
        flags=re.IGNORECASE,
    )
    if not matches:
        raise RuntimeError(f"Could not locate CMO-Historical-Data-Monthly.xlsx link on {WORLD_BANK_PAGE_URL}")
    return matches[0]


def ensure_world_bank_xlsx(refresh: bool = False) -> tuple[Path, str]:
    """Download World Bank Pink Sheet Excel if missing or refresh=True."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    wb_url = WORLD_BANK_PAGE_URL
    if refresh or not WORLD_BANK_XLSX_PATH.exists():
        wb_url = _discover_world_bank_xlsx_url()
        resp = requests.get(wb_url, headers={"User-Agent": USER_AGENT}, timeout=60)
        resp.raise_for_status()
        WORLD_BANK_XLSX_PATH.write_bytes(resp.content)
    return WORLD_BANK_XLSX_PATH, wb_url


def parse_world_bank_vietnam_rice(xlsx_path: Path) -> tuple[dict[tuple[int, int], float], str]:
    """Parse monthly Vietnam 5% Broken Rice ($/mt) from Pink Sheet `Monthly Prices` tab."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    if "Monthly Prices" not in wb.sheetnames:
        raise RuntimeError(f"Expected 'Monthly Prices' sheet in {xlsx_path}, found {wb.sheetnames}")

    ws = wb["Monthly Prices"]
    header_row_idx: int | None = None
    rice_col_idx: int | None = None
    series_header = ""

    for row_idx, row in enumerate(ws.iter_rows(values_only=True)):
        if row_idx > 20:
            break
        for col_idx, cell in enumerate(row):
            if cell is None:
                continue
            text = str(cell).strip()
            low = text.lower()
            if "rice" in low and "viet" in low and "5%" in low:
                header_row_idx = row_idx
                rice_col_idx = col_idx
                series_header = text
                break
        if rice_col_idx is not None:
            break

    if header_row_idx is None or rice_col_idx is None:
        raise RuntimeError("Could not find 'Rice, Viet Namese 5%' column in Pink Sheet")

    monthly_prices: dict[tuple[int, int], float] = {}
    for row_idx, row in enumerate(ws.iter_rows(values_only=True)):
        if row_idx <= header_row_idx or not row:
            continue
        period_raw = str(row[0] or "").strip()
        m = re.match(r"^(\d{4})M(\d{2})$", period_raw)
        if not m:
            continue
        year, month = int(m.group(1)), int(m.group(2))
        val = row[rice_col_idx] if rice_col_idx < len(row) else None
        if val is None:
            continue
        if isinstance(val, str):
            cleaned = val.strip().replace(",", "")
            if not cleaned or cleaned in {"..", "...", "…", "NA", "N/A"}:
                continue
            price = float(cleaned)
        else:
            price = float(val)
        if math.isfinite(price):
            monthly_prices[(year, month)] = price

    wb.close()
    if not monthly_prices:
        raise RuntimeError(f"Parsed zero monthly observations from {xlsx_path}")
    return monthly_prices, series_header


def _parse_date_any(raw: Any) -> date:
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    s = str(raw).strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d", "%d-%b-%Y", "%b %d, %Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized date format in FX input: {raw!r}")


def _load_manual_bsp_file(path: Path) -> dict[date, float]:
    """Parse a manually exported BSP daily PHP/USD CSV or XLSX table."""
    rows: list[list[Any]] = []
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
    elif path.suffix.lower() in {".xlsx", ".xlsm"}:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb.active
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
        wb.close()
    else:
        raise ValueError(f"Unsupported manual BSP file extension: {path}")

    rates: dict[date, float] = {}
    for row in rows:
        if len(row) < 2:
            continue
        for i in range(len(row) - 1):
            try:
                d = _parse_date_any(row[i])
            except ValueError:
                continue
            for j in range(i + 1, len(row)):
                cell = row[j]
                if cell is None:
                    continue
                try:
                    val = float(str(cell).replace(",", "").strip())
                except ValueError:
                    continue
                if 35.0 <= val <= 80.0:
                    rates[d] = val
                    break
            if d in rates:
                break
    if not rates:
        raise RuntimeError(f"No valid daily PHP/USD observations found in manual file {path}")
    return rates


def _load_bis_daily_fx(refresh: bool = False) -> dict[date, float]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if refresh or not BIS_FX_CACHE_PATH.exists():
        resp = requests.get(BIS_FX_URL, headers={"User-Agent": USER_AGENT}, timeout=60)
        resp.raise_for_status()
        BIS_FX_CACHE_PATH.write_bytes(resp.content)

    rates: dict[date, float] = {}
    with BIS_FX_CACHE_PATH.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            dt_str = (row.get("TIME_PERIOD") or "").strip()
            val_str = (row.get("OBS_VALUE") or "").strip()
            if not dt_str or not val_str:
                continue
            rates[date.fromisoformat(dt_str)] = float(val_str)
    return rates


def _load_frankfurter_daily_fx(refresh: bool = False) -> dict[date, float]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if refresh or not FRANKFURTER_FX_CACHE_PATH.exists():
        resp = requests.get(FRANKFURTER_FX_URL, headers={"User-Agent": USER_AGENT}, timeout=60)
        resp.raise_for_status()
        FRANKFURTER_FX_CACHE_PATH.write_bytes(resp.content)

    payload = json.loads(FRANKFURTER_FX_CACHE_PATH.read_text(encoding="utf-8"))
    rates: dict[date, float] = {}
    for dt_str, mapping in payload.get("rates", {}).items():
        if "PHP" in mapping and mapping["PHP"] is not None:
            rates[date.fromisoformat(dt_str)] = float(mapping["PHP"])
    return rates


def load_daily_usd_php(
    refresh: bool = False,
    bsp_file: Path | None = None,
) -> tuple[dict[date, float], dict[str, Any]]:
    """Load daily PHP/USD rates from manual BSP file (if provided/present), else BIS, else Frankfurter."""
    if bsp_file is not None:
        rates = _load_manual_bsp_file(bsp_file)
        return rates, {
            "fx_source_used": f"Manual BSP export ({bsp_file.name})",
            "fx_source_url": "https://www.bsp.gov.ph/ (local export)",
            "fx_transparency_note": "Parsed from local user-supplied BSP daily PHP/USD file.",
        }

    for candidate in MANUAL_BSP_CANDIDATES:
        if candidate.exists():
            rates = _load_manual_bsp_file(candidate)
            return rates, {
                "fx_source_used": f"Manual BSP export ({candidate.name})",
                "fx_source_url": "https://www.bsp.gov.ph/ (local export)",
                "fx_transparency_note": "Parsed from local user-supplied BSP daily PHP/USD file.",
            }

    bis_error: str | None = None
    try:
        bis_rates = _load_bis_daily_fx(refresh=refresh)
        if bis_rates and min(bis_rates) <= EXOG_START and max(bis_rates) >= STUDY_END_MONDAY:
            return bis_rates, {
                "fx_source_used": "Bank for International Settlements (BIS) WS_XRU D.PH.PHP.A",
                "fx_source_url": BIS_FX_URL,
                "fx_transparency_note": (
                    "bsp.gov.ph returns HTTP 403 (AkamaiGHost WAF) to automated HTTP clients; "
                    "using official BIS WS_XRU daily PHP/USD reference series (identical coverage "
                    "and parity with ECB/Frankfurter reference rates)."
                ),
            }
        bis_error = f"Incomplete BIS coverage: {min(bis_rates) if bis_rates else None}..{max(bis_rates) if bis_rates else None}"
    except Exception as exc:
        bis_error = str(exc)

    ff_rates = _load_frankfurter_daily_fx(refresh=refresh)
    return ff_rates, {
        "fx_source_used": "Frankfurter / ECB daily reference rates (fallback)",
        "fx_source_url": FRANKFURTER_FX_URL,
        "fx_transparency_note": (
            f"bsp.gov.ph returned HTTP 403; BIS fallback reason: {bis_error}. "
            "Used official ECB/Frankfurter daily USD->PHP series."
        ),
    }


def _year_stats(rows: list[dict[str, Any]], col: str) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[row["week_start_date"][:4]].append(float(row[col]))
    return {
        yr: {
            "weeks": len(vals),
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
            "mean": round(sum(vals) / len(vals), 4),
        }
        for yr, vals in sorted(grouped.items())
    }


def build_import_cost_dataset(
    refresh: bool = False,
    bsp_file: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build the 175-week import_cost_weekly dataset and audit summary."""
    xlsx_path, wb_url = ensure_world_bank_xlsx(refresh=refresh)
    wb_monthly, wb_header = parse_world_bank_vietnam_rice(xlsx_path)
    daily_fx, fx_meta = load_daily_usd_php(refresh=refresh, bsp_file=bsp_file)

    study_end_sunday = STUDY_END_MONDAY + timedelta(days=6)
    weekly_fx_buckets: dict[date, list[float]] = defaultdict(list)
    used_daily_count = 0
    for d, rate in daily_fx.items():
        if EXOG_START <= d <= study_end_sunday:
            weekly_fx_buckets[snap_to_w_mon(d)].append(rate)
            used_daily_count += 1

    grid = generate_monday_grid(EXOG_START, STUDY_END_MONDAY)
    if len(grid) != EXPECTED_EXOG_WEEKS:
        raise RuntimeError(f"Expected {EXPECTED_EXOG_WEEKS} Mondays, got {len(grid)}")

    rows: list[dict[str, Any]] = []
    ffill_weeks: list[str] = []
    trading_day_counts: list[int] = []
    prev_usd_php: float | None = None

    for wk in grid:
        rates_in_wk = weekly_fx_buckets.get(wk, [])
        trading_day_counts.append(len(rates_in_wk))
        if rates_in_wk:
            usd_php_weekly = round(sum(rates_in_wk) / len(rates_in_wk), 4)
        else:
            if prev_usd_php is None:
                raise RuntimeError(f"First week {wk.isoformat()} has zero FX observations; cannot forward-fill")
            usd_php_weekly = prev_usd_php
            ffill_weeks.append(wk.isoformat())
        prev_usd_php = usd_php_weekly

        wb_yr, wb_mo = world_bank_available_month(wk)
        if (wb_yr, wb_mo) not in wb_monthly:
            raise RuntimeError(
                f"Missing World Bank Pink Sheet price for {wb_yr:04d}-{wb_mo:02d} "
                f"(required at week {wk.isoformat()})"
            )
        vietnam_5pct_usd_mt = round(wb_monthly[(wb_yr, wb_mo)], 2)
        wb_reference_month = f"{wb_yr:04d}-{wb_mo:02d}"
        import_cost_php_kg = round((vietnam_5pct_usd_mt / 1000.0) * usd_php_weekly, 4)

        rows.append(
            {
                "week_start_date": wk.isoformat(),
                "usd_php_weekly": f"{usd_php_weekly:.4f}",
                "vietnam_5pct_usd_mt": f"{vietnam_5pct_usd_mt:.2f}",
                "wb_reference_month": wb_reference_month,
                "import_cost_php_kg": f"{import_cost_php_kg:.4f}",
            }
        )

    PROCESSED_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "week_start_date",
        "usd_php_weekly",
        "vietnam_5pct_usd_mt",
        "wb_reference_month",
        "import_cost_php_kg",
    ]
    with PROCESSED_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    wb_months_used = [r["wb_reference_month"] for r in rows]
    audit = {
        "total_weeks": len(rows),
        "start_monday": EXOG_START.isoformat(),
        "end_monday": STUDY_END_MONDAY.isoformat(),
        "missing_values_count": 0,
        "world_bank_source_page": WORLD_BANK_PAGE_URL,
        "world_bank_xlsx_url": wb_url,
        "world_bank_series_header": wb_header,
        "world_bank_release_lag_rule": "days 1-7 -> month M-2; day 8+ -> month M-1",
        "wb_reference_month_min": min(wb_months_used),
        "wb_reference_month_max": max(wb_months_used),
        **fx_meta,
        "daily_fx_observations_in_window": used_daily_count,
        "min_trading_days_per_week": min(trading_day_counts),
        "max_trading_days_per_week": max(trading_day_counts),
        "fx_ffill_weeks": ffill_weeks,
        "yearly_summary": {
            "usd_php_weekly": _year_stats(rows, "usd_php_weekly"),
            "vietnam_5pct_usd_mt": _year_stats(rows, "vietnam_5pct_usd_mt"),
            "import_cost_php_kg": _year_stats(rows, "import_cost_php_kg"),
        },
    }
    AUDIT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return rows, audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Build weekly PHP-landed Vietnam 5% broken rice import-cost proxy.")
    parser.add_argument("--refresh", action="store_true", help="Re-download raw World Bank and FX files.")
    parser.add_argument("--bsp-file", type=Path, default=None, help="Optional local BSP daily PHP/USD CSV/XLSX export.")
    args = parser.parse_args()

    rows, audit = build_import_cost_dataset(refresh=args.refresh, bsp_file=args.bsp_file)
    print(
        f"Wrote {len(rows)} rows to {PROCESSED_CSV_PATH} "
        f"(WB months {audit['wb_reference_month_min']}..{audit['wb_reference_month_max']}, "
        f"FX source: {audit['fx_source_used']}, ffill weeks: {len(audit['fx_ffill_weeks'])})"
    )


if __name__ == "__main__":
    main()
