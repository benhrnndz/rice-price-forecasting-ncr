"""Phase 1 (Owner: Harold) — DOE NCR Regular Diesel weekly extractor.

Downloads, audits, and parses DOE NCR Retail Pump Prices weekly PDFs
(2023-07-24 to 2026-11-23, 175 Mondays including 4 lead-in weeks before
2023-08-21 to support lags t-1..t-4).

All 173 available DOE PDFs (171 linked on doe.gov.ph + 2 recovered official
OIMB CMS PDFs for 2024-02-05 and 2024-02-19) are native digital PDFs parsed
with pdfplumber.

Output contract (per docs/SPEC.md / Tab 5):
- data/processed/doe_diesel_weekly.csv (175 rows)
  Columns: week_start_date, doe_report_window, ncr_regular_diesel_price,
           diesel_ffill_flag, diesel_city_median_flag
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import numpy as np
import pdfplumber
import requests

from src.utils.leakage import (
    EXOG_START,
    STUDY_END_MONDAY,
    generate_monday_grid,
    snap_to_w_mon,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
DOE_PDF_DIR = RAW_DIR / "doe_diesel"
HTML_CACHE_PATH = RAW_DIR / "doe_ncr_page.html"
PROCESSED_CSV_PATH = REPO_ROOT / "data" / "processed" / "doe_diesel_weekly.csv"
TABLES_DIR = REPO_ROOT / "outputs" / "tables"

DOE_PAGE_URL = "https://doe.gov.ph/data-and-prices/liquid-fuels/retail-pump-prices/ncr-pump-prices"
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

# Verified official DOE OIMB CMS URLs for two Feb 2024 weeks:
# - 2024-02-05: DOE's webpage mis-linked a price-adjustment memo (priceadj_fuels_2024-feb-5-7)
#   instead of the official pump price table petro_ncr_2024-feb-08-pdf.
# - 2024-02-19: Unlinked during the Feb 2024 header format transition, but published on
#   DOE's official OIMB CMS as petro_ncr_2024-feb-20-pdf (covering Feb 20-26, 2024).
OFFICIAL_DOE_CMS_OVERRIDES: dict[date, dict[str, str]] = {
    date(2024, 2, 5): {
        "label": "February 6-12, 2024 (CMS petro_ncr_2024-feb-08-pdf)",
        "report_start_date": "2024-02-06",
        "url": "https://prod-cms.doe.gov.ph/documents/d/oimb/petro_ncr_2024-feb-08-pdf",
        "filename": "2024-02-05_petro_ncr_2024-feb-08-pdf.pdf",
    },
    date(2024, 2, 19): {
        "label": "February 20-26, 2024 (CMS petro_ncr_2024-feb-20-pdf)",
        "report_start_date": "2024-02-20",
        "url": "https://prod-cms.doe.gov.ph/documents/d/oimb/petro_ncr_2024-feb-20-pdf",
        "filename": "2024-02-19_petro_ncr_2024-feb-20-pdf.pdf",
    },
}

# Exact 2 weeks genuinely absent from DOE website & CMS (2025-05-26, 2025-06-02)
EXPECTED_FFILL_WEEKS = (date(2025, 5, 26), date(2025, 6, 2))


def load_doe_html(refresh: bool = False) -> str:
    """Load cached DOE NCR Pump Prices HTML, downloading if missing or refresh=True."""
    if refresh or not HTML_CACHE_PATH.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        resp = requests.get(DOE_PAGE_URL, headers={"User-Agent": USER_AGENT}, timeout=30)
        resp.raise_for_status()
        HTML_CACHE_PATH.write_text(resp.text, encoding="utf-8")
    return HTML_CACHE_PATH.read_text(encoding="utf-8", errors="ignore")


def parse_doe_start_date(label: str, section_year: int) -> date:
    """Parse report start date from DOE link text within a year section."""
    lbl = re.sub(r"\s+", " ", label.replace("\xa0", " ")).replace("–", "-").replace("—", "-").strip()
    m = re.match(r"^([A-Za-z]+)\.?\s+(\d{1,2}),?\s*(202\d)", lbl)
    if m and m.group(1).lower() in MONTH_MAP:
        return date(int(m.group(3)), MONTH_MAP[m.group(1).lower()], int(m.group(2)))
    m = re.match(r"^([A-Za-z]+)\.?\s+(\d{1,2})\b", lbl)
    if m and m.group(1).lower() in MONTH_MAP:
        mo = MONTH_MAP[m.group(1).lower()]
        day = int(m.group(2))
        yr = section_year - 1 if (mo == 12 and day >= 25 and re.search(r"\bjan", lbl, re.I)) else section_year
        return date(yr, mo, day)
    raise ValueError(f"Could not parse DOE label={label!r} (section_year={section_year})")


def extract_doe_catalog(html: str) -> dict[date, dict[str, str]]:
    """Extract mapping of W-MON week_start_date -> report metadata for 2023-07-24..2026-11-23."""
    cutoff = html.find("__next_f")
    body = html[:cutoff] if cutoff != -1 else html

    yr_headers = [(m.start(), int(m.group(1))) for m in re.finditer(r">\s*(201[7-9]|202[0-6])\s*</", body)]
    if not yr_headers:
        raise RuntimeError("No year accordion headers found in DOE HTML")

    def year_for_pos(pos: int) -> int | None:
        yr = None
        for yp, y in yr_headers:
            if yp <= pos:
                yr = y
            else:
                break
        return yr

    links = [
        (
            m.start(),
            m.group(1).strip(),
            re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", m.group(2)).replace("\xa0", " ")).strip(),
        )
        for m in re.finditer(
            r'<a[^>]+href="(https?://(?:prod-cms\.doe\.gov\.ph|d24qbtp4vooyzi\.cloudfront\.net|dzuecmhn143vi\.cloudfront\.net)[^"]+)"[^>]*>(.*?)</a>',
            body,
            re.I | re.S,
        )
    ]

    grid = set(generate_monday_grid(EXOG_START, STUDY_END_MONDAY))
    catalog: dict[date, dict[str, str]] = {}

    for pos, url, label in links:
        sy = year_for_pos(pos)
        if sy not in (2023, 2024, 2025, 2026):
            continue
        start_dt = parse_doe_start_date(label, sy)
        monday = snap_to_w_mon(start_dt)
        if monday not in grid:
            continue
        if monday in catalog:
            raise RuntimeError(f"Duplicate DOE report for {monday.isoformat()}: {url}")
        raw_slug = unquote(url.split("?")[0].rstrip("/").split("/")[-1])
        safe_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_slug)
        if not safe_slug.lower().endswith(".pdf"):
            safe_slug = f"{safe_slug}.pdf"
        catalog[monday] = {
            "week_start_date": monday.isoformat(),
            "section_year": str(sy),
            "label": label,
            "report_start_date": start_dt.isoformat(),
            "url": url,
            "filename": f"{monday.isoformat()}_{safe_slug}",
        }

    # Apply verified official CMS overrides for 2024-02-05 and 2024-02-19
    for mon, override in OFFICIAL_DOE_CMS_OVERRIDES.items():
        catalog[mon] = {
            "week_start_date": mon.isoformat(),
            "section_year": str(mon.year),
            **override,
        }

    return dict(sorted(catalog.items()))


def _download_one(url: str, dest: Path, retries: int = 3) -> tuple[Path, bool, str]:
    if dest.exists() and dest.stat().st_size > 1024:
        return dest, True, "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30, allow_redirects=True)
            resp.raise_for_status()
            if not resp.content.startswith(b"%PDF"):
                raise ValueError(
                    f"Non-PDF response (content-type={resp.headers.get('content-type')}, len={len(resp.content)})"
                )
            dest.write_bytes(resp.content)
            return dest, True, "downloaded"
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
            time.sleep(1.0 * attempt)
    return dest, False, last_err


def download_batch(items: list[tuple[str, Path]], max_workers: int = 6) -> list[tuple[Path, str]]:
    failures: list[tuple[Path, str]] = []
    downloaded, cached = 0, 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_download_one, url, dest): (url, dest) for url, dest in items}
        for fut in as_completed(futures):
            dest, ok, status = fut.result()
            if not ok:
                failures.append((dest, status))
            elif status == "downloaded":
                downloaded += 1
            else:
                cached += 1
    print(f"Batch complete: downloaded={downloaded}, cached={cached}, failed={len(failures)}")
    for dest, err in failures:
        print(f"  FAILED: {dest.name} -> {err}")
    return failures


def _extract_report_window(pdf: pdfplumber.PDF, summary_title: str, fallback_label: str) -> str:
    """Extract clean human-readable report window text from summary box or Page 1 header."""
    # Check summary table title first: "(for the period of Jan 2-8, 2024)" / "(as of July 25-28, 2023)"
    if summary_title:
        m = re.search(r"\((?:for the (?:period|week) of|as of)\s*([^)]+)\)", summary_title, re.I)
        if m:
            return re.sub(r"\s+", " ", m.group(1)).strip()

    # Check Page 1 header lines
    p1_text = pdf.pages[0].extract_text() or ""
    for pat in (
        r"\((?:for the (?:period|week) of|as of)\s*([^)]+)\)",
        r"Date of Monitoring\s*:\s*([A-Za-z]+\s+\d{1,2}\s*[-–]\s*(?:[A-Za-z]+\s+)?\d{1,2},?\s*\d{4})",
    ):
        m = re.search(pat, p1_text, re.I)
        if m:
            return re.sub(r"\s+", " ", m.group(1)).strip()

    return fallback_label


def _parse_float_price(token: str) -> float | None:
    s = re.sub(r"\s+", "", (token or "").replace(",", ""))
    if re.fullmatch(r"\d{2,3}\.\d{2}", s):
        val = float(s)
        if 35.0 <= val <= 250.0:
            return val
    return None


def parse_doe_pdf(pdf_path: Path, fallback_label: str) -> dict[str, Any]:
    """Parse Regular Diesel NCR Common Price and per-city NCR Diesel Common Prices."""
    with pdfplumber.open(pdf_path) as pdf:
        ncr_common_price: float | None = None
        ncr_common_raw: str = ""
        summary_title: str = ""
        city_prices: list[float] = []

        for page in pdf.pages:
            for table in page.extract_tables() or []:
                flat_hdr = " ".join(" ".join(c or "" for c in r) for r in table[:3]).upper()
                is_summary = (
                    "PREVAILING RETAIL PRICES" in flat_hdr
                    or ("PRODUCT" in flat_hdr and "COMMON PRICE" in flat_hdr and len(table) <= 12)
                )
                if is_summary:
                    if table and table[0] and table[0][0]:
                        summary_title = re.sub(r"\s+", " ", table[0][0]).strip()
                    for row in table:
                        cells = [re.sub(r"\s+", " ", c).strip() if isinstance(c, str) else "" for c in row]
                        if cells and cells[0].lower() == "diesel":
                            ncr_common_raw = cells[-1]
                            ncr_common_price = _parse_float_price(ncr_common_raw)
                            break
                else:
                    # City-level table: extract every row where PRODUCT column == "DIESEL" (not DIESEL PLUS)
                    for row in table:
                        cells = [re.sub(r"\s+", " ", c).strip() if isinstance(c, str) else "" for c in row]
                        if len(cells) >= 4 and cells[1].upper() == "DIESEL":
                            v = _parse_float_price(cells[-1])
                            if v is not None:
                                city_prices.append(v)

        # Fallback for city rows via text lines if table extraction missed any city rows
        if not city_prices:
            for page in pdf.pages:
                for ln in (page.extract_text() or "").splitlines():
                    cleaned = re.sub(r"\s+", " ", ln).strip()
                    if re.search(r"\bDIESEL\b", cleaned) and "DIESEL PLUS" not in cleaned.upper():
                        tok = cleaned.split()[-1]
                        v = _parse_float_price(tok)
                        if v is not None:
                            city_prices.append(v)

        window = _extract_report_window(pdf, summary_title, fallback_label)

    city_median = round(float(statistics.median(city_prices)), 2) if city_prices else None
    return {
        "doe_report_window": window,
        "ncr_common_price": ncr_common_price,
        "ncr_common_raw": ncr_common_raw,
        "city_median_price": city_median,
        "city_count_with_price": len(city_prices),
        "has_summary_table": bool(summary_title),
    }


def run_parse_and_audit() -> None:
    """Parse all 173 available DOE PDFs, verify city-median comparability, impute gaps, and export."""
    from scipy.stats import pearsonr

    html = load_doe_html(refresh=False)
    catalog = extract_doe_catalog(html)
    grid = generate_monday_grid(EXOG_START, STUDY_END_MONDAY)

    parsed: dict[date, dict[str, Any]] = {}
    for mon, info in catalog.items():
        pdf_path = DOE_PDF_DIR / info["filename"]
        if not pdf_path.exists():
            raise FileNotFoundError(f"Missing downloaded DOE PDF: {pdf_path}")
        rec = parse_doe_pdf(pdf_path, info["label"])
        parsed[mon] = {**info, **rec}

    # 1. Verify NCR City Median vs Official NCR Common Price comparability across all weeks having both
    comp_rows: list[dict[str, Any]] = []
    for mon, rec in sorted(parsed.items()):
        if rec["ncr_common_price"] is not None and rec["city_median_price"] is not None:
            diff = round(rec["city_median_price"] - rec["ncr_common_price"], 2)
            comp_rows.append(
                {
                    "week_start_date": mon.isoformat(),
                    "ncr_common_price": f"{rec['ncr_common_price']:.2f}",
                    "ncr_city_median_price": f"{rec['city_median_price']:.2f}",
                    "city_count": rec["city_count_with_price"],
                    "diff_median_minus_common": f"{diff:.2f}",
                    "abs_diff": f"{abs(diff):.2f}",
                }
            )

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    comp_csv = TABLES_DIR / "doe_city_median_comparability.csv"
    with comp_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comp_rows)

    common_arr = np.array([float(r["ncr_common_price"]) for r in comp_rows])
    median_arr = np.array([float(r["ncr_city_median_price"]) for r in comp_rows])
    r_comp, p_comp = pearsonr(common_arr, median_arr)
    comp_mae = float(np.mean(np.abs(median_arr - common_arr)))
    comp_bias = float(np.mean(median_arr - common_arr))
    print(
        f"City-Median vs NCR Common Price comparability (n={len(comp_rows)} weeks): "
        f"Pearson r={r_comp:.4f} (p={p_comp:.2e}), MAE={comp_mae:.3f} PHP/L, bias={comp_bias:+.3f} PHP/L"
    )

    # 2. Build the complete 175-Monday weekly dataset
    final_rows: list[dict[str, Any]] = []
    prev_price: float | None = None
    city_median_weeks: list[str] = []
    ffill_weeks: list[str] = []
    large_jumps: list[dict[str, Any]] = []

    for mon in grid:
        mon_str = mon.isoformat()
        if mon in parsed:
            rec = parsed[mon]
            window = rec["doe_report_window"]
            if rec["ncr_common_price"] is not None:
                price = round(float(rec["ncr_common_price"]), 2)
                ffill_flag = 0
                median_flag = 0
            elif rec["city_median_price"] is not None:
                price = round(float(rec["city_median_price"]), 2)
                ffill_flag = 0
                median_flag = 1
                city_median_weeks.append(mon_str)
            else:
                raise RuntimeError(f"Neither NCR common price nor city median found for {mon_str}")
        elif mon in EXPECTED_FFILL_WEEKS:
            if prev_price is None:
                raise RuntimeError(f"Cannot forward-fill {mon_str} without prior week")
            price = prev_price
            window = f"FFILL from prior week ({mon_str} report absent on DOE)"
            ffill_flag = 1
            median_flag = 0
            ffill_weeks.append(mon_str)
        else:
            raise RuntimeError(f"Unexpected missing DOE week: {mon_str}")

        if prev_price is not None and abs(price - prev_price) > 4.00:
            large_jumps.append(
                {
                    "week_start_date": mon_str,
                    "prev_price": prev_price,
                    "price": price,
                    "delta": round(price - prev_price, 2),
                    "doe_report_window": window,
                    "city_median_flag": median_flag,
                }
            )
        prev_price = price

        final_rows.append(
            {
                "week_start_date": mon_str,
                "doe_report_window": window,
                "ncr_regular_diesel_price": f"{price:.2f}",
                "diesel_ffill_flag": ffill_flag,
                "diesel_city_median_flag": median_flag,
            }
        )

    PROCESSED_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PROCESSED_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "week_start_date",
                "doe_report_window",
                "ncr_regular_diesel_price",
                "diesel_ffill_flag",
                "diesel_city_median_flag",
            ],
        )
        writer.writeheader()
        writer.writerows(final_rows)

    by_year: dict[int, list[float]] = {2023: [], 2024: [], 2025: [], 2026: []}
    for r in final_rows:
        by_year[int(r["week_start_date"][:4])].append(float(r["ncr_regular_diesel_price"]))

    year_summary = {
        str(yr): {
            "weeks": len(ps),
            "min": min(ps),
            "max": max(ps),
            "mean": round(sum(ps) / len(ps), 2),
        }
        for yr, ps in by_year.items()
    }

    audit = {
        "total_weeks": len(final_rows),
        "available_doe_pdfs": len(parsed),
        "digital_pdfs": len(parsed),
        "image_pdfs": 0,
        "direct_ncr_common_price_weeks": len(parsed) - len(city_median_weeks),
        "city_median_imputed_weeks": city_median_weeks,
        "ffill_imputed_weeks": ffill_weeks,
        "cms_recovered_weeks": {
            d.isoformat(): info["url"] for d, info in OFFICIAL_DOE_CMS_OVERRIDES.items()
        },
        "city_median_comparability": {
            "overlapping_weeks": len(comp_rows),
            "pearson_r": round(float(r_comp), 4),
            "pearson_p_value": float(p_comp),
            "mae_php_l": round(comp_mae, 3),
            "mean_bias_median_minus_common_php_l": round(comp_bias, 3),
        },
        "year_summary": year_summary,
        "large_jumps_gt_4php": large_jumps,
    }
    audit_path = TABLES_DIR / "doe_diesel_audit_summary.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(f"Exported {PROCESSED_CSV_PATH} ({len(final_rows)} rows).")
    print(f"  Direct NCR Common Price weeks: {audit['direct_ncr_common_price_weeks']}")
    print(f"  City-median imputed weeks ({len(city_median_weeks)}): {city_median_weeks}")
    print(f"  Forward-filled weeks ({len(ffill_weeks)}): {ffill_weeks}")
    print(f"  Year summary: {json.dumps(year_summary)}")
    print(f"  Large jumps (>4.00 PHP/L): {len(large_jumps)}")
    for jp in large_jumps:
        print("   JUMP:", jp)


def main() -> None:
    parser = argparse.ArgumentParser(description="DOE NCR Regular Diesel weekly extractor")
    parser.add_argument("--refresh-html", action="store_true")
    parser.add_argument("--download-all", action="store_true")
    parser.add_argument("--parse", action="store_true")
    args = parser.parse_args()

    if args.download_all:
        html = load_doe_html(refresh=args.refresh_html)
        catalog = extract_doe_catalog(html)
        items = [(info["url"], DOE_PDF_DIR / info["filename"]) for info in catalog.values()]
        failures = download_batch(items, max_workers=6)
        if failures:
            raise SystemExit(1)

    if args.parse:
        run_parse_and_audit()


if __name__ == "__main__":
    main()
