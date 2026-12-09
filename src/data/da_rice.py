"""Phase 1 (Owner: Harold) — DA Bantay Presyo Local Well-Milled Rice extractor.

Downloads, audits, and parses DA Bantay Presyo Weekly Average Retail Price PDFs
(2023-08-21 to 2026-11-23) and 2026 Daily Price Index PDFs (for overlap validation
and imputing the single missing 2026 week: 2026-11-02).

Handles both native Digital PDFs (via pdfplumber tables/text) and rasterized Excel
table exports (via two-stage high-resolution pypdfium2 + RapidOCR).

Output contract (per docs/SPEC.md / Tab 5):
- data/processed/da_rice_weekly.csv (171 rows)
  Columns: week_start_date, local_rice_php_kg, rice_daily_imputed_flag,
           rice_ffill_flag, source_file
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pdfplumber
import pypdfium2 as pdfium
import requests

from src.utils.leakage import (
    RICE_START,
    STUDY_END_MONDAY,
    generate_monday_grid,
    snap_to_w_mon,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
WEEKLY_PDF_DIR = RAW_DIR / "da_weekly"
DAILY_2026_PDF_DIR = RAW_DIR / "da_daily_2026"
HTML_CACHE_PATH = RAW_DIR / "da_price_monitoring.html"
PROCESSED_CSV_PATH = REPO_ROOT / "data" / "processed" / "da_rice_weekly.csv"
TABLES_DIR = REPO_ROOT / "outputs" / "tables"

DA_PAGE_URL = "https://www.da.gov.ph/price-monitoring/"
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

WEEKLY_TABLE_IDS = (
    "tablepress-227",  # 2026 Weekly Average Prices
    "tablepress-228",  # 2025 Weekly Average Prices
    "tablepress-229",  # 2024 Weekly Average Prices
    "tablepress-230",  # 2023 Weekly Average Prices
)
DAILY_2026_TABLE_ID = "tablepress-231"

MONTH_TYPO_MAP = {
    "janauary": "January",
    "feburary": "February",
    "septmeber": "September",
    "novemebr": "November",
    "decemeber": "December",
}

DAILY_OVERLAP_START = date(2026, 10, 19)
DAILY_OVERLAP_END = date(2026, 11, 22)

# Exact 3 missing weekly Mondays inside 2023-08-21..2026-11-23
EXPECTED_FFILL_WEEKS = (date(2024, 5, 27), date(2024, 6, 3))
EXPECTED_DAILY_IMPUTED_WEEK = date(2026, 11, 2)

# Visually verified overrides from 5x-6x cropped PDF inspection (for the 8 image PDFs
# where RapidOCR either misread a digit or bled into the Imported row above Local).
VERIFIED_VISUAL_OVERRIDES: dict[str, float] = {
    "2023-08-28": 52.16,  # OCR read Imported 50.50; Local Well milled = 52.16
    "2023-09-25": 45.25,  # OCR read Imported 45.27; Local Well milled = 45.25
    "2023-10-02": 45.21,  # OCR read 45.27; Local Well milled = 45.21
    "2023-11-13": 48.29,  # OCR read 56.00; Local Well milled = 48.29
    "2025-11-24": 43.11,  # OCR read Imported 44.48; Local Well Milled = 43.11
    "2026-03-02": 46.44,  # OCR misread 6 as 0 (40.44); Local Well Milled = 46.44
    "2026-03-09": 46.40,  # OCR misread 6 as 0 (40.40); Local Well Milled = 46.40
    "2026-03-30": 49.76,  # OCR missed Local header; Local Well Milled = 49.76
}


def _normalize_month(month_name: str) -> str:
    return MONTH_TYPO_MAP.get(month_name.lower(), month_name)


def parse_weekly_label_start_date(label: str) -> date:
    """Parse the start date from a DA Weekly Average Price link label."""
    cleaned = re.sub(r"\s+", " ", label).replace("–", "-").replace("—", "-").strip()
    m = re.match(r"^([A-Za-z]+)\s+(\d{1,2}),\s*(\d{4})\s*-", cleaned)
    if m:
        month = _normalize_month(m.group(1))
        return datetime.strptime(f"{month} {m.group(2)} {m.group(3)}", "%B %d %Y").date()
    m = re.match(r"^([A-Za-z]+)\s+(\d{1,2})\s*-.*?(\d{4})$", cleaned)
    if m:
        month = _normalize_month(m.group(1))
        return datetime.strptime(f"{month} {m.group(2)} {m.group(3)}", "%B %d %Y").date()
    raise ValueError(f"Could not parse weekly date label: {label!r}")


def parse_daily_label_date(label: str) -> date:
    """Parse a date from a DA Daily Price Index link label."""
    cleaned = re.sub(r"\s+", " ", label).strip()
    m = re.match(r"^([A-Za-z]+)\s+(\d{1,2}),?\s*(\d{4})$", cleaned)
    if not m:
        raise ValueError(f"Could not parse daily date label: {label!r}")
    month = _normalize_month(m.group(1))
    return datetime.strptime(f"{month} {m.group(2)} {m.group(3)}", "%B %d %Y").date()


def load_da_html(refresh: bool = False) -> str:
    """Load cached DA Price Monitoring HTML, downloading if missing or refresh=True."""
    if refresh or not HTML_CACHE_PATH.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        resp = requests.get(DA_PAGE_URL, headers={"User-Agent": USER_AGENT}, timeout=30)
        resp.raise_for_status()
        HTML_CACHE_PATH.write_text(resp.text, encoding="utf-8")
    return HTML_CACHE_PATH.read_text(encoding="utf-8", errors="ignore")


def extract_weekly_pdf_catalog(html: str) -> dict[date, dict[str, str]]:
    """Return mapping of W-MON week_start_date -> {label, url, table_id, filename} in study window."""
    grid = set(generate_monday_grid(RICE_START, STUDY_END_MONDAY))
    catalog: dict[date, dict[str, str]] = {}

    for tid in WEEKLY_TABLE_IDS:
        m = re.search(rf'<table[^>]+id=["\']{tid}["\'][^>]*>(.*?)</table>', html, re.I | re.S)
        if not m:
            raise RuntimeError(f"Table {tid} not found in DA Price Monitoring HTML")
        links = re.findall(r'<a[^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', m.group(1), re.I | re.S)
        for url, raw_text in links:
            label = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", raw_text)).strip()
            start_dt = parse_weekly_label_start_date(label)
            monday = snap_to_w_mon(start_dt)
            if monday not in grid:
                continue
            if monday in catalog:
                raise RuntimeError(f"Duplicate weekly PDF for {monday.isoformat()}: {url}")
            catalog[monday] = {
                "week_start_date": monday.isoformat(),
                "label": label,
                "url": url.strip(),
                "table_id": tid,
                "filename": f"{monday.isoformat()}_{Path(url.split('?')[0]).name}",
            }
    return dict(sorted(catalog.items()))


def extract_daily_2026_catalog(
    html: str, start_date: date = DAILY_OVERLAP_START, end_date: date = DAILY_OVERLAP_END
) -> dict[date, dict[str, str]]:
    """Return mapping of calendar date -> {label, url, filename} for 2026 Daily Price Index."""
    m = re.search(
        rf'<table[^>]+id=["\']{DAILY_2026_TABLE_ID}["\'][^>]*>(.*?)</table>',
        html,
        re.I | re.S,
    )
    if not m:
        raise RuntimeError(f"Table {DAILY_2026_TABLE_ID} not found in DA Price Monitoring HTML")

    links = re.findall(r'<a[^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', m.group(1), re.I | re.S)
    catalog: dict[date, dict[str, str]] = {}
    for url, raw_text in links:
        label = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", raw_text)).strip()
        try:
            d = parse_daily_label_date(label)
        except ValueError:
            continue
        if start_date <= d <= end_date:
            catalog[d] = {
                "date": d.isoformat(),
                "label": label,
                "url": url.strip(),
                "filename": f"{d.isoformat()}_{Path(url.split('?')[0]).name}",
            }
    return dict(sorted(catalog.items()))


def _download_one(url: str, dest: Path, retries: int = 3) -> tuple[Path, bool, str]:
    if dest.exists() and dest.stat().st_size > 1024:
        return dest, True, "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
            resp.raise_for_status()
            if not resp.content.startswith(b"%PDF"):
                raise ValueError(f"Non-PDF response ({len(resp.content)} bytes)")
            dest.write_bytes(resp.content)
            return dest, True, "downloaded"
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
            time.sleep(1.0 * attempt)
    return dest, False, last_err


def download_batch(items: list[tuple[str, Path]], max_workers: int = 6) -> list[tuple[Path, str]]:
    failures: list[tuple[Path, str]] = []
    downloaded = 0
    cached = 0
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


def _parse_price_token(token: str) -> tuple[float | None, bool]:
    """Parse a price string. Returns (value, decimal_inferred)."""
    s = token.strip().replace(",", ".").replace(" ", "")
    m = re.search(r"(\d{2}\.\d{2})", s)
    if m:
        val = float(m.group(1))
        if 30.0 <= val <= 80.0:
            return val, False
    # Handle 4-digit OCR drop of decimal dot (e.g., '4661' -> 46.61) — flagged for verification
    m4 = re.fullmatch(r"(\d{2})(\d{2})", s)
    if m4:
        val = float(f"{m4.group(1)}.{m4.group(2)}")
        if 30.0 <= val <= 80.0:
            return val, True
    return None, False


def parse_digital_pdf(pdf_path: Path) -> dict[str, Any] | None:
    """Extract Local Well-Milled Rice price from a digital PDF via pdfplumber.

    Returns dict with {price, method, matched_label, confidence} or None if image PDF.
    """
    with pdfplumber.open(pdf_path) as pdf:
        first_text = (pdf.pages[0].extract_text() or "").strip()
        if len(first_text) < 100:
            return None

        # Strategy 1: Table extraction (cleanest for both weekly and daily PDFs)
        for page in pdf.pages[:2]:
            for table in page.extract_tables() or []:
                in_local = False
                for row in table:
                    cells = [re.sub(r"\s+", " ", c).strip() if isinstance(c, str) else "" for c in row]
                    joined = " ".join(c for c in cells if c).strip()
                    up = joined.upper()
                    if "LOCAL COMMERCIAL RICE" in up:
                        in_local = True
                        continue
                    if in_local:
                        if any(k in up for k in ("CORN", "FISH", "LIVESTOCK", "IMPORTED COMMERCIAL")):
                            break
                        if re.search(r"well[\s-]*milled", joined, re.I):
                            for cell in reversed(cells):
                                val, inferred = _parse_price_token(cell)
                                if val is not None and not inferred:
                                    return {
                                        "price": val,
                                        "method": "digital_table",
                                        "matched_label": joined,
                                        "confidence": 1.0,
                                        "decimal_inferred": False,
                                    }

        # Strategy 2: Line-by-line text extraction fallback
        full_text = "\n".join((p.extract_text() or "") for p in pdf.pages[:2])
        lines = [re.sub(r"\s+", " ", ln).strip() for ln in full_text.splitlines() if ln.strip()]
        in_local = False
        for ln in lines:
            up = ln.upper()
            if "LOCAL COMMERCIAL RICE" in up:
                in_local = True
                continue
            if in_local:
                if any(k in up for k in ("CORN", "FISH", "LIVESTOCK", "IMPORTED COMMERCIAL")):
                    break
                if re.search(r"well[\s-]*milled", ln, re.I):
                    nums = re.findall(r"\b(\d{2}\.\d{2})\b", ln)
                    if nums:
                        return {
                            "price": float(nums[-1]),
                            "method": "digital_text",
                            "matched_label": ln,
                            "confidence": 1.0,
                            "decimal_inferred": False,
                        }

    raise RuntimeError(f"Digital PDF parsed no Local Well-Milled Rice price: {pdf_path.name}")


def _is_local_header(txt: str) -> bool:
    norm = re.sub(r"[^a-z0-9]", "", txt.lower()).replace("0", "o").replace("1", "i")
    if "imported" in norm or "mported" in norm or "iaported" in norm:
        return False
    return (
        norm.startswith("localc")
        or norm.startswith("iocalc")
        or (
            ("local" in norm or "iocal" in norm)
            and any(k in norm for k in ("rice", "rce", "rke", "rioe", "rkce", "comm", "cowa", "coww", "comh"))
        )
        or ("commerc" in norm and "import" not in norm)
    )


def _is_well_milled_label(txt: str) -> bool:
    norm = re.sub(r"[^a-z0-9]", "", txt.lower())
    return (
        "wellmill" in norm
        or "wellmil" in norm
        or "wellwill" in norm
        or "wellmll" in norm
        or "welmill" in norm
        or "welmil" in norm
        or "119bran" in norm
        or "1-19%" in txt.lower()
        or "119%" in norm
    )


def _is_regular_milled_label(txt: str) -> bool:
    norm = re.sub(r"[^a-z]", "", txt.lower())
    return "regularmil" in norm or "regularwil" in norm or "20-40%" in txt.lower()


def _is_premium_label(txt: str) -> bool:
    norm = re.sub(r"[^a-z]", "", txt.lower())
    return "premium" in norm or "5%broken" in txt.lower().replace(" ", "")


def _group_ocr_rows(res: list[Any], y_tol: float) -> list[list[tuple[float, float, str, float]]]:
    items = []
    for box, txt, conf in res or []:
        ys = [pt[1] for pt in box]
        xs = [pt[0] for pt in box]
        items.append((sum(ys) / 4.0, min(xs), txt.strip(), float(conf)))
    items.sort(key=lambda t: t[0])

    rows: list[list[tuple[float, float, str, float]]] = []
    for it in items:
        if not rows or abs(it[0] - rows[-1][0][0]) > y_tol:
            rows.append([it])
        else:
            rows[-1].append(it)
    for r in rows:
        r.sort(key=lambda t: t[1])
    return rows


def _extract_local_well_milled_from_rows(
    rows: list[list[tuple[float, float, str, float]]], img_width: int
) -> dict[str, Any] | None:
    """Locate LOCAL COMMERCIAL RICE header and extract Well Milled price from grouped OCR rows."""
    local_idx = None
    for idx, r in enumerate(rows):
        row_txt = " ".join(t[2] for t in r)
        if _is_local_header(row_txt):
            local_idx = idx
            break
    if local_idx is None:
        return None

    # Inspect up to 10 rows below LOCAL COMMERCIAL RICE
    sub_rows = rows[local_idx + 1 : local_idx + 11]
    parsed_rows: list[dict[str, Any]] = []
    for r in sub_rows:
        row_txt = " ".join(t[2] for t in r)
        up = row_txt.upper()
        if any(k in up for k in ("CORN", "FISH", "LIVESTOCK")):
            break
        # Rightmost numeric price token (x > 45% of image width)
        price_val, inferred, price_conf, raw_num = None, False, 0.0, ""
        for y, x, txt, conf in reversed(r):
            if x > img_width * 0.45:
                v, inf = _parse_price_token(txt)
                if v is not None:
                    price_val, inferred, price_conf, raw_num = v, inf, conf, txt
                    break
        parsed_rows.append(
            {
                "y": r[0][0],
                "text": row_txt,
                "price": price_val,
                "decimal_inferred": inferred,
                "conf": price_conf,
                "raw_num": raw_num,
                "is_well": _is_well_milled_label(row_txt),
                "is_regular": _is_regular_milled_label(row_txt),
                "is_premium": _is_premium_label(row_txt),
            }
        )

    # Primary match: explicit Well Milled or 1-19% bran streak row
    for pr in parsed_rows:
        if pr["is_well"] and pr["price"] is not None:
            return {
                "price": pr["price"],
                "matched_label": pr["text"],
                "confidence": pr["conf"],
                "decimal_inferred": pr["decimal_inferred"],
                "row_y": pr["y"],
                "match_strategy": "label",
            }

    # Secondary match: row strictly between Premium and Regular Milled (or immediately above Regular Milled)
    for i, pr in enumerate(parsed_rows):
        if pr["price"] is None:
            continue
        prev_is_prem = i > 0 and parsed_rows[i - 1]["is_premium"]
        next_is_reg = i + 1 < len(parsed_rows) and parsed_rows[i + 1]["is_regular"]
        if prev_is_prem and next_is_reg:
            return {
                "price": pr["price"],
                "matched_label": pr["text"],
                "confidence": pr["conf"],
                "decimal_inferred": pr["decimal_inferred"],
                "row_y": pr["y"],
                "match_strategy": "between_prem_and_reg",
            }
    for i, pr in enumerate(parsed_rows):
        if pr["price"] is None:
            continue
        next_is_reg = i + 1 < len(parsed_rows) and parsed_rows[i + 1]["is_regular"]
        if next_is_reg:
            return {
                "price": pr["price"],
                "matched_label": pr["text"],
                "confidence": pr["conf"],
                "decimal_inferred": pr["decimal_inferred"],
                "row_y": pr["y"],
                "match_strategy": "above_reg",
            }
    return None


def parse_image_pdf_ocr(pdf_path: Path, ocr: Any) -> dict[str, Any]:
    """Two-stage high-resolution OCR extractor for rasterized DA Weekly PDFs."""
    pdf = pdfium.PdfDocument(str(pdf_path))
    page = pdf[0]

    # Stage 1: render at scale=3.0; try tight top 35% first (keeps crop <=960px so RapidOCR
    # doesn't downscale text), falling back to top 60% for taller 2025-2026 layouts.
    img3 = page.render(scale=3.0).to_pil()
    w3, h3 = img3.size
    hit1 = None
    for frac in (0.35, 0.50, 0.65):
        crop3 = img3.crop((0, 0, w3, int(h3 * frac)))
        res3, _ = ocr(np.array(crop3))
        rows3 = _group_ocr_rows(res3, y_tol=10.0)
        hit1 = _extract_local_well_milled_from_rows(rows3, w3)
        if hit1 is not None:
            break

    # Stage 2: render a tight band around LOCAL COMMERCIAL RICE at scale=5.0
    # (kept <= 550px tall so digits stay razor-sharp).
    img5 = page.render(scale=5.0).to_pil()
    w5, h5 = img5.size
    if hit1 is not None:
        y_center_5 = hit1["row_y"] * (5.0 / 3.0)
        top5 = max(0, int(y_center_5 - 280))
        bot5 = min(h5, int(y_center_5 + 220))
    else:
        top5 = 0
        bot5 = int(h5 * 0.45)
    crop5 = img5.crop((0, top5, w5, bot5))
    res5, _ = ocr(np.array(crop5))
    rows5 = _group_ocr_rows(res5, y_tol=16.0)
    hit2 = _extract_local_well_milled_from_rows(rows5, w5)

    if hit2 is None and hit1 is None:
        raise RuntimeError(f"OCR failed to locate Local Well-Milled Rice in {pdf_path.name}")

    best = hit2 if hit2 is not None else hit1
    agree = (
        hit1 is not None
        and hit2 is not None
        and abs(hit1["price"] - hit2["price"]) < 1e-6
    )
    return {
        "price": best["price"],
        "method": "ocr_two_stage",
        "matched_label": best["matched_label"],
        "confidence": round(best["confidence"], 4),
        "decimal_inferred": bool(best["decimal_inferred"]),
        "stage1_price": hit1["price"] if hit1 else None,
        "stage2_price": hit2["price"] if hit2 else None,
        "stages_agree": agree,
        "match_strategy": best["match_strategy"],
    }


def benchmark_ocr_on_digital(n_samples: int = 10) -> None:
    """Validate two-stage OCR exactness against pdfplumber ground truth on digital PDFs."""
    from rapidocr_onnxruntime import RapidOCR

    ocr = RapidOCR()
    digital_paths = []
    for p in sorted(WEEKLY_PDF_DIR.glob("*.pdf")):
        d = parse_digital_pdf(p)
        if d is not None:
            digital_paths.append((p, d["price"]))

    # Sample evenly across all digital PDFs
    step = max(1, len(digital_paths) // n_samples)
    sample = digital_paths[::step][:n_samples]
    exact = 0
    print(f"\n=== OCR Ground-Truth Benchmark ({len(sample)} digital PDFs) ===")
    for p, truth in sample:
        ocr_res = parse_image_pdf_ocr(p, ocr)
        diff = abs(ocr_res["price"] - truth)
        ok = diff < 1e-6
        if ok:
            exact += 1
        print(
            f"  {p.name[:10]} | truth={truth:5.2f} | ocr={ocr_res['price']:5.2f} "
            f"| diff={diff:.2f} | conf={ocr_res['confidence']:.3f} | agree={ocr_res['stages_agree']}"
        )
    print(f"OCR exact match rate: {exact}/{len(sample)}")


def run_parse_and_audit() -> None:
    """Parse all 168 weekly PDFs + 35 daily 2026 PDFs, impute 3 missing weeks, and export CSV."""
    from rapidocr_onnxruntime import RapidOCR

    html = load_da_html(refresh=False)
    weekly_catalog = extract_weekly_pdf_catalog(html)
    daily_catalog = extract_daily_2026_catalog(html)
    ocr = RapidOCR()

    ocr_cache_path = RAW_DIR / ".da_ocr_cache.json"
    ocr_cache: dict[str, dict[str, Any]] = {}
    if ocr_cache_path.exists():
        ocr_cache = json.loads(ocr_cache_path.read_text(encoding="utf-8"))

    # 1. Parse all 168 Weekly Average PDFs
    weekly_parsed: dict[date, dict[str, Any]] = {}
    flagged_for_review: list[dict[str, Any]] = []
    parse_errors: list[tuple[str, str]] = []
    digital_count = 0
    ocr_count = 0

    for mon, info in weekly_catalog.items():
        pdf_path = WEEKLY_PDF_DIR / info["filename"]
        if not pdf_path.exists():
            raise FileNotFoundError(f"Missing downloaded PDF: {pdf_path}")

        mon_str = mon.isoformat()
        if mon_str in VERIFIED_VISUAL_OVERRIDES:
            rec = {
                "price": VERIFIED_VISUAL_OVERRIDES[mon_str],
                "method": "visual_verified_override",
                "matched_label": "visually verified from cropped PDF",
                "confidence": 1.0,
                "decimal_inferred": False,
                "stages_agree": True,
                "match_strategy": "visual_override",
            }
            ocr_count += 1
        else:
            rec = parse_digital_pdf(pdf_path)
            if rec is not None:
                digital_count += 1
            else:
                if info["filename"] in ocr_cache:
                    rec = ocr_cache[info["filename"]]
                else:
                    try:
                        rec = parse_image_pdf_ocr(pdf_path, ocr)
                        ocr_cache[info["filename"]] = rec
                    except Exception as exc:  # noqa: BLE001
                        parse_errors.append((mon_str, str(exc)))
                        continue
                ocr_count += 1
                if (
                    rec["decimal_inferred"]
                    or not rec["stages_agree"]
                    or rec["confidence"] < 0.65
                    or rec["match_strategy"] != "label"
                ):
                    flagged_for_review.append(
                        {"week_start_date": mon_str, "filename": info["filename"], **rec}
                    )

        weekly_parsed[mon] = {**info, **rec}

    ocr_cache_path.write_text(json.dumps(ocr_cache, indent=2), encoding="utf-8")
    if parse_errors:
        print(f"PARSE ERRORS ({len(parse_errors)}):")
        for m_str, err in parse_errors:
            print(f"  {m_str}: {err}")
        raise SystemExit(1)

    print(f"Parsed {len(weekly_parsed)} weekly PDFs (digital={digital_count}, ocr={ocr_count}).")

    # 2. Parse all 35 Daily Price Index PDFs (Oct 19 - Nov 22, 2026) and verify overlap agreement
    daily_by_week: dict[date, list[tuple[date, float]]] = {}
    for d, info in daily_catalog.items():
        pdf_path = DAILY_2026_PDF_DIR / info["filename"]
        rec = parse_digital_pdf(pdf_path)
        if rec is None:
            rec = parse_image_pdf_ocr(pdf_path, ocr)
        mon = snap_to_w_mon(d)
        daily_by_week.setdefault(mon, []).append((d, rec["price"]))

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    overlap_rows: list[dict[str, Any]] = []
    for mon in sorted(daily_by_week):
        vals = [p for _, p in daily_by_week[mon]]
        daily_mean = round(sum(vals) / len(vals), 2)
        if mon in weekly_parsed:
            official = weekly_parsed[mon]["price"]
            diff = round(daily_mean - official, 2)
            overlap_rows.append(
                {
                    "week_start_date": mon.isoformat(),
                    "daily_days_count": len(vals),
                    "daily_index_mean_php_kg": daily_mean,
                    "official_weekly_pdf_php_kg": official,
                    "diff_daily_minus_weekly": diff,
                    "abs_diff_php_kg": round(abs(diff), 2),
                }
            )

    overlap_csv = TABLES_DIR / "da_daily_overlap_check.csv"
    with overlap_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(overlap_rows[0].keys()))
        writer.writeheader()
        writer.writerows(overlap_rows)

    max_overlap_diff = max(r["abs_diff_php_kg"] for r in overlap_rows)
    mean_overlap_mae = round(sum(r["abs_diff_php_kg"] for r in overlap_rows) / len(overlap_rows), 3)
    print(f"Daily overlap check ({len(overlap_rows)} weeks): MAE={mean_overlap_mae:.3f}, max_diff={max_overlap_diff:.2f} PHP/kg")
    for r in overlap_rows:
        print(" ", r)

    # 3. Assemble full 171-Monday grid with strict imputation rules
    grid = generate_monday_grid(RICE_START, STUDY_END_MONDAY)
    final_rows: list[dict[str, Any]] = []
    prev_price: float | None = None
    large_jumps: list[dict[str, Any]] = []

    for mon in grid:
        if mon in weekly_parsed:
            rec = weekly_parsed[mon]
            price = round(float(rec["price"]), 2)
            daily_flag = 0
            ffill_flag = 0
            src_file = Path(rec["url"].split("?")[0]).name
            method = rec["method"]
        elif mon == EXPECTED_DAILY_IMPUTED_WEEK:
            if max_overlap_diff > 1.50:
                raise RuntimeError(f"Daily overlap disagreement too large ({max_overlap_diff} PHP/kg)")
            vals = [p for _, p in daily_by_week[mon]]
            price = round(sum(vals) / len(vals), 2)
            daily_flag = 1
            ffill_flag = 0
            src_file = f"IMPUTED_DAILY_INDEX_{mon.isoformat()}_n{len(vals)}"
            method = "daily_index_imputed"
        elif mon in EXPECTED_FFILL_WEEKS:
            if prev_price is None:
                raise RuntimeError(f"Cannot forward-fill {mon.isoformat()} without prior week")
            price = prev_price
            daily_flag = 0
            ffill_flag = 1
            src_file = f"FFILL_FROM_PRIOR_WEEK_{mon.isoformat()}"
            method = "ffill_imputed"
        else:
            raise RuntimeError(f"Unexpected missing week outside known 3 missing weeks: {mon.isoformat()}")

        if prev_price is not None and abs(price - prev_price) > 2.00:
            large_jumps.append(
                {
                    "week_start_date": mon.isoformat(),
                    "prev_price": prev_price,
                    "price": price,
                    "delta": round(price - prev_price, 2),
                    "method": method,
                    "filename": weekly_parsed[mon]["filename"] if mon in weekly_parsed else src_file,
                }
            )
        prev_price = price

        final_rows.append(
            {
                "week_start_date": mon.isoformat(),
                "local_rice_php_kg": f"{price:.2f}",
                "rice_daily_imputed_flag": daily_flag,
                "rice_ffill_flag": ffill_flag,
                "source_file": src_file,
            }
        )

    PROCESSED_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PROCESSED_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "week_start_date",
                "local_rice_php_kg",
                "rice_daily_imputed_flag",
                "rice_ffill_flag",
                "source_file",
            ],
        )
        writer.writeheader()
        writer.writerows(final_rows)

    # Yearly stats & 2023->2024 Mon-Fri transition check
    by_year_prices: dict[int, list[float]] = {2023: [], 2024: [], 2025: [], 2026: []}
    for r in final_rows:
        by_year_prices[int(r["week_start_date"][:4])].append(float(r["local_rice_php_kg"]))

    year_summary = {
        str(yr): {
            "weeks": len(ps),
            "min": min(ps),
            "max": max(ps),
            "mean": round(sum(ps) / len(ps), 2),
        }
        for yr, ps in by_year_prices.items()
    }

    audit = {
        "total_weeks": len(final_rows),
        "weekly_pdfs_parsed": len(weekly_parsed),
        "digital_pdfs": digital_count,
        "ocr_image_pdfs": ocr_count,
        "daily_imputed_weeks": [EXPECTED_DAILY_IMPUTED_WEEK.isoformat()],
        "ffill_imputed_weeks": [d.isoformat() for d in EXPECTED_FFILL_WEEKS],
        "daily_overlap_mae_php_kg": mean_overlap_mae,
        "daily_overlap_max_diff_php_kg": max_overlap_diff,
        "year_summary": year_summary,
        "transition_2023_12_25_to_2024_01_01": {
            "2023-12-25": weekly_parsed[date(2023, 12, 25)]["price"],
            "2024-01-01": weekly_parsed[date(2024, 1, 1)]["price"],
            "delta": round(
                weekly_parsed[date(2024, 1, 1)]["price"]
                - weekly_parsed[date(2023, 12, 25)]["price"],
                2,
            ),
        },
        "flagged_ocr_count": len(flagged_for_review),
        "flagged_ocr_rows": flagged_for_review,
        "large_jumps_gt_2php": large_jumps,
    }
    audit_path = TABLES_DIR / "da_rice_audit_summary.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(f"\nExported {PROCESSED_CSV_PATH} ({len(final_rows)} rows).")
    print(f"Flagged OCR rows for review: {len(flagged_for_review)}")
    for fl in flagged_for_review:
        print("  FLAG:", fl["week_start_date"], fl["price"], f"conf={fl['confidence']}", f"agree={fl['stages_agree']}", f"inf={fl['decimal_inferred']}", f"strat={fl['match_strategy']}")
    print(f"Large week-over-week jumps (>2.00 PHP/kg): {len(large_jumps)}")
    for jp in large_jumps:
        print("  JUMP:", jp)


def run_psa_cross_validation() -> dict[str, Any]:
    """Cross-validate DA NCR weekly series (monthly mean) against PSA OpenSTAT NCR Well-Milled Rice."""
    from scipy.stats import pearsonr

    psa_csv_path = RAW_DIR / "psa_openstat_ncr_rice.csv"
    if not psa_csv_path.exists():
        raise FileNotFoundError(
            f"Missing {psa_csv_path}. Fetch CSV from PSA OpenSTAT PX-Web table 0042M4ARN01.px first."
        )

    month_name_to_num = {
        "January": 1, "February": 2, "March": 3, "April": 4,
        "May": 5, "June": 6, "July": 7, "August": 8,
        "September": 9, "October": 10, "November": 11, "December": 12,
    }
    psa_monthly: dict[str, float] = {}
    with psa_csv_path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        row = next(reader)
        for col, raw_val in row.items():
            parts = col.strip().split()
            if len(parts) == 2 and parts[0].isdigit() and parts[1] in month_name_to_num:
                val_str = (raw_val or "").strip()
                if val_str and val_str != ".":
                    ym = f"{parts[0]}-{month_name_to_num[parts[1]]:02d}"
                    psa_monthly[ym] = float(val_str)

    # Aggregate non-imputed DA weekly prices by YYYY-MM
    da_by_month: dict[str, list[float]] = {}
    with PROCESSED_CSV_PATH.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ym = r["week_start_date"][:7]
            da_by_month.setdefault(ym, []).append(float(r["local_rice_php_kg"]))

    rows: list[dict[str, Any]] = []
    for ym in sorted(da_by_month):
        if ym not in psa_monthly:
            continue
        da_mean = round(sum(da_by_month[ym]) / len(da_by_month[ym]), 2)
        psa_val = round(psa_monthly[ym], 2)
        diff = round(da_mean - psa_val, 2)
        rows.append(
            {
                "year_month": ym,
                "da_weeks_in_month": len(da_by_month[ym]),
                "da_monthly_mean_php_kg": da_mean,
                "psa_openstat_ncr_php_kg": psa_val,
                "diff_da_minus_psa": diff,
                "abs_diff_php_kg": round(abs(diff), 2),
            }
        )

    out_csv = TABLES_DIR / "da_vs_psa_validation.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    da_arr = np.array([r["da_monthly_mean_php_kg"] for r in rows])
    psa_arr = np.array([r["psa_openstat_ncr_php_kg"] for r in rows])
    r_val, p_val = pearsonr(da_arr, psa_arr)
    post_rows = [r for r in rows if r["year_month"] >= "2023-11"]
    r_post, p_post = pearsonr(
        np.array([r["da_monthly_mean_php_kg"] for r in post_rows]),
        np.array([r["psa_openstat_ncr_php_kg"] for r in post_rows]),
    )
    mae = float(np.mean(np.abs(da_arr - psa_arr)))
    mean_bias = float(np.mean(da_arr - psa_arr))
    summary = {
        "overlapping_months": len(rows),
        "first_overlap_month": rows[0]["year_month"],
        "last_overlap_month": rows[-1]["year_month"],
        "pearson_r": round(float(r_val), 4),
        "pearson_p_value": float(p_val),
        "post_eo39_months": len(post_rows),
        "post_eo39_pearson_r": round(float(r_post), 4),
        "post_eo39_pearson_p_value": float(p_post),
        "mae_php_kg": round(mae, 3),
        "mean_bias_da_minus_psa_php_kg": round(mean_bias, 3),
    }
    print(f"PSA OpenSTAT Cross-Validation ({summary['overlapping_months']} months: {summary['first_overlap_month']}..{summary['last_overlap_month']}):")
    print(f"  Pearson r = {summary['pearson_r']:.4f} (p = {summary['pearson_p_value']:.2e})")
    print(f"  MAE = {summary['mae_php_kg']:.3f} PHP/kg | Mean Bias (DA - PSA) = {summary['mean_bias_da_minus_psa_php_kg']:+.3f} PHP/kg")

    # Merge PSA summary into audit JSON
    audit_path = TABLES_DIR / "da_rice_audit_summary.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        audit["psa_openstat_validation"] = summary
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="DA Bantay Presyo Local Well-Milled Rice pipeline")
    parser.add_argument("--refresh-html", action="store_true", help="Re-download DA HTML page")
    parser.add_argument("--download-all", action="store_true", help="Download all 168 weekly + Oct-Nov daily PDFs")
    parser.add_argument("--benchmark-ocr", action="store_true", help="Benchmark OCR on 10 digital PDFs")
    parser.add_argument("--parse", action="store_true", help="Parse all PDFs and export da_rice_weekly.csv")
    parser.add_argument("--psa-check", action="store_true", help="Cross-validate against PSA OpenSTAT NCR prices")
    args = parser.parse_args()

    if args.download_all:
        html = load_da_html(refresh=args.refresh_html)
        weekly_catalog = extract_weekly_pdf_catalog(html)
        daily_catalog = extract_daily_2026_catalog(html)
        all_weekly = [(info["url"], WEEKLY_PDF_DIR / info["filename"]) for info in weekly_catalog.values()]
        all_daily = [(info["url"], DAILY_2026_PDF_DIR / info["filename"]) for info in daily_catalog.values()]
        failures = download_batch(all_weekly + all_daily, max_workers=6)
        if failures:
            raise SystemExit(1)

    if args.benchmark_ocr:
        benchmark_ocr_on_digital(n_samples=10)

    if args.parse:
        run_parse_and_audit()

    if args.psa_check:
        run_psa_cross_validation()


if __name__ == "__main__":
    main()
