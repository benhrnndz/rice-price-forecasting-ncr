"""Phase 1 (Owner: Lester) — PAGASA PAR cyclone audit and weekly Luzon/NCR shock table.

Contract (per docs/SPEC.md Section 3.3):
- Audit all PAR tropical cyclones overlapping 2023-07-24 to 2026-11-29
  (67 total PAR cyclones: 2 lead-in cyclones Egay & Falcon + 65 PAR cyclones
  from 2023-08-21 onward).
- Set `typhoon_luzon_ncr_flag=1` ONLY for:
  (a) direct Luzon/NCR landfall (Regions I-V, CAR, NCR) per PAGASA Observed Landfalls, OR
  (b) TCWS No. 2+ raised in NCR or Central Luzon, OR
  (c) documented Luzon highway/agricultural Habagat flooding per NDRRMC/DA bulletins.
- Keep `typhoon_intensity_score` (0=none, 1=TD/TS, 2=STS/TY, 3=STY at Luzon landfall
  or closest approach) separate from the flag and map only actual Luzon impact dates
  onto W-MON using `max(intensity_score)` on overlapping storms.
- Outputs:
  * `data/processed/pagasa_cyclones_2023_2026.csv`
  * `data/processed/weekly_typhoon_features.csv` (175 rows: `week_start_date`,
    `typhoon_luzon_ncr_flag`, `typhoon_intensity_score`, `active_cyclones`)
  * `outputs/tables/pagasa_typhoon_audit_summary.json`
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import requests

from src.utils.leakage import (
    EXOG_START,
    EXPECTED_EXOG_WEEKS,
    FIRST_ORIGIN,
    INITIAL_TRAIN_END_ORIGIN,
    LAST_ORIGIN,
    RICE_START,
    STUDY_END_MONDAY,
    TEST_START_ORIGIN,
    generate_monday_grid,
    snap_to_w_mon,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw" / "pagasa"
CYCLONES_CSV_PATH = REPO_ROOT / "data" / "processed" / "pagasa_cyclones_2023_2026.csv"
WEEKLY_TYPHOON_CSV_PATH = REPO_ROOT / "data" / "processed" / "weekly_typhoon_features.csv"
AUDIT_JSON_PATH = REPO_ROOT / "outputs" / "tables" / "pagasa_typhoon_audit_summary.json"
DA_RICE_CSV_PATH = REPO_ROOT / "data" / "processed" / "da_rice_weekly.csv"

PAGASA_PRELIM_URL = "https://bagong.pagasa.dost.gov.ph/tropical-cyclone/publications/preliminary-report"
PAGASA_ARTC_2023_URL = "https://pubfiles.pagasa.dost.gov.ph/pagasaweb/files/tamss/weather/tcsummary/PAGASA_ARTC_2023.pdf"


@dataclass(frozen=True)
class CycloneRecord:
    year: int
    cyclone_name: str
    par_entry_date: str
    par_exit_date: str
    peak_category: str
    landfall_or_impact_region: str
    luzon_ncr_relevant: int
    intensity_score: int
    luzon_impact_start_date: str
    luzon_impact_end_date: str
    evidence_source: str


# Verified PAR tropical cyclone registry (2023-07-24 to 2026-11-29).
# Dates are UTC/PHT operational PAR bounds from PAGASA ARTC 2023 (for 2023) and
# PAGASA Tropical Cyclone Preliminary Reports / NDRRMC Situational Reports (2024-2026).
CYCLONE_REGISTRY: tuple[CycloneRecord, ...] = (
    # --- 2023 Lead-In Buffer (2023-07-24 to 2023-08-20) ---
    CycloneRecord(
        2023, "Egay", "2023-07-20", "2023-07-27", "STY",
        "Landfalls Fuga & Dalupiri Is., Cagayan (Reg II); severe Luzon Habagat flooding (PHP 15.06B)",
        1, 3, "2023-07-24", "2023-07-27",
        "PAGASA_ARTC_2023.pdf (pp. 68-73, Table 4.5.1, NDRRMC PHP 15.058B w/ Falcon)",
    ),
    CycloneRecord(
        2023, "Falcon", "2023-07-28", "2023-08-01", "TY",
        "Non-landfalling; enhanced SW Monsoon (Habagat) flooding across Luzon w/ Egay",
        1, 2, "2023-07-28", "2023-08-01",
        "PAGASA_ARTC_2023.pdf (pp. 74-76, Footnote 2: SW Monsoon enhanced by Egay & Falcon)",
    ),
    # --- 2023 Study Window (2023-08-21 onward; 5 storms) ---
    CycloneRecord(
        2023, "Goring", "2023-08-22", "2023-08-30", "STY",
        "Non-landfalling; TCWS #5 Extreme N. Luzon; SW Monsoon Luzon flooding (PHP 2.42B)",
        1, 3, "2023-08-25", "2023-08-30",
        "PAGASA_ARTC_2023.pdf (pp. 78-82, Footnote 3: SW Monsoon w/ Hanna & Ineng)",
    ),
    CycloneRecord(
        2023, "Hanna", "2023-08-30", "2023-09-03", "TY",
        "Non-landfalling; enhanced SW Monsoon heavy rains in Benguet, Zambales, Bataan, Rizal",
        1, 2, "2023-09-01", "2023-09-04",
        "PAGASA_ARTC_2023.pdf (pp. 84-88, Table 4.8.2 & Footnote 4)",
    ),
    CycloneRecord(
        2023, "Ineng", "2023-09-04", "2023-09-05", "TS",
        "Non-landfalling offshore Philippine Sea (880 km E of Extreme N. Luzon); no TCWS",
        0, 0, "", "",
        "PAGASA_ARTC_2023.pdf (pp. 90-92, Table 4.9.1: no TCWS, offshore)",
    ),
    CycloneRecord(
        2023, "Jenny", "2023-09-29", "2023-10-05", "TY",
        "Non-landfalling (Taiwan); TCWS #3 in Batanes/Extreme N. Luzon only; no NDRRMC damage",
        0, 0, "", "",
        "PAGASA_ARTC_2023.pdf (pp. 93-97, Table 4.10.1: 7 N. Luzon provinces, No report damage)",
    ),
    CycloneRecord(
        2023, "Kabayan", "2023-12-16", "2023-12-18", "TS",
        "Landfall Manay, Davao Oriental (Mindanao); TCWS #2 Mindanao/Visayas only",
        0, 0, "", "",
        "PAGASA_ARTC_2023.pdf (pp. 99-103, Table 4.11.1)",
    ),
    # --- 2024 Study Window (18 storms) ---
    CycloneRecord(
        2024, "Aghon", "2024-05-23", "2024-05-29", "TY",
        "Landfalls Masbate (Reg V), Marinduque (IV-B), Lucena/Patnanungan/Burdeos, Quezon (IV-A)",
        1, 2, "2024-05-25", "2024-05-27",
        "PAGASA_Prelim_2024_AGHON_Rev.2.pdf (TCWS #3, NDRRMC 152,266 affected, PHP 1.027B)",
    ),
    CycloneRecord(
        2024, "Butchoy", "2024-07-18", "2024-07-19", "TD",
        "Developed over Mindoro Strait (W Phil Sea); no landfall, no TCWS, no NDRRMC TC impacts",
        0, 0, "", "",
        "PAGASA_Prelim_2024_BUTCHOY_Rev.1.pdf (peak TD in PAR; TC itself had no notable impacts)",
    ),
    CycloneRecord(
        2024, "Carina", "2024-07-19", "2024-07-24", "STY",
        "Non-landfalling; severe Habagat flooding in Metro Manila & Luzon (6.50M affected, PHP 10.37B)",
        1, 3, "2024-07-22", "2024-07-25",
        "PAGASA_Prelim_2024_CARINA_Rev.1.pdf (QC 323.9mm/24h, NDRRMC PHP 10.372B)",
    ),
    CycloneRecord(
        2024, "Dindo", "2024-08-18", "2024-08-18", "TS",
        "Offshore Extreme N. Luzon; no landfall, no TCWS, hazards not high to trigger impacts",
        0, 0, "", "",
        "PAGASA_Prelim_2024_DINDO_Rev.1.pdf (23h in PAR, no TCWS, no impacts)",
    ),
    CycloneRecord(
        2024, "Enteng", "2024-09-01", "2024-09-03", "STS",
        "Landfall Casiguran, Aurora (Reg III) + enhanced SW Monsoon (3.03M affected, PHP 2.61B)",
        1, 2, "2024-09-01", "2024-09-03",
        "PAGASA_Prelim_2024_ENTENG_Rev.1.pdf (peak STS in PAR, Casiguran landfall, PHP 2.612B)",
    ),
    CycloneRecord(
        2024, "Ferdie", "2024-09-13", "2024-09-13", "STS",
        "Offshore (6h in PAR); initiated prolonged Luzon Habagat flooding w/ Gener-Helen-Igme (PHP 1.12B)",
        1, 2, "2024-09-13", "2024-09-13",
        "PAGASA_Prelim_2024_FERDIE_Rev.1.pdf (NDRRMC 1.63M affected, PHP 1.121B cluster)",
    ),
    CycloneRecord(
        2024, "Gener", "2024-09-15", "2024-09-17", "TD",
        "Landfall Palanan, Isabela (Reg II) + continuous SW Monsoon flooding w/ Ferdie-Helen-Igme",
        1, 1, "2024-09-16", "2024-09-17",
        "PAGASA_Prelim_2024_GENER_Rev.1.pdf (30 kt TD in PAR, Palanan landfall, PHP 1.121B cluster)",
    ),
    CycloneRecord(
        2024, "Helen", "2024-09-17", "2024-09-18", "TS",
        "Offshore; sustained Habagat rains in Pangasinan, Bataan, Pampanga (Ferdie-Gener-Helen-Igme)",
        1, 1, "2024-09-17", "2024-09-18",
        "PAGASA_Prelim_2024_HELEN_Rev.1.pdf (Table 1 Pangasinan/Bataan/Pampanga, PHP 1.121B cluster)",
    ),
    CycloneRecord(
        2024, "Igme", "2024-09-19", "2024-09-20", "TD",
        "Offshore Batanes; continued Habagat rains in Zambales (315.7 mm), Bataan, Baguio",
        1, 1, "2024-09-19", "2024-09-20",
        "PAGASA_Prelim_2024_IGME_Rev.2.pdf (Table 1 Zambales/Subic/Quezon/Baguio, PHP 1.121B cluster)",
    ),
    CycloneRecord(
        2024, "Julian", "2024-09-26", "2024-10-04", "STY",
        "Close approach Batanes; TCWS #4 N. Luzon; torrential monsoon rains NW Luzon (PHP 1.57B)",
        1, 3, "2024-09-29", "2024-10-01",
        "PAGASA_Prelim_2024_JULIAN_Rev.2.pdf (Laoag 481.6mm/24h, NDRRMC 380,778 affected, PHP 1.572B)",
    ),
    CycloneRecord(
        2024, "Kristine", "2024-10-20", "2024-10-25", "STS",
        "Landfall Divilacan, Isabela (Reg II); severe Luzon/NCR/Bicol/CALABARZON flooding (PHP 18.4B)",
        1, 2, "2024-10-21", "2024-10-25",
        "PAGASA_Prelim_2024_KRISTINE.pdf (55 kt STS in PAR, 56 provinces, PHP 18.400B w/ Leon)",
    ),
    CycloneRecord(
        2024, "Leon", "2024-10-26", "2024-10-31", "STY",
        "Non-landfalling (Batanes close approach Oct 30-31); TCWS #5 Extreme N. Luzon only; impacts driven by Kristine",
        0, 0, "", "",
        "PAGASA_Prelim_2024_LEON.pdf (no landfall; Mindoro/Visayas/Batanes rain, Kristine drove impacts)",
    ),
    CycloneRecord(
        2024, "Marce", "2024-11-03", "2024-11-08", "TY",
        "Landfalls Santa Ana & Sanchez Mira, Cagayan (Reg II); TCWS #4 N. Luzon",
        1, 2, "2024-11-07", "2024-11-08",
        "PAGASA_Prelim_2024_MARCE_Rev.1.pdf (387,514 affected, PHP 192.7M)",
    ),
    CycloneRecord(
        2024, "Nika", "2024-11-08", "2024-11-12", "TY",
        "Landfall Dilasag, Aurora (Reg III, Central Luzon); TCWS #4 (Nika-Ofel-Pepito PHP 3.75B)",
        1, 2, "2024-11-11", "2024-11-12",
        "PAGASA_Prelim_2024_NIKA_Rev.1.pdf (28 provinces incl. NCR, PHP 3.745B cluster)",
    ),
    CycloneRecord(
        2024, "Ofel", "2024-11-11", "2024-11-16", "STY",
        "Landfall Baggao, Cagayan (Reg II); TCWS #5 (Nika-Ofel-Pepito PHP 3.75B)",
        1, 3, "2024-11-14", "2024-11-15",
        "PAGASA_Prelim_2024_OFEL_Rev.1.pdf (Baggao landfall, PHP 3.745B cluster)",
    ),
    CycloneRecord(
        2024, "Pepito", "2024-11-14", "2024-11-18", "STY",
        "Landfalls Panganiban, Catanduanes (Reg V) & Dipaculao, Aurora (Reg III); TCWS #5",
        1, 3, "2024-11-16", "2024-11-18",
        "PAGASA_Prelim_2024_PEPITO_Rev.1.pdf (46 provinces, PHP 3.745B cluster)",
    ),
    CycloneRecord(
        2024, "Querubin", "2024-12-16", "2024-12-19", "TD",
        "Offshore E. Mindanao; no landfall; shear-line flooding in Eastern Visayas only",
        0, 0, "", "",
        "PAGASA_Prelim_2024_QUERUBIN.pdf (TCWS #1 in 2 provinces, no Luzon/NCR impact)",
    ),
    CycloneRecord(
        2024, "Romina", "2024-12-21", "2024-12-25", "TD",
        "South China Sea off Sarawak/Kalayaan (outside PAR; domestically named); shear-line rain Visayas/Bicol",
        0, 0, "", "",
        "PAGASA_Prelim_2024_ROMINA.pdf (TCWS #1 Kalayaan/Balabac Palawan only)",
    ),
    # --- 2025 Study Window (23 storms) ---
    CycloneRecord(
        2025, "Auring", "2025-06-11", "2025-06-12", "TD",
        "Offshore Batanes; no landfall, no TCWS, no widespread agricultural/infrastructure damage",
        0, 0, "", "",
        "PAGASA_Prelim_2025_AURING_rev2.pdf & NDRRMC SitRep No. 5",
    ),
    CycloneRecord(
        2025, "Bising", "2025-07-02", "2025-07-06", "TY",
        "Offshore N. Luzon/Taiwan; enhanced Habagat flooding & landslides in N. & Central Luzon",
        1, 2, "2025-07-02", "2025-07-06",
        "PAGASA_Prelim_2025_BISING_rev2.pdf (Subic 402.6mm, Zambales 299.3mm, NDRRMC SitRep No. 8)",
    ),
    CycloneRecord(
        2025, "Crising", "2025-07-16", "2025-07-19", "STS",
        "Luzon Strait; TCWS #2 (21 provinces); massive Habagat flooding Luzon (PHP 21.38B cluster)",
        1, 2, "2025-07-17", "2025-07-19",
        "PAGASA_Prelim_2025_CRISING_rev2.pdf (55 kt STS in PAR, NDRRMC SitRep No. 51 PHP 21.380B)",
    ),
    CycloneRecord(
        2025, "Dante", "2025-07-22", "2025-07-24", "TS",
        "Offshore Philippine Sea (1,165 km E of Central Luzon); no TCWS; rainfall attributed to Emong",
        0, 0, "", "",
        "PAGASA_Prelim_2025_DANTE_rev2.pdf (no landfall, no TCWS, indirect synoptic modulation)",
    ),
    CycloneRecord(
        2025, "Emong", "2025-07-22", "2025-07-25", "TY",
        "Landfalls Calayan (Cagayan), Agno (Pangasinan, Reg I), Narvacan (Ilocos Sur, Reg I); TCWS #4",
        1, 2, "2025-07-22", "2025-07-25",
        "PAGASA_Prelim_2025_EMONG_rev2.pdf (21 provinces, NDRRMC SitRep No. 51 PHP 21.380B cluster)",
    ),
    CycloneRecord(
        2025, "Fabian", "2025-08-07", "2025-08-08", "TD",
        "Offshore W of La Union/Ilocos Sur; no landfall, no TCWS, no NDRRMC report",
        0, 0, "", "",
        "PAGASA_Prelim_2025_FABIAN_rev2.pdf",
    ),
    CycloneRecord(
        2025, "Gorio", "2025-08-10", "2025-08-13", "TY",
        "Passed N of Batanes toward Taiwan; TCWS #2 in Batanes (1 province) only; no NDRRMC damage",
        0, 0, "", "",
        "PAGASA_Prelim_2025_GORIO_rev2.pdf",
    ),
    CycloneRecord(
        2025, "Huaning", "2025-08-17", "2025-08-18", "TD",
        "Offshore NE of Batanes; no landfall, no TCWS, no NDRRMC report",
        0, 0, "", "",
        "PAGASA_Prelim_2025_HUANING_rev2.pdf (peak 30 kt TD in PAR)",
    ),
    CycloneRecord(
        2025, "Isang", "2025-08-21", "2025-08-22", "TS",
        "Landfall Casiguran, Aurora (Reg III, Central Luzon); 16 provinces under TCWS #1; SW Monsoon",
        1, 1, "2025-08-22", "2025-08-22",
        "PAGASA_Prelim_2025_ISANG_rev2.pdf (40 kt TS in PAR, Casiguran landfall, NDRRMC SitRep No. 5)",
    ),
    CycloneRecord(
        2025, "Jacinto", "2025-08-28", "2025-08-28", "TD",
        "West Philippine Sea (415 km W of Bataan); no landfall, no TCWS, no agricultural damage",
        0, 0, "", "",
        "PAGASA_Prelim_2025_JACINTO_rev2.pdf (25 kt TD in PAR; NDRRMC SitRep No. 9: 0 ag damage)",
    ),
    CycloneRecord(
        2025, "Kiko", "2025-09-02", "2025-09-03", "TD",
        "Far offshore (1,055 km E of Extreme N. Luzon); no TCWS, no damages or casualties",
        0, 0, "", "",
        "PAGASA_Prelim_2025_KIKO_rev2.pdf (25 kt TD in PAR; did not directly influence weather)",
    ),
    CycloneRecord(
        2025, "Lannie", "2025-09-05", "2025-09-06", "TD",
        "West Philippine Sea (285 km W of Sinait); no landfall, no TCWS, no damages or casualties",
        0, 0, "", "",
        "PAGASA_Prelim_2025_LANNIE_rev2.pdf (25 kt TD in PAR; NDRRMC SitRep No. 2: 0 damages)",
    ),
    CycloneRecord(
        2025, "Mirasol", "2025-09-16", "2025-09-17", "TS",
        "Landfall Casiguran, Aurora (Reg III, Central Luzon); 21 provinces under TCWS #1",
        1, 1, "2025-09-16", "2025-09-17",
        "PAGASA_Prelim_2025_MIRASOL_rev2.pdf (40 kt TS in PAR, Casiguran landfall)",
    ),
    CycloneRecord(
        2025, "Nando", "2025-09-17", "2025-09-22", "STY",
        "Landfall Panuitan Is., Calayan, Cagayan (Reg II); TCWS #5; Habagat w/ Mirasol & Opong",
        1, 3, "2025-09-21", "2025-09-22",
        "PAGASA_Prelim_2025_NANDO_rev2.pdf (110 kt STY in PAR, Calayan landfall, NDRRMC SitRep No. 10)",
    ),
    CycloneRecord(
        2025, "Opong", "2025-09-23", "2025-09-27", "TY",
        "Landfalls E. Samar, Masbate (Reg V), Romblon, Oriental Mindoro; TCWS #4 (50 provinces, PHP 4.97B)",
        1, 2, "2025-09-25", "2025-09-26",
        "PAGASA_Prelim_2025_OPONG_rev2.pdf (70 kt TY in PAR, Masbate landfall, NDRRMC SitRep No. 37)",
    ),
    CycloneRecord(
        2025, "Paolo", "2025-10-01", "2025-10-03", "TY",
        "Landfall Dinapigue, Isabela (Reg II); TCWS #4 (25 provinces, PHP 106.2M)",
        1, 2, "2025-10-02", "2025-10-03",
        "PAGASA_Prelim_2025_PAOLO_rev2.pdf (65 kt TY in PAR, Dinapigue landfall, NDRRMC SitRep No. 6)",
    ),
    CycloneRecord(
        2025, "Quedan", "2025-10-09", "2025-10-09", "TS",
        "Far offshore (2,215 km E of Central Luzon); no landfall, no TCWS, no Philippine impact",
        0, 0, "", "",
        "PAGASA_Prelim_2025_QUEDAN_rev1.pdf (35 kt TS in PAR, 9.3h)",
    ),
    CycloneRecord(
        2025, "Ramil", "2025-10-16", "2025-10-19", "TS",
        "Landfalls N. Samar, Gubat (Sorsogon, Reg V), Buenavista (Quezon, IV-A), Samal (Bataan, Reg III)",
        1, 1, "2025-10-18", "2025-10-19",
        "PAGASA_Prelim_2025_RAMIL_rev1.pdf (35 kt TS in PAR, TCWS #2, 40 provinces)",
    ),
    CycloneRecord(
        2025, "Salome", "2025-10-22", "2025-10-23", "TD",
        "Offshore Batanes/Ilocos Sur; TCWS #2 Extreme N. Luzon only; hazards not high to trigger impacts",
        0, 0, "", "",
        "PAGASA_Prelim_2025_SALOME_rev1.pdf (30 kt TD, very limited to Extreme N. Luzon)",
    ),
    CycloneRecord(
        2025, "Tino", "2025-11-01", "2025-11-05", "TY",
        "Traversed Visayas & Northern Palawan (Reg IV-B/VI/VII/VIII); no Regions I-V/CAR/NCR landfall",
        0, 0, "", "",
        "PAGASA_Prelim_2025_TINO_rev1.pdf (landfalls Leyte, Cebu, Negros, Guimaras, Iloilo, Palawan)",
    ),
    CycloneRecord(
        2025, "Uwan", "2025-11-07", "2025-11-13", "STY",
        "Landfall Dinalungan, Aurora (Reg III, Central Luzon); TCWS #5 (59 provinces incl. NCR)",
        1, 3, "2025-11-09", "2025-11-10",
        "PAGASA_Prelim_2025_UWAN_rev1.pdf (100 kt STY in PAR, Dinalungan landfall)",
    ),
    CycloneRecord(
        2025, "Verbena", "2025-11-23", "2025-11-26", "STS",
        "Traversed Mindanao, Visayas & Linapacan, Palawan (Reg IV-B); no Regions I-V/CAR/NCR landfall",
        0, 0, "", "",
        "PAGASA_Prelim_2025_VERBENA_rev1.pdf (landfalls Surigao del Sur, Visayas, Linapacan Palawan)",
    ),
    CycloneRecord(
        2025, "Wilma", "2025-12-04", "2025-12-07", "TD",
        "Landfalls Dolores, Eastern Samar (Reg VIII); TCWS #1 only; no Luzon/NCR impact",
        0, 0, "", "",
        "PAGASA_Prelim_2025_WILMA_rev1.pdf",
    ),
    # --- 2026 Study Window through 2026-11-29 (19 storms) ---
    CycloneRecord(
        2026, "Ada", "2026-01-14", "2026-01-22", "TS",
        "Offshore E of Bicol; TCWS #2 Catanduanes/CamSur only (not NCR/Central Luzon); 0 ag/infra damage",
        0, 0, "", "",
        "PAGASA_Prelim_2026_ADA_rev2.pdf (NDRRMC SitRep No. 5: no damage to housing/ag/infra)",
    ),
    CycloneRecord(
        2026, "Basyang", "2026-02-03", "2026-02-06", "TS",
        "Landfalls Mindanao & Visayas (Surigao del Sur, Bohol, Cebu, Negros); TCWS #2 Visayas/Mindanao",
        0, 0, "", "",
        "PAGASA_Prelim_2026_BASYANG_rev1.pdf",
    ),
    CycloneRecord(
        2026, "Caloy", "2026-05-09", "2026-05-11", "TD",
        "Offshore Philippine Sea E of Samar; no landfall, no TCWS",
        0, 0, "", "",
        "PAGASA_Prelim_2026_CALOY_rev2.pdf (30 kt TD in PAR)",
    ),
    CycloneRecord(
        2026, "Domeng", "2026-05-28", "2026-06-01", "TY",
        "Offshore Philippine Sea E of N. Luzon; no landfall, no TCWS, minor infra damage (PHP 3.4M)",
        0, 0, "", "",
        "PAGASA_Prelim_2026_DOMENG_rev1.pdf (no landfall, no TCWS)",
    ),
    CycloneRecord(
        2026, "Ester", "2026-06-04", "2026-06-06", "TD",
        "West Philippine Sea W of Laoag; TCWS #1 (1 province); no casualties or damage",
        0, 0, "", "",
        "PAGASA_Prelim_2026_ESTER_rev2.pdf (NDRRMC SitRep No. 1: 0 casualties/damage)",
    ),
    CycloneRecord(
        2026, "Francisco", "2026-06-20", "2026-06-25", "STY",
        "Offshore Philippine Sea E of Cagayan; TCWS #1 (2 provinces); no casualties or damage",
        0, 0, "", "",
        "PAGASA_Prelim_2026_FRANCISCO.pdf (NDRRMC SitRep No. 4: 0 casualties/damage)",
    ),
    CycloneRecord(
        2026, "Gardo", "2026-06-25", "2026-06-26", "STS",
        "Far offshore (E of Extreme N. Luzon); no landfall, no TCWS",
        0, 0, "", "",
        "PAGASA_Prelim_2026_GARDO.pdf",
    ),
    CycloneRecord(
        2026, "Henry", "2026-06-30", "2026-07-01", "TD",
        "West Philippine Sea off Lubang; TCWS #1 (3 provinces); no casualties or damage",
        0, 0, "", "",
        "PAGASA_Prelim_2026_HENRY.pdf (25 kt TD in PAR; NDRRMC SitRep No. 2: 0 casualties/damage)",
    ),
    CycloneRecord(
        2026, "Inday", "2026-07-07", "2026-07-11", "STY",
        "Offshore N. Luzon; TCWS #2 (12 provinces); widespread Luzon Habagat flooding (782,874 affected)",
        1, 3, "2026-07-09", "2026-07-11",
        "PAGASA_Prelim_2026_INDAY_rev1.pdf (Zambales/Rizal/Subic rain, NDRRMC SitRep No. 6)",
    ),
    CycloneRecord(
        2026, "Josie", "2026-07-13", "2026-07-14", "TD",
        "Far offshore (1,180 km E of Central Luzon); weakened in PAR; no TCWS",
        0, 0, "", "",
        "PAGASA_Prelim_2026_JOSIE.pdf",
    ),
    CycloneRecord(
        2026, "Kiyapo", "2026-07-22", "2026-07-24", "STS",
        "Landfall Camiguin Is., Calayan, Cagayan (Reg II); TCWS #3 (15 provinces) + SW Monsoon",
        1, 2, "2026-07-24", "2026-07-25",
        "PAGASA_Prelim_2026_KIYAPO.pdf (60 kt STS in PAR, Calayan landfall, NDRRMC SitRep No. 7)",
    ),
    CycloneRecord(
        2026, "Luis", "2026-08-01", "2026-08-03", "TD",
        "Landfall Maconacon, Isabela (Reg II); severe Luzon Habagat flooding w/ Maymay (PHP 4.01B+)",
        1, 1, "2026-08-02", "2026-08-03",
        "PAGASA_Prelim_2026_LUIS.pdf (Maconacon landfall, NDRRMC SitRep No. 15 & No. 48)",
    ),
    CycloneRecord(
        2026, "Maymay", "2026-08-04", "2026-08-06", "TS",
        "Landfall Santa Catalina, Ilocos Sur (Reg I); TCWS #2; severe Luzon Habagat flooding",
        1, 1, "2026-08-05", "2026-08-06",
        "PAGASA_Prelim_2026_MAYMAY.pdf (Santa Catalina landfall, NDRRMC SitRep No. 15 & No. 48)",
    ),
    CycloneRecord(
        2026, "Neneng", "2026-08-18", "2026-08-20", "TD",
        "Offshore NE Luzon; enhanced Luzon Habagat flooding & PHP 4.1B+ ag damage cluster w/ Luis-Maymay-Pilandok",
        1, 1, "2026-08-18", "2026-08-20",
        "PAGASA Tropical Cyclone Bulletins (Aug 18-20, 2026) & NDRRMC SitRep No. 48 (cited in PAGASA_Prelim_2026_PILANDOK.pdf)",
    ),
    CycloneRecord(
        2026, "Obet", "2026-08-24", "2026-08-24", "TY",
        "Far offshore (8.2h in PAR); no landfall, no TCWS, no Philippine impact",
        0, 0, "", "",
        "PAGASA_Prelim_2026_OBET.pdf",
    ),
    CycloneRecord(
        2026, "Pilandok", "2026-08-30", "2026-09-02", "TS",
        "Offshore E of Luzon; no TCWS; enhanced Luzon/NCR Habagat flooding (NDRRMC SitRep No. 48 PHP 19.65B)",
        1, 1, "2026-08-30", "2026-09-02",
        "PAGASA_Prelim_2026_PILANDOK.pdf (40 kt TS in PAR, NDRRMC SitRep No. 48 PHP 19.654B cluster)",
    ),
    CycloneRecord(
        2026, "Queenie", "2026-09-23", "2026-09-27", "TY",
        "Offshore Philippine Sea well E of Luzon; no landfall, no TCWS",
        0, 0, "", "",
        "PAGASA_Prelim_2026_QUEENIE.pdf",
    ),
    CycloneRecord(
        2026, "Rosal", "2026-10-20", "2026-10-24", "STY",
        "Offshore Luzon Strait; TCWS #2 Extreme N. Luzon (6 provinces) only; NDRRMC 0 casualties/damage",
        0, 0, "", "",
        "PAGASA_Prelim_2026_ROSAL.pdf (NDRRMC SitRep No. 2: no casualties and no ag/infra damage)",
    ),
    CycloneRecord(
        2026, "Samuel", "2026-11-09", "2026-11-09", "TY",
        "Far offshore E of Luzon (9h in PAR); no landfall, no TCWS",
        0, 0, "", "",
        "PAGASA_Prelim_2026_SAMUEL.pdf",
    ),
)

VALID_CATEGORIES = {"TD", "TS", "STS", "TY", "STY"}


def _validate_registry(records: tuple[CycloneRecord, ...]) -> None:
    seen: set[tuple[int, str]] = set()
    for rec in records:
        key = (rec.year, rec.cyclone_name.lower())
        if key in seen:
            raise ValueError(f"Duplicate cyclone entry: {rec.year} {rec.cyclone_name}")
        seen.add(key)

        entry_d = date.fromisoformat(rec.par_entry_date)
        exit_d = date.fromisoformat(rec.par_exit_date)
        if entry_d > exit_d:
            raise ValueError(f"{rec.cyclone_name}: par_entry_date {entry_d} > par_exit_date {exit_d}")
        if rec.peak_category not in VALID_CATEGORIES:
            raise ValueError(f"{rec.cyclone_name}: invalid peak_category {rec.peak_category!r}")
        if rec.luzon_ncr_relevant not in (0, 1):
            raise ValueError(f"{rec.cyclone_name}: invalid luzon_ncr_relevant {rec.luzon_ncr_relevant}")
        if not rec.evidence_source.strip():
            raise ValueError(f"{rec.cyclone_name}: empty evidence_source")

        if rec.luzon_ncr_relevant == 1:
            if rec.intensity_score not in (1, 2, 3):
                raise ValueError(f"{rec.cyclone_name}: relevant storm must have intensity_score in 1..3")
            imp_start = date.fromisoformat(rec.luzon_impact_start_date)
            imp_end = date.fromisoformat(rec.luzon_impact_end_date)
            if imp_start > imp_end:
                raise ValueError(f"{rec.cyclone_name}: impact start {imp_start} > end {imp_end}")
        else:
            if rec.intensity_score != 0:
                raise ValueError(f"{rec.cyclone_name}: non-relevant storm must have intensity_score == 0")
            if rec.luzon_impact_start_date or rec.luzon_impact_end_date:
                raise ValueError(f"{rec.cyclone_name}: non-relevant storm must have empty impact dates")


def fetch_pagasa_prelim_index() -> list[str]:
    """Fetch and cache the live PAGASA preliminary-report HTML page and return PDF URLs."""
    import re

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    resp = requests.get(
        PAGASA_PRELIM_URL,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0"},
        timeout=30,
    )
    resp.raise_for_status()
    (RAW_DIR / "preliminary_report.html").write_text(resp.text, encoding="utf-8", errors="ignore")
    return sorted(set(re.findall(r'https?://[^\s"\'<>]+\.pdf', resp.text, flags=re.IGNORECASE)))


def _compute_window_counts(weekly_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_week = {row["week_start_date"]: row for row in weekly_rows}

    imputed_targets: set[str] = set()
    if DA_RICE_CSV_PATH.exists():
        with DA_RICE_CSV_PATH.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if int(r["rice_daily_imputed_flag"]) == 1 or int(r["rice_ffill_flag"]) == 1:
                    imputed_targets.add(r["week_start_date"])

    def _origin_stats(origins: list[date], exclude_imputed_targets: bool = False) -> dict[str, Any]:
        affected_origins: list[dict[str, Any]] = []
        lag1_origins: list[str] = []
        scored_count = 0
        for orig in origins:
            target_wk = (orig + timedelta(weeks=3)).isoformat()
            if exclude_imputed_targets and target_wk in imputed_targets:
                continue
            scored_count += 1
            lag_weeks = [orig - timedelta(weeks=k) for k in range(1, 5)]
            lag_flags = [int(by_week[wk.isoformat()]["typhoon_luzon_ncr_flag"]) for wk in lag_weeks]
            if lag_flags[0] == 1:
                lag1_origins.append(orig.isoformat())
            if max(lag_flags) == 1:
                storms = []
                max_score = 0
                for k, wk in enumerate(lag_weeks, start=1):
                    row = by_week[wk.isoformat()]
                    if int(row["typhoon_luzon_ncr_flag"]) == 1:
                        max_score = max(max_score, int(row["typhoon_intensity_score"]))
                        storms.append(f"t-{k}({wk.isoformat()}): {row['active_cyclones']}")
                affected_origins.append(
                    {
                        "origin_date": orig.isoformat(),
                        "target_week_date": target_wk,
                        "max_lag_intensity_score": max_score,
                        "lag_hits": storms,
                    }
                )
        return {
            "total_origins": scored_count,
            "lag1_affected_origins": len(lag1_origins),
            "lag1_to_4_affected_origins_n": len(affected_origins),
            "affected_origins": affected_origins,
        }

    train_origins = generate_monday_grid(FIRST_ORIGIN, INITIAL_TRAIN_END_ORIGIN)
    test_origins = generate_monday_grid(TEST_START_ORIGIN, LAST_ORIGIN)
    study_weeks = {d.isoformat() for d in generate_monday_grid(RICE_START, STUDY_END_MONDAY)}

    return {
        "exog_175_storm_weeks": sum(int(r["typhoon_luzon_ncr_flag"]) for r in weekly_rows),
        "rice_study_171_storm_weeks": sum(
            int(r["typhoon_luzon_ncr_flag"]) for r in weekly_rows if r["week_start_date"] in study_weeks
        ),
        "train_initial_104_origins": _origin_stats(train_origins, exclude_imputed_targets=False),
        "test_60_all_origins": _origin_stats(test_origins, exclude_imputed_targets=False),
        "test_59_scored_non_imputed_origins": _origin_stats(test_origins, exclude_imputed_targets=True),
    }


def build_pagasa_datasets() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build cyclone audit CSV, 175-week typhoon feature CSV, and audit JSON."""
    _validate_registry(CYCLONE_REGISTRY)

    grid = generate_monday_grid(EXOG_START, STUDY_END_MONDAY)
    if len(grid) != EXPECTED_EXOG_WEEKS:
        raise RuntimeError(f"Expected {EXPECTED_EXOG_WEEKS} Monday weeks, got {len(grid)}")
    study_end_sunday = STUDY_END_MONDAY + timedelta(days=6)

    weekly_scores: dict[date, list[int]] = defaultdict(list)
    weekly_names: dict[date, list[str]] = defaultdict(list)

    for rec in CYCLONE_REGISTRY:
        if rec.luzon_ncr_relevant != 1:
            continue
        cur = date.fromisoformat(rec.luzon_impact_start_date)
        end = date.fromisoformat(rec.luzon_impact_end_date)
        while cur <= end:
            if EXOG_START <= cur <= study_end_sunday:
                wk = snap_to_w_mon(cur)
                weekly_scores[wk].append(rec.intensity_score)
                if rec.cyclone_name not in weekly_names[wk]:
                    weekly_names[wk].append(rec.cyclone_name)
            cur += timedelta(days=1)

    cyclone_rows = [asdict(rec) for rec in CYCLONE_REGISTRY]
    CYCLONES_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    cyclone_cols = [
        "year",
        "cyclone_name",
        "par_entry_date",
        "par_exit_date",
        "peak_category",
        "landfall_or_impact_region",
        "luzon_ncr_relevant",
        "intensity_score",
        "luzon_impact_start_date",
        "luzon_impact_end_date",
        "evidence_source",
    ]
    with CYCLONES_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cyclone_cols)
        writer.writeheader()
        writer.writerows(cyclone_rows)

    weekly_rows: list[dict[str, Any]] = []
    for wk in grid:
        scores = weekly_scores.get(wk, [])
        names = weekly_names.get(wk, [])
        if scores:
            flag = 1
            max_score = max(scores)
            active_str = "; ".join(names)
        else:
            flag = 0
            max_score = 0
            active_str = ""
        weekly_rows.append(
            {
                "week_start_date": wk.isoformat(),
                "typhoon_luzon_ncr_flag": flag,
                "typhoon_intensity_score": max_score,
                "active_cyclones": active_str,
            }
        )

    weekly_cols = [
        "week_start_date",
        "typhoon_luzon_ncr_flag",
        "typhoon_intensity_score",
        "active_cyclones",
    ]
    with WEEKLY_TYPHOON_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=weekly_cols)
        writer.writeheader()
        writer.writerows(weekly_rows)

    by_year_all = Counter(rec.year for rec in CYCLONE_REGISTRY)
    by_year_rel = Counter(rec.year for rec in CYCLONE_REGISTRY if rec.luzon_ncr_relevant == 1)
    intensity_counts = Counter(rec.intensity_score for rec in CYCLONE_REGISTRY if rec.luzon_ncr_relevant == 1)
    from_rice_start = [
        rec for rec in CYCLONE_REGISTRY if date.fromisoformat(rec.par_exit_date) >= RICE_START
    ]

    audit = {
        "total_par_cyclones_audited": len(CYCLONE_REGISTRY),
        "lead_in_buffer_cyclones": len(CYCLONE_REGISTRY) - len(from_rice_start),
        "par_cyclones_from_2023_08_21": len(from_rice_start),
        "by_year_total": dict(sorted(by_year_all.items())),
        "luzon_ncr_relevant_cyclones": sum(rec.luzon_ncr_relevant for rec in CYCLONE_REGISTRY),
        "by_year_luzon_ncr_relevant": dict(sorted(by_year_rel.items())),
        "relevant_intensity_breakdown": {
            "score_1_TD_TS": intensity_counts.get(1, 0),
            "score_2_STS_TY": intensity_counts.get(2, 0),
            "score_3_STY": intensity_counts.get(3, 0),
        },
        "weekly_grid_rows": len(weekly_rows),
        "window_storm_week_counts": _compute_window_counts(weekly_rows),
        "sources": {
            "pagasa_preliminary_reports": PAGASA_PRELIM_URL,
            "pagasa_artc_2023": PAGASA_ARTC_2023_URL,
        },
    }
    AUDIT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return cyclone_rows, weekly_rows, audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PAGASA PAR cyclone audit and weekly Luzon/NCR shock CSVs.")
    parser.add_argument("--fetch-index", action="store_true", help="Refresh cached PAGASA preliminary-report HTML.")
    args = parser.parse_args()

    if args.fetch_index:
        urls = fetch_pagasa_prelim_index()
        print(f"Fetched PAGASA preliminary report index ({len(urls)} PDFs linked).")

    cyclone_rows, weekly_rows, audit = build_pagasa_datasets()
    test_59 = audit["window_storm_week_counts"]["test_59_scored_non_imputed_origins"]
    print(
        f"Audited {len(cyclone_rows)} PAR cyclones ({audit['par_cyclones_from_2023_08_21']} from 2023-08-21; "
        f"{audit['luzon_ncr_relevant_cyclones']} Luzon/NCR-relevant). "
        f"Wrote {len(weekly_rows)} weekly rows "
        f"({audit['window_storm_week_counts']['exog_175_storm_weeks']} storm-weeks; "
        f"test_59 lag1..4 affected origins n={test_59['lag1_to_4_affected_origins_n']})."
    )


if __name__ == "__main__":
    main()
