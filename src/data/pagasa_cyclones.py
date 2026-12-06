"""Phase 1 (Owner: Lester) — PAGASA PAR cyclone audit and weekly Luzon/NCR shock table.

Contract:
- Audit all PAR tropical cyclones from 2023-07-24 to 2026-11-23 (including the 65 PAR
  cyclones from 2023-08-21 onward).
- Set typhoon_luzon_ncr_flag=1 ONLY for direct Luzon/NCR landfall (Regions I-V, CAR, NCR)
  or TCWS No. 2+ in NCR/Central Luzon or documented Luzon highway/agricultural Habagat flooding.
- Keep typhoon_intensity_score (0=none, 1=TD/TS, 2=STS/TY, 3=STY at Luzon landfall/closest
  approach) separate from the flag and map only actual Luzon impact dates onto W-MON.
- Outputs:
  * data/processed/pagasa_cyclones_2023_2026.csv
  * data/processed/weekly_typhoon_features.csv (175 rows: week_start_date,
    typhoon_luzon_ncr_flag, typhoon_intensity_score, active_cyclones)
"""
