# Raw Data Sources (Gitignored)

Raw downloaded PDFs, Excel workbooks, and temporary scrapes belong in this folder locally (or in the team's shared Google Drive) and are excluded from Git via `.gitignore`.

## Official Data Links (Per Tab 5 Spec)

1. **DA Bantay Presyo (Target — Local Well-Milled Rice):**
   - https://www.da.gov.ph/price-monitoring/
   - Backup/cross-validation: PSA OpenSTAT NCR retail well-milled rice prices.
2. **DOE NCR Retail Pump Prices (Regular Diesel):**
   - https://doe.gov.ph/data-and-prices/liquid-fuels/retail-pump-prices/ncr-pump-prices
3. **PAGASA Tropical Cyclones (Supply Disruption Shocks):**
   - https://bagong.pagasa.dost.gov.ph/tropical-cyclone/publications/preliminary-report
   - https://www.pagasa.dost.gov.ph/climate/tropical-cyclone-associated-rainfall
4. **Daily PHP/USD Reference Exchange Rate (BIS `WS_XRU` / BSP):**
   - Primary automated official feed: https://stats.bis.org/api/v2/data/dataflow/BIS/WS_XRU/1.0/D.PH.PHP.A (Bank for International Settlements daily PHP/USD reference series; used because `bsp.gov.ph` returns HTTP 403 Akamai WAF blocks to automated HTTP clients, with identical currency parity)
   - Reference portal: https://www.bsp.gov.ph/ (Statistics -> Exchange Rates -> Daily Peso per US Dollar)
5. **World Bank Commodity Markets ("Pink Sheet" Monthly Prices XLS):**
   - https://www.worldbank.org/en/research/commodity-markets
