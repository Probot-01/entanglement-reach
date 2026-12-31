# What "harvest_year" means in the CY-Bench wheat files, fixed before any unseen yield was read (2026-12-25)
| Countries | Meaning of year Y | Source | Action |
|---|---|---|---|
| India | season Y to Y+1, cut in spring Y+1 | ICRISAT: "1966 relates to 1966-67" | moved to Y+1 |
| Argentina | season Y-1/Y; most regions cut by December Y-1 | dates in the yield file | Y-1 where the season ends in September or later |
| Australia | financial year ending June Y, crop cut around December Y-1 | raw column "Year" renamed harvest_year (CY-Bench script crop_statistics_AU/data_preparation.py); the ABARES year is the year the financial year ends (documented by a user of the same file, github.com/ben-gy/au-farms; ABARES pages use the 1990-91 form but do not spell it out) | same rule as Argentina |
| Brazil | calendar year; wheat is cut August to December of the same year | IBGE municipal survey, yearly table 1612 | none |
| China | "assumed to be harvest period and not planting" | CY-Bench script crop_statistics_CN | none |
| EU countries, US | calendar year of harvest | Eurostat/JRC and USDA practice | none |
