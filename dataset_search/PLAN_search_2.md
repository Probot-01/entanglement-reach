# Candidate 2: soil respiration (COSORE, CC BY 4.0)
Written 2026-12-31 after candidate 1 failed and before any soil respiration value was read. Criteria as in PLAN_search.md, unchanged.
Candidate 1 result (training places): entry check passed (error cut by 40%), input rule K=1 (14, 6, 0), readout-aware rule with the linear readout K=1 (11, 6, 3). Not accepted.
Outcome: daily mean soil CO2 flux divided by the site's 95th percentile (as for sap flow). Untreated chambers only. Why an interaction is expected: warmth raises respiration only where the soil is moist.
Inputs, today and the 7 days before: soil temperature, soil moisture relative to the site's 95th percentile, their 30-day means, day length, mean soil temperature of the site. Sensors nearest 5 cm depth.
Split: sites nearer than 100 km form one place; places are paired by mean soil temperature and one of each pair is drawn for training by a fixed seed (soil7.py). The outcome of the unseen half is not written out.
Known limit: few places, so a full test would have little power.
