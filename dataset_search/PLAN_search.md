# Search for a field dataset on which the readout-aware rule should ask for entanglement
Written 2026-12-31, before any outcome column of the candidate below was read.

## Why
On the river test and in most earlier field data the readout-aware rule answered K=1 (no entanglement). A test in which it should answer 2 or more is missing.
This is a deliberate search for data with a strong interaction, so a pass says that the rule works where interactions exist. It says nothing about how common such data are.

## Candidate 1: leaf gas exchange (Lin et al. 2015, figshare 1304289, md5 5f7134e1d97d1aadab36afdf43e3f1ac)
Outcome: stomatal conductance in its published unit (mol m-2 s-1), no transformation. A log would turn a product into a sum; this is fixed now and will be stated.
Inputs: photosynthesis, vapour pressure deficit, CO2 at the leaf surface, light, leaf temperature, moisture index of the site. One time step. Transpiration is not used, because conductance is computed from it.
Why an interaction is expected: published models have conductance close to photosynthesis / (CO2 x root of the deficit). Photosynthesis is measured on the same leaf at the same moment, as in those models, so this is not a forecast.
Split: sites nearer than 100 km form one place; places with 20 or more complete rows are divided in half by a fixed seed within climate zones, without the outcome (split7.py). The outcome of the unseen half is not written out, summarised or plotted.

## A candidate is accepted if, on training places only,
1. the ridge model cuts the error of a constant by at least 5% on held-out training places (the entry check of all field tests), and
2. the readout-aware rule (rule3.py, unchanged, 20 repeats, 1,600 rows or all there are) with the linear readout names K of 2 or more.
The input rule and the rule with the temporal network are reported too, without a condition.
If candidate 1 fails, soil respiration (COSORE) is looked at next. Every candidate screened is reported, also those that fail. An accepted dataset gets its own full test plan, stamped before the unseen outcomes are read.
