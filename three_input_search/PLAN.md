# Open data slot: is there a real dataset that needs 3+ inputs? Written 2026-12-24 before opening any candidate.
Candidates, in this order, all reported whatever they show:
1. Daily plant carbon uptake (GPP) at flux-tower sites, FluxDataKit v3.4.2 (Zenodo 14808331, CC BY). Six inputs: light, share of light absorbed (fAPAR), temperature, air dryness (VPD), CO2, recent rain. Reason: uptake is roughly a product of these.
2. Leaf photosynthesis curves (Zenodo 15179558 and 5130624, CC BY). Inputs: CO2 inside the leaf, light, leaf temperature and others present.
3. Airfoil self-noise wind-tunnel data, only if 1 and 2 fail.
Test: boosted trees whose branches may use 1, 2, 3 or all inputs, groups left out whole (10 folds), R2 on the raw outcome.
**Passes if** 3 inputs beat 2 with the 95% interval (whole groups resampled) above 0 AND by at least 0.01 R2.
Also reported: the same on the log of the outcome. If the log needs only 1 input, a reviewer can say the interaction is only a matter of scale.
Only 60 flux sites, drawn at random before looking at the outcome, are used here. The rest stay untouched for the final test.

## Results so far (same day; results_order.txt)
| data | groups | 3 inputs minus 2, R2 | passes? |
|---|---|---|---|
| Plant carbon uptake, 58 flux sites, raw | 58 | -0.006 [-0.020, +0.006] | no |
| same, log | 58 | -0.005 [-0.013, +0.002] | no |
| Leaf photosynthesis, 49 species | 49 | -0.013 [-0.034, +0.004] | no |
| Leaf photosynthesis, one eucalypt, 40 plants | 40 | -0.004 [-0.007, -0.001] | no |
Both biological candidates need two inputs at most. Candidate 3 (airfoil) is next; its host is blocked.

## Candidate 3, set before the file was opened
Airfoil self-noise (UCI 291, NASA wind tunnel). Inputs: frequency, angle of attack, chord, air speed, displacement thickness. Outcome: sound level in dB. Group = one test setup (same angle, chord, speed), left out whole. Same trees and pass rule. Second look, reported beside it: at least 10 rows per leaf instead of 40, because the file has only about 1,500 rows. The first setting decides.

## Result, candidate 3: PASSES
3 inputs minus 2: +0.044 [+0.025, +0.064] R2 (0.846 vs 0.802), 106 setups; all 5 minus 3: +0.017 [+0.007, +0.029]. Same with 10 rows per leaf (+0.048). Check without thickness, added afterwards: see results_order.txt.
Limits: not a crop dataset; one wind tunnel; the left-out setups share angles, chords and speeds with the training ones, so this is a mild shift. A left-out chord or speed is a harder shift and has NOT been looked at: keep it for the final test.

## Round 2, crops only (24 Dec 07:18 UTC). Written before opening any outcome.
Same trees, whole groups left out, same rule: 3 inputs beat 2 by >= 0.01 R2. Five candidates, so the interval used is 99% instead of 95% (0.05 / 5), and it must be above 0. All five are reported.
1. Barley germination under heat and drought (wild barley, Hordeum spontaneum, the ancestor of the crop; Mesgaran et al. 2017, R package drcSeedGerm): share germinated from temperature, water potential, time. Group = one temperature x water setting (36), all dishes and days left out together. 10 rows per leaf (few distinct settings).
2. Crop water use: daily latent heat at cropland flux towers (FluxDataKit). Inputs: light, light absorbed, temperature, dryness of air, wind, recent rain. Group = tower.
3. Crop carbon uptake at the same towers, same inputs.
4. California wheat trials, 35 years (Zenodo 5120233): yield from water applied, nitrogen, degree-days, soil temperature. Group = location-year.
5. Tennessee cotton, 29 years (Zenodo 4959654): yield relative to the year's mean, from tillage, cover crop, nitrogen rate. Group = year.
Dropped before opening outcomes: potato late blight trials (treatments are only code numbers), saline maize water use (24977171: only notebooks, no data file), OFRA (only fitted curves), tomato CO2 x light (means only).

### Result of round 2 (results_crops.txt; 99% intervals)
| data | groups | 3 minus 2 inputs, R2 | passes? |
|---|---|---|---|
| Barley germination, heat x drought x time | 36 | +0.033 [+0.009, +0.057] | YES |
| Crop water use | 25 towers | +0.010 [-0.001, +0.023] | no |
| Crop carbon uptake | 25 towers | -0.007 [-0.019, +0.006] | no |
| California wheat yield | 165 | -0.048 [-0.166, +0.054] | no |
| Tennessee cotton yield | 32 years | +0.004 [0.000, +0.008] | no |
Barley stability, 4 more random splits: +0.026 to +0.046; 3 of 4 clear of zero. On the logit scale: +0.008 to +0.024, never clear of zero, so part of the three-way effect comes from measuring germination as a share between 0 and 1. Say this in the paper.
Limits: wild barley, one lab study, 36 settings. Leaving out a whole temperature or a whole water level has NOT been looked at; keep it for experiment 3.
