# Part 2, experiment 3 (real data): design, version 2. Written 2026-12-25, corrected the same day. NOT RUN: waits for the decision to run.
Version 1 is kept as PLAN_v1.md; every change is listed at the end.
Follows the frozen plan (24 Dec) and keeps its claim (25 Dec). (*) marks what the frozen plan left open and this file settles. So far only file lists, site descriptions and label counts were read; no reserved measurement was opened and no wheat label was scored.

## Question
On real groups never seen in training, does the gate whose entangling range K was picked from training data make less error than the fully entangled gate (K=6)?

## Data
| | CY-Bench wheat (MAIN) | SAPFLUXNET (MAIN) | US maize trials (support) | Barley germination (support) |
|---|---|---|---|---|
| Target | 1 if yield is more than 15% below the region's previous 5-year mean | daily sap flow, share of the plant's own 95th percentile, mean over plants | 1 if yield is low for its own hybrid (y_adj) | share of seeds germinated |
| Six inputs (*) | NDVI, fPAR, temperature, soil moisture, rain, radiation, each minus its own previous 5-year mean | air temperature, dryness of air, light, wind, rain of the last 30 days, day length | NDVI, NDRE, GNDVI, NIR (each minus site median), days since planting, nitrogen rate | three, each carried by two qubits: temperature, drought level, time (order T, D, t, T, D, t) |
| Steps in time | 8 parts of the season | today and the 7 days before | 6 satellite dates | none |
| Training groups | US, AR, IN, DE, FR, IT, HU | the 16 pilot sites (10 list all six inputs, 9 were usable) + 26 reserved sites | two of three sound sites | all but one temperature or drought level |
| Unseen groups | 16 other countries: BR, ES, AU, EL, RO, LT, PT, CZ, FI, BE, DK, EE, NL, CN, PL, LV (*) | 49 reserved sites in 41 places (sapfluxnet_sites.csv), fewer if records are too short | the third site, in turn; Lincoln apart | each of 6 temperatures and 6 drought levels, in turn |
| Status | no model has touched wheat labels; only their counts are known | test sites unopened | seen in pilots | outcomes seen in the pilot; this harder split was not |
A wheat country needs >= 30 usable region-seasons (Croatia and Bulgaria have fewer and are left out). This count is checked from inputs and label counts, before scoring; countries that fall below it are listed. Squared error does not need both classes, so countries with few stressed seasons stay in; AUC is shown only with >= 10 stressed and >= 10 healthy.
**No near neighbours (new).** Sites within 50 km form one place, and a place is never on both sides. A place holding a pilot site goes to training; any other place holding a first-draw test site goes to testing whole. The nearest training and test sites are now 56 km apart (sapsplit.py). Places, not sites, are resampled in the interval.
**Wheat neighbours (new).** Rows are drawn equally from each training country. Seven test countries share no land border with a training country (AU, EL, LT, PT, FI, EE, LV); their average is reported beside the full one.
Rows per unseen group: at most 3,000 (wheat), 300 days (SAPFLUXNET). A site needs >= 60 days with all inputs. Light = shortwave radiation, or PPFD / 2.1 where only that exists; dryness from humidity and temperature where not given.
Wheat is split once instead of in turns (*): with turns, a country's labels would train other folds before K is saved. Cost: 16 unseen countries instead of all of them in turn.

## Models
Gate on each date's six inputs (same weights at every date), scale and shift, starting as no change; then the network. Circuit, K = 1, 2, 3, 6, and controls exactly as in experiments 1 and 2 (input mixing without entanglement, small classical gate, classical products up to K, no gate, plain network).
Behind the gate: past-only TCN of Part 1, 24 channels (MAIN, as frozen), and a linear layer (reported beside it; the theory covers only this one).
All trained on squared error, also for the 0/1 targets (*), so error means the same everywhere (Brier score for 0/1) and matches the theory. AUC also shown.
Training size 400 and 1,600 rows, results averaged (as in experiment 2); 5,000 or all rows shown beside. Maize has only about 490 to 730 training rows, so it uses 400 and all rows (corrected). Barley has 30 training settings per turn, so rows are drawn evenly over settings; it has no time steps, so the TCN sees one step. 20 repeats: same rows and starts for every model. Validation: whole training groups held back (2 countries drawn afresh in each repeat; a fifth of the places; a fifth of the settings; a quarter of each maize site). 3 tuning trials each, 2,000 steps, best validation checkpoint.

## Picking K (training groups only)
Ridge on products of up to 1, 2 or 3 of a date's inputs, summed over dates; 5-fold cross-validation with whole groups kept together. Take the smallest order whose loss is within one standard error of the best, with the standard error taken over groups on the paired difference (*). K = that order. One K per dataset (for barley, one per turn, from that turn's training levels only).
Fixed now, missing in version 1: the rule is run on the training rows of each of the 20 repeats at 1,600 rows (all rows for maize), and the most frequent pick is saved; a tie goes to the smaller one. Groups are first-level regions for wheat (seven countries are too few for a standard error), places for SAPFLUXNET, plots' field blocks for maize and temperature-drought settings for barley. Which inputs share a block is decided from the same ridge, as in experiment 2.
Check on data already opened: the group-wise rule names the right order in 120 of 120 simulated cases of experiment 1, and picks 2 in 24 of 27 fits of experiment 2 (rulecheck.py).
Predicted earlier: wheat 1, SAPFLUXNET 2, maize 2, barley 3. The picks may differ; the rule decides.

## Can the dataset answer the question? (new, decided on training groups only, before any unseen group is opened)
A dataset takes part in the main comparison only if something can be learned across its groups: with whole training groups held out (countries for wheat, places for SAPFLUXNET), the picked ridge must cut the squared error of a constant guess by at least 5%, averaged over the 20 repeats. Otherwise all models are near the constant guess and the comparison says nothing about K.
Why: on the opened CY-Bench maize countries the same ridge typically cut the error by 3% or less (median over 24 country-by-repeat scores; maizecheck.py). Wheat may fail this check. A dataset that fails is still run and reported in full, marked "no usable signal", and does not decide. If one main dataset fails, the other decides alone; if both fail, experiment 3 reports that it could not test the claim.

## Main comparison (one)
log(error with picked K / error with K=6) in each unseen group, averaged over repeats and the two sizes. SAPFLUXNET sites are first averaged within a place. Mean over groups inside each main dataset, then the datasets that passed the signal check count equally (*). 95% interval: 10,000 bootstrap draws of whole countries or places inside each dataset.
**Pass:** interval below 0. Holm correction with the main comparisons of experiments 1 and 2.
**Wording:** a pass is claimed for a dataset by name only if its own 95% interval is also below 0. The rule itself is called useful only if the picked K also does no worse than always using K=2.
**If not passed:** report "no clear difference" with the interval. No second version of the test.
**What it can detect:** with the spread between groups seen in experiment 2, about a 6 to 8% cut in error (8 times in 10), depending on whether both datasets pass the signal check. A smaller gain would probably be missed.

## Second planned check: does the shift change the best K? (was "reported without a claim")
The frozen claim says the best K stays the same under shift, so it needs a rule of its own. In each dataset with usable signal, take the K that is best on unseen rows of the training groups, and the K that is best on the unseen groups in half of the repeats. Compare both on the other half of the repeats, then swap halves. Supported if the upper end of the 95% interval (whole groups) of the extra error is below 5%. Otherwise "not shown". The rows of the training groups used for this are set aside before training.

## Barley's own planned check (new)
Barley has three inputs. Each now sits on two qubits, so K = 1, 2, 3 and 6 all exist: blocks of 2 hold the three pairs, blocks of 3 hold all three inputs, 6 is full entanglement. A numerical check of the untrained circuit confirms it: K=2 combines each pair and never all three, K=3 and K=6 combine all three (barley.py). Planned comparison: picked K against K=6, and against K=2 (dropped in a turn where the pick is 2). Unit: the 12 left-out levels, which overlap, so the interval is approximate. It supports the claim but does not decide, because its outcomes were seen when it was chosen and it is one lab study. The coldest, warmest, driest and wettest levels ask for extrapolation and are shown apart.

## Also reported, without a claim
1. Which K wins in each unseen group.
2. Each dataset, size and network alone; every K; all controls; K picked by ordinary validation, always 1, always 6.
3. With and without the seven border-free wheat countries, and the main result if the signal check is ignored.
4. Maize: same comparison as the main one; three sites are too few for an interval over sites.
5. How far each unseen group lies from training, from inputs only. The proof check showed the theorem's limit cannot be certified for trained circuits, so the rule makes no promise here.
6. Supplement: trained gates re-scored with limited shots and measurement noise.

## Order of work
1. Write the code; dry run on data already opened (pilot sites, CY-Bench maize).
2. Open the training groups, pick K for all four datasets, run the signal check, save both with a date and file hashes, and post them.
3. Train everything. Predictions code fixed and hashed.
4. Open the unseen groups once and score. If a bug is found later, fix it and report both versions.

## Limits to state in the paper
- Wheat and maize share countries, years and weather, and Part 1 already used those maize seasons. Wheat labels are new, the setting is not.
- Sap flow is scaled by each plant's own high value, so the test is about the pattern, not the amount.
- Wheat labels are regional; many countries have fewer than 30 stressed seasons, Latvia only 5.
- On opened maize the rule often picked 2, not the 1 predicted for wheat, so that prediction may fail.
- Barley's inputs are carried twice, which differs from the other datasets.
- Inputs are correlated (NDVI and fPAR strongly), so the theorem does not apply directly.
- A TCN can combine inputs by itself, so gaps between K may shrink.
- Experiments 1 and 2 showed classical gates as good or better. No quantum gain is claimed.

## Changes from version 1 (made before any test)
Errors corrected: 11 of the 50 SAPFLUXNET test sites lay within 50 km of a training site, two of them within 1 km; maize cannot supply 1,600 rows; how the 20 repeats lead to one saved K was not stated; barley was wrongly said to allow no K=6 comparison.
Improvements: signal check before the unseen groups open; own rule for the shift half of the claim; regions instead of seven countries in the wheat K rule; places resampled instead of sites; wording rules for what a pass may claim.
Tried and rejected: predicting the size of the yield drop instead of yes/no. On opened maize it was no easier to predict in unseen countries.
