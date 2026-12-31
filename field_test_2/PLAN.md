# Fresh test of the shift hypothesis on new field data. Written 2026-12-28, before any outcome of these data was analysed.
Written 2026-12-28. One test, one look at the unseen places.

## Hypothesis (wording of 26 December 2026, made after experiments 1 to 3; this is its first test on data it was not made from)
A range K picked from training data keeps its advantage over full entanglement (K=6) under data shift, even if the exact best range moves.

## What was known when this was written
- Carbon uptake: on 24 December 82 towers were opened to ask how many inputs must be combined. On 58 of them, trees with two inputs beat one (+0.050 R2 [0.024, 0.077]) and three did not beat two. So K=2 is my guess here. Those 82 are the training side. No outcome of any other tower was looked at, only how many usable days each has.
- Fertiliser trials: only column names, treatments, counts and the first three rows of each sheet were seen. The trials are published (Wortmann et al. 2018; Maman et al. 2017; Serme et al. 2018); no result in those papers was used. Guess: K=2 (nitrogen gain depends on phosphorus and on how fertile the field is).

## Data
| | Fertiliser trials, Africa (crop) | Plant carbon uptake, flux towers (field, mostly not crop) |
|---|---|---|
| Source | Zenodo 4958653 (maize, 5 countries), 4950653 (sorghum), 4970193 (millet), all CC0 | FluxDataKit v3.4.2, Zenodo 14808331, CC BY |
| Outcome | gain in grain yield over the unfertilised plots of the same field, t/ha, one row per plot | daily gross primary production |
| Inputs | N, P and K rates; unfertilised yield of the field. Qubits: N, P, unfertilised yield, N, P, K (fixed now from agronomy; pairs N-P, unfertilised yield-N, P-K; triples N-P-unfertilised yield and N-P-K) | light, share of light absorbed, temperature, dryness of air, CO2, mean rain of 30 days; that day and the 7 before. Qubit order from the training towers, as in experiment 2 |
| Training | 21 places, 2,430 plots | 82 opened towers (those with >= 100 usable days; up to 700 days each) |
| Unseen | 20 other places, 2,480 plots, drawn at random within each region | 201 towers in 141 places never opened, all more than 50 km from any training tower; >= 100 usable days, 300 drawn |
Roles: fert_places.csv, flux_sites.csv (drawn with a fixed seed from places only). Nearby sites share a place and a place is never on both sides. A field needs two unfertilised plots; these plots are not rows. Left out: plots with manure or extra nutrients beyond the regime shared by the whole trial. Six crop towers are among the unseen ones.
**Screened and not used, before any outcome was opened:** HoliSoils soil respiration (Zenodo 17519671: 19 forest sites, too few to split); micronutrient omission trials (24712454: almost no rates); nutrient diagnosis (5015638: response ratios only); OFRA functions (4383403: fitted curves, not plots); California wheat, Tennessee cotton, crop water use, leaf photosynthesis (failed the 24 December screen); Dryad crop collection djh9w0w4m (needs a login); Nebraska maize NPKS (4945938: one state); CocoaSoils (17484584, 24137822: few rates). Carob collection: host not reachable from here.

## Models
As in experiment 3 (same circuit, same networks, same tuning, 2,000 steps, 64 rows a step, 20 repeats), K = 2, 3, 6 and, for K=1, the gate **1b** of entanglement_and_gate_size: no entanglement, same number of independent directions as the others (67 with a linear layer). The old, smaller K=1 gate is reported beside it. Controls: input mixing without entanglement, small classical gate, classical products up to K, no gate, plain network. TCN decides, linear layer beside it. The fertiliser data have one time step.
Rows: 400 and 1,600 (fertiliser: 400 and all that remain, at most 1,600), averaged. 20% of training-side rows are set aside for the shift check. Validation: a fifth of the training places, drawn afresh in each repeat.

## Steps and rules
1. **Pick K** on training places only: experiment 3's rule and code (pick3.py), run on each of 20 repeats at 1,600 rows; most frequent pick, ties to the smaller.
2. **Entry check**, training places only: the picked ridge must cut a constant guess's error by at least 5% on held-out training places. A dataset that fails is still run and reported but does not decide.
3. Save picks and entry check. Train. Hash weights and scoring code. Open the unseen places once.
4. **Main test:** log(error of picked K / error of K=6) per unseen place, averaged over repeats and both sizes (towers first within a place); the mean of each dataset that passed the entry check counts equally; 95% interval from 10,000 bootstrap draws of whole places within each dataset. If the pick is 1, 1b is used.
   - **Confirmed** if the upper end is below 1. A dataset is named as confirming only if its own interval is also below 1.
   - **Not confirmed** otherwise; **contradicted** if the lower end is above 1.
5. **Is a middle range useful?** For each dataset whose pick is 2 or 3: supported only if picked K beats both K=6 and 1b, each with its own 95% interval below 1. This is a second question and does not change the answer to 4.
6. **Does the best range move?** Best K on set-aside rows of training places against best K on unseen places, chosen on half of the repeats, compared on the other half, then swapped. Reported with the extra error of the familiar choice. Also the picked K / K=6 ratio on set-aside rows beside the unseen one. No pass rule: the hypothesis allows the range to move.
Reported in any case: every K, control, network and size; per-place results; carbon uptake without places within 50 km of a SAPFLUXNET site, and crop towers alone; fertiliser by region; main result if the entry check is ignored. No second version of the test, whatever comes out.

## Limits known now
- With 20 unseen fertiliser places only a gap of about 8% or more is likely to be found there.
- Carbon uptake is not crop data. Its training towers were already used to look at interaction order, so K=2 there is not a surprise; the unseen towers are clean.
- Fertiliser inputs are few and N and P sit on two qubits each. The unfertilised yield is measured in the new place, so this is "a new place where the unfertilised yield is known". Gain and unfertilised yield share measurement error.
- Classical models may do better again. No quantum advantage is claimed.
