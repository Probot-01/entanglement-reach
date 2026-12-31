# Part 2, experiment 2 (WOFOST crop model). Written 2026-12-25 before any gate was trained on these data.
Follows FROZEN_plan_2026-12-24.md; the claim is unchanged (2026-12-25 08:16 UTC). Points marked (*) spell out what the frozen plan left open.

**Data.** WOFOST 8.1 through PCSE 6.1.1, maize variety Grain_maize_204. Daily weather 2003-2023 and soil water capacity from CY-Bench maize, up to 40 random regions per country, 80 for the US, Brazil left out because of file size (*): 990 regions, 41 countries. No yield record is used. Eight samples per region: random year 2003-2022, nitrogen 20-220 kg/ha, sowing -20..+20 days from the local calendar.
**Six inputs:** rain, mean temperature and mean radiation over the 120 days after sowing, soil water capacity, nitrogen, sowing shift. Z-scored on training data. **Target:** share of yield lost against unlimited water and nitrogen, z-scored on training data. Samples with unlimited yield under 1 t/ha are dropped (*). Wind assumed 2 m/s; 1 and 4 m/s run on 600 samples as a check.
**Groups:** thirds of regional mean rain x temperature x soil water capacity = 27 groups. Nine folds: each leaves out one whole rain x temperature climate (3 groups), so every group is tested once by models that never saw its climate (*).
**Training:** 400 and 1,600 samples from the training groups plus a quarter for validation, taken from other regions of the training groups. 10 repeats per fold (new draw and start). Same draws for every gate.

**Measuring k.** Sobol shares by number of inputs on a full factorial (3 levels per input, ranges as in step2/wofost.py), one region and year per group.
**Rule for K,** per fold and repeat, training data only: ridge on products of up to 1, 2, 3 inputs, 5-fold cross-validation with whole regions kept together; smallest order within one standard error of the best; K = that order.
**Blocks:** one input order per fold and repeat, used by every gate: the order whose pairs and triples hold most of the pair-interaction strength found by the training-data ridge.

**Models and tuning:** as in ../simulated_targets (gate + linear layer; K = 1, 2, 3, 6; mixing, tanh network, classical products up to K inputs, no gate, plain network; 3 trials each, 2,000 steps, best validation checkpoint).

**Main comparison (one, as frozen).** Gate with the rule's K against K=6. Statistic: log(MSE ratio) in a left-out group, averaged over repeats and both sample sizes; mean over the 27 groups; 95% bootstrap interval resampling groups.
**Pass:** (a) interval below 0, and (b) no clear loss against the best single K, meaning the interval of rule minus best single K (lowest mean) is not entirely above 0.
Also reported: each sample size alone, resampling the 9 climates, plain MSE differences, all controls, validation pick, share of repeats where each K is picked, wind check.
**Known limits:** inputs are correlated in real weather, so the theorem does not apply directly. Six season totals do not fix the yield, so part of the error cannot be removed by any gate and ratios are pulled towards 1.
