# Part 2, experiment 6B: fresh test on river flow in Brazil
Written 2026-12-30, before the unseen rivers were opened and before any range was picked or any circuit trained on these data. Hashes in LOCK_B_plan.txt.

## Why
A mock review asked for the readout-aware rule to be tested on groups that have never been opened. The rule was developed on datasets that were already open, so only this test can count for or against it.

## What was known
Nothing about interaction order in these data. Read so far: the lists of rivers (place, basin, size, regulation), and the training rivers' files to build the table (row counts, mean and spread of the outcome). The files of the unseen rivers sit in the same downloaded archives; no outcome of theirs has been read.

## Data
CAMELS-BR 1.2 (Zenodo 15025488, CC BY 4.0). Outcome: log(daily streamflow in mm + 0.1), days that passed the agency's quality check, 1990 to 2020. Inputs on that day and the 7 before: rain (MSWEP), mean rain of 30 and of 365 days, potential evaporation (GLEAM), temperature (ERA5-Land), root-zone soil moisture (GLEAM). Rivers of at most 20,000 km2 and at most 10% regulated flow. A place is a sub-basin of the national water agency (first two digits of the gauge number); places were split by a fixed seed within each of the large basins from the lists alone. Training: 285 rivers with at least 365 usable days in 32 places, at most 300 days each. Unseen: up to 335 rivers in 30 places, at most 200 days each. Neighbouring places can share a large basin.

## Two rules for the range (training places only, 20 draws of 1,600 rows, most frequent answer, ties to the smaller)
- **Input rule** (the paper's rule, unchanged): ridge regression with products of up to 1, 2, 3 inputs, whole places held out, one-standard-error rule.
- **Readout-aware rule** (rule3.py): for each of five folds of places, train the gate without entanglement (K=1) together with its readout on the other four; fit ridge regressions with products of up to 1, 2, 3 inputs to the errors it leaves on those four; ask on the fold left out whether they lower its error. "No correction" counts as order 1. One-standard-error rule. Run once with the linear readout and once with the temporal network, so it can give two different ranges.
  A first version trained the correction on out-of-fold errors, which let the held-out fold into the K=1 models; it was replaced on the open data before this plan. Votes of both versions on the open data are kept in rule/ and rule_leaky_first_version/. On the open data at the time of writing the corrected rule named (votes for 1, 2, 3): carbon uptake 2, 15, 3 with the linear readout and 16, 3, 1 with the network; fertilizer, linear, 11, 8, 1.
- Also recorded: the input rule with random folds. Order of the inputs on the qubits: the input rule's code, as before.

## Models
Exactly as in the field tests: 20 repeats, 400 and 1,600 rows, three learning rates, 2,000 steps, 64 rows a step; linear readout and temporal network. Gates: K = 1 (plain), 1b (equal size), 2, 3, 6, open chains 3c and 6c; controls: input mixing, classical gate, classical products, no gate, plain network.

## Entry check
The ridge model must cut the error of a constant by at least 5% on held-out training places. If it fails, everything is still run and reported, but no test below counts.

## Tests (unseen places, opened once)
Error ratios as in the paper: log ratio averaged over repeats and both sizes, rivers first within a place, then over places; 10,000 bootstrap draws of places.
- **T1, the paper's claim, third field test:** input rule's range / K=6, temporal network. Met if the 95% interval lies below 1. If the pick is 1, gate 1b is used, as in the second field test.
- **T2, readout-aware rule:** its range for each readout / K=6 of the same readout, the two log ratios averaged. Met if the interval lies below 1. If a pick is 1, 1b is used.
T1 and T2 are corrected for each other by Holm's method (two-sided bootstrap p values).
- **T3, what the theory predicts:** the gain from K=2 over the plain K=1 gate is larger with the linear readout than with the temporal network. Met if the 95% interval of log(K2/K1, linear) - log(K2/K1, network) lies below 0. Only a test of the theory if the input rule names 2 or more; otherwise reported without a verdict.
- **T4, is choosing worth it?** readout-aware range / always K=1 (plain), the two readouts averaged. If both picks are 1 it is exactly 1 and says that entanglement was not needed. No pass rule.
Both kinds of interval are reported for every test (places alone; places and training repeats together). The verdict uses places alone, as in the earlier field tests; if the second interval includes 1 this is said beside the verdict.
Reported in any case: every gate, control, readout and size; variance explained; error of the ranges named by grouped and by random folds; chains against rings; error of the ridge model that picks the range. No second version of the test, whatever comes out.

## Limits known now
Not crop data. Thirty places can show gaps of roughly 6 to 8% or more. The plan is hashed, and the hash is sent to a public timestamp service if one can be reached; it was not registered with a journal.
