# Supplement settings, fixed before running (2026-12-26). Descriptive: no new pass rule, no retraining, no new choice of K.
**A. Limited shots and measurement noise.** The trained gates of experiment 3 (same weights, same chosen tuning trial, same unseen rows) are scored again with a finite number of measurements.
- One circuit per date of a row. All qubits are read in the same run, so outputs inside a block keep their joint errors.
- Shots: 100, 1,000, 10,000. Chance of reading a qubit wrongly (both ways, each qubit on its own): 0, .02, .05. All 9 combinations, no error correction.
- Models: K = 1, 2, 3, 6 and input mixing without entanglement; TCN and linear layer; 400 and 1,600 rows. Wheat, SAPFLUXNET, barley, maize.
- Reported: (a) picked K / K=6 as in the main comparison, same weighting and intervals; (b) error with noise / exact error, for each K; (c) picked K against no gate.
- Not covered: errors of the gates themselves. K=1 has no two-qubit gate, K=2 has 6, K=3 and K=6 have 12 each, so such errors would not treat them equally.
**B. Distance of each unseen group from training.** Inputs only.
- Energy distance between a group and the pooled training groups (each training group weighted equally), all inputs and dates, standardised on training. Divided by the median distance of one training group from the other training groups: 1 = as far as a typical training group.
- Reported beside the error and the ratio picked K / K=6; Spearman rank correlation with a bootstrap interval over groups.
