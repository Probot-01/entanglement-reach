# Three gaps from the independent review of the paper. Written 2026-12-28 before any run below.
Written 2026-12-28. This file covers 1 to 3. All data here were already opened, so everything is post hoc and descriptive; it does not change any earlier pass or fail.

## 1. How much entanglement does each range have?
- Meyer-Wallach Q = 2(1 - mean over qubits of the purity of one qubit), on the six-qubit state just before measurement, averaged over input rows and parameter draws. 0 = no entanglement, 1 = every qubit maximally entangled with the rest. K=1 and input mixing are 0 by construction.
- Q cannot tell three separate pairs from one six-qubit block: both can reach 1. So Scott's extension Q_m is given too: the same for all groups of m = 2 and 3 qubits, scaled by 2^m/(2^m-1).
- Circuits: (a) random: angles uniform on 0 to 2 pi (as Sim et al. do), encoding scales 1, inputs N(0,1), 2,000 draws x 50 inputs; (b) at the start of training; (c) trained.
- Trained: experiment 3's saved weights (wheat, SAPFLUXNET, barley, maize; chosen trial; rows of the unseen groups, up to 500 per repeat). Experiments 1 and 2 did not save weights, so K = 2, 3, 6 are trained again with the same data, seeds and settings, using the faster code of experiment 3. Check: errors against the saved ones.
- Exploratory: within K=6, does a repeat with a higher trained Q have a higher error? Spearman inside each setting, averaged.

## 2. A no-entanglement gate of equal size
- New gate "1b" = K=1 plus one trainable offset on each qubit's first encoding angle. Rank of the Jacobian (rank.py, generic parameters): circuit with linear layer 43, the same as K = 2, 3, 6 (old K=1: 37); whole gate with linear layer 67, same as K = 2, 3, 6 (old: 61). No entanglement, same input frequencies, same starting values otherwise.
- Trained as before (three trials, same data, same seeds) in experiment 1 (all 12 settings), experiment 2 (both sizes) and experiment 3 (wheat, SAPFLUXNET; TCN and linear layer; 400 and 1,600 rows).
- **Question that matters:** on SAPFLUXNET with the TCN, does 1b still beat K=6? "The gain is not explained by size" = the 95% interval of 1b / K=6 is below 1, same weighting and bootstrap as experiment 3.
- Also: 1b / old K=1; 1b against K=2, 3, mixing, products, no gate; experiment 1, matched K / 1b for two- and three-input targets (does entanglement still help when it is needed?); experiment 2, rule's K / 1b.

## 3. The picking rule against a Fourier test (Seksaria et al., arXiv 2611.05079)
Their test: Fourier coefficients of the labels, grouped by the set S of inputs they involve; if a group's coefficient tensor is not rank one, those qubits must be entangled. They give no way to handle noise, unevenly spread inputs or a choice of block size, so these had to be added:
- Inputs become angles through their ranks in the training set (uniform margins). Frequencies -2..2 (two encodings). Coefficients = sample averages.
- Block size = largest |S| in {2, 3} whose statistic is above the 97.5% point of 300 shuffles (5% shared by the two sizes); 1 if none. Our rule also stops at 3.
- **F1, as published:** statistic = sum over S of the squared singular values after the first (|S| = 3: largest over the three unfoldings). It asks whether a circuit that reads out ALL products of Z needs entanglement.
- **F2, adapted (the fair opponent):** our gate reads single qubits, so without entanglement it cannot make any product of inputs. Statistic = all coefficient power on sets of size |S|.
- **F3, adapted and cleaned:** as F2, but lower orders are first removed with our ridge fit (penalty by 5-fold cross-validation) and the residuals are shuffled. Meant to help the test when inputs are correlated.
- Compared on: experiment 1 (360 training sets): share naming the true k, and the saved error of the gate with the named K, no shift and main shifts. Experiment 2 (180 training sets): K named, and the saved error on left-out climates. Blocks are given, as before.
- Statistic: error of our rule / error of each test, paired, bootstrap over the 30 repeats (experiment 1) or 27 groups (experiment 2). F2 and F3 are both reported; the better of the two on each experiment is the one to quote.
