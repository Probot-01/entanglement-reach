# Trained gates on a real processor: six, eight and twelve qubits
Written 2026-12-31, before any run on a processor. Replaces PLAN_HW.md of 30 December, which held the six-qubit part only; that part is unchanged. Eight and twelve qubits were added at the request of the author.

What is run, all in one job, circuits in random order, 1,000 shots each, optimisation level 3, no error mitigation:
1. **Six qubits, field data.** Trained carbon-uptake gates (temporal network, 1,600 rows, repeats 0 and 1, learning rate with the best validation error) for K=1, K=2, the open chain of six (6c) and the closed ring K=6. One random day from each of 96 of the 125 unseen places, with its 8 dates. 12 copies side by side on lines of six.
2. **Twelve qubits, field data.** Trained carbon-uptake gates (temporal network, 1,600 rows, repeats 0 and 1, best learning rate) for K=1, K=2 and the closed ring K=12, on the same 96 days. Copies on whole 12-qubit cells of the heavy-hex lattice, which close a ring of 12 without routing; up to 6 copies, no two cells adjacent.
3. **Eight qubits, simulated targets.** Gates for K=1, 2, 4 and 8 (closed rings) trained on targets that combine two inputs (representable functions, 1,600 rows, repeats 0 and 1, best learning rate). They were retrained with the earlier seeds because the weights had not been kept; the validation errors agree with the stored ones. First 96 unshifted test points of each repeat. 8 copies on lines of eight. There is no eight-qubit field model.

Copies have at least one idle qubit between them; lines and cells are those with the lowest calibrated error on the day.
Size: about 700 to 850 circuits depending on how many 12-qubit cells are usable, about 190 s of processor time estimated from circuit durations (overhead comes on top); hard limit 480 s in the job.

Reported for every gate: root mean square error, slope and correlation of the expectation values against exact simulation; change of the prediction and its squared error; two-qubit gates and depth.
Expected: within each size the error of the expectation values grows with the number of two-qubit gates. For twelve qubits the ring needs 24 two-qubit gates per copy, fewer than the 33 of the six-qubit ring, because it fits the lattice.
Limits: this checks the gates and does not test which range predicts best: 96 days or points and two repeats are too few, and it will not be used that way. The three sizes use different models and data, so errors of predictions are not compared across sizes.
One run. If it fails for technical reasons it is repeated, and both are reported.
