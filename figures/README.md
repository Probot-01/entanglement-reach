# Figures of the paper

One script per figure. Each reads only results stored in this repository, except Figure 1, which is a drawing. No dataset download and no training is needed, only `numpy`, `pandas` and `matplotlib`.

| Script | Figure | Reads |
|---|---|---|
| `fig1_ranges.py` | 1, the gate and its entangling ranges | nothing |
| `fig2_field_tests.py` | 2, first two field tests | `field_test_1`, `field_test_2` |
| `fig3_folds.py` | 3, grouped against random folds | `folds_and_noise/results`, `field_test_1`, `field_test_2` |
| `limits.py` | limits on how much worse a smaller range can be; writes `limits.json` | the three field tests |
| `fig4_error_vs_gates.py` | 4, error against two-qubit gates | `limits.json`, `folds_and_noise/results/cost.json` |

Run `python fig2_field_tests.py` and so on in this folder. Each script prints the numbers it draws and writes a PDF and a PNG. The scripts were rewritten for this repository and reproduce the values in the paper; line widths and fonts can differ slightly. `limits.py` and Figure 4 were added after the tests (post hoc).
