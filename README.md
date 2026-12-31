# How far should entanglement reach?

Code, dated plans and results for the paper *How Far Should Entanglement Reach? Choosing the Entangling Range of a Variational Gate for Deployment Under Data Shift*.

The companion paper, *Attributing transfer gains in hybrid quantum-classical models: a controlled study on crop stress and weed data*, has its own repository: https://github.com/Probot-01/entangling-range

## Where things are

| Folder | Content |
|---|---|
| `simulated_targets` | Six qubits, simulated targets with known interaction order |
| `more_qubits` | 8 and 12 qubits, open chains and a second circuit design on simulated targets |
| `crop_model` | Crop model (WOFOST) |
| `field_test_1` | Wheat, plant water use, barley, maize trials |
| `field_test_2` | Carbon uptake and fertilizer trials |
| `field_test_3_rivers` | River flow (CAMELS-BR), planned and time-stamped before the test rivers were opened |
| `field_12_qubits`, `other_circuits_field` | 12 qubits, open chains and the second design on field data |
| `readout_aware_rule` | The rule that takes the readout into account, votes per dataset |
| `ridge_comparison` | Ridge regression against the circuits on unseen groups |
| `entanglement_and_gate_size` | Amount of entanglement, gate size, Fourier test (post hoc) |
| `folds_and_noise` | Grouped against random folds, compiled cost, simulated gate errors (post hoc) |
| `figures` | One script per figure of the paper, drawn from the stored results |
| `processor_run` | Trained gates with 6, 8 and 12 qubits on `ibm_kingston`: plan, code, input, measured values |
| `dataset_search` | Search for field data on which the readout-aware rule asks for entanglement; none of three datasets qualified |
| `three_input_search` | Search for a dataset that needs three inputs together |
| `proofs` | Proofs and numerical checks |
| `cybench/rc.py` | Helper that reads single files from a remote zip archive |

`PLAN*.md` files hold the rules written before a run, `LOCK*.txt` files the hashes stored at that time, `results*.txt` the printed results. Errors of the trained models are included. Trained weights are left out because of their size, except the gate weights that the processor run needs.

The plans were written while the work was going on and use its working names. "Part 2" is this paper and "Part 1" is the companion paper. Experiment 1 is `simulated_targets`, experiment 2 is `crop_model`, experiment 3 is `field_test_1`, the fresh test after it is `field_test_2`, and experiments 6A and 6B are `more_qubits` and `field_test_3_rivers`.

## Repeating the main results

These commands need no dataset and no training, only the errors stored here. Most take a few minutes at most; `analyse.py` for the six simulated qubits can take over half an hour. They run with Python 3, `numpy`, `pandas` and `matplotlib`; the commands that load a circuit or a training script also need `torch`, `qiskit` or the compiled C files described under Running.

| Result | Folder | Command |
|---|---|---|
| Six simulated qubits | `simulated_targets` | `python analyse.py main` |
| 8 and 12 simulated qubits | `more_qubits` | `python an.py runs/r8 8` and `python an.py runs/r12 12` |
| Crop model | `crop_model` | `python analyse2.py main` |
| First field test | `field_test_1` | `python score3.py test scores_final.csv.gz` |
| Second field test | `field_test_2` | `python score5.py test scores_final.csv.gz`, then `python side5.py scores_final.csv.gz` |
| Third field test | `field_test_3_rivers` | `python score6.py test scores_river.csv.gz` |
| Processor run | `processor_run` | `python hw2.py analyse hw_result.pkl` |
| Figures and error limits | `figures` | see `figures/README.md` |

`score5.py` prints the main test and then stops with a `KeyError` in its last section, because some SAPFLUXNET sites have no coordinates. It did so in the original run too; `side5.py` was written to print that section.

## Checking the plans

In `field_test_3_rivers` and `processor_run` the plans are unchanged and can be checked: `sha256sum -c` on the lines of a `LOCK` file compares the files with their hashes, and the `.ots` files are OpenTimestamps proofs of the `LOCK` files (`ots verify LOCK_B_plan.txt.ots`). Two exceptions: `exp1.py` of the river test was changed after the first lock, as recorded in `AMENDMENT_1.txt`, and the trained weights listed in `LOCK_B_weights.txt` are not included.

In the other folders, paths were made relative, folders were renamed and notes on internal messages were removed before publication. Some of those files therefore no longer match their `LOCK` files, which refer to the originals kept by the authors. The rules, settings and numbers were not changed.

## Data

The datasets are public and are not copied here. Please get them from their sources:

- CY-Bench, doi 10.5281/zenodo.17279151
- SAPFLUXNET, doi 10.5281/zenodo.3971689
- FluxDataKit, doi 10.5281/zenodo.14808331
- CAMELS-BR 1.2, doi 10.5281/zenodo.15025488
- Fertilizer trials, Dryad, doi 10.5061/dryad.fg15tg2, 10.5061/dryad.5v3b8gh, 10.5061/dryad.4t0v127
- Barley germination, dataset `hordeum` in the R package drcSeedGerm
- US maize trials, doi 10.5061/dryad.905qftttm (also zenodo.org/records/11167576)
- Datasets that were only screened: leaf conductance, doi 10.6084/m9.figshare.1304289; soil respiration, COSORE, github.com/bpbond/cosore; tree stem mass, BAAD 1.0.1, github.com/dfalster/baad

## Running

Python 3 with the packages in `requirements.txt`. Run a script from inside its own folder. Some scripts import a module that lies in another folder, for example `pick3.py`, `train3.py` or `loader.py` from the field tests or `rc.py` from `cybench`; put that folder on `PYTHONPATH`. `size12.py` in `entanglement_and_gate_size` expects the folders `e1` and `e2` from `errors` beside it. `qgate.py` and `qgate2.py` need the C files beside them compiled first: `gcc -O3 -march=native -shared -fPIC gate.c -o gate.so -lm`, and the same for `gate2.c` and `gate2.so`. Use Linux for this: `gate2.c` did not compile with the Windows compiler we tried, and it is kept unchanged because its hash is in a `LOCK` file. The scripts use scratch folders such as `/tmp/ds`, `/root/w` and `/root/r1` for downloads and intermediate files, and `/mnt/project-files/gate-pilot` in the time-stamped files; change these paths to suit your machine. The side check on the maize trials also needs the folders `maize`, `weeds` and `part1` and the shared gate code of the companion repository beside these folders.

The processor run can be analysed without an IBM account: `python hw2.py analyse hw_result.pkl` in `processor_run`. A new run needs your own key in `IBM_QUANTUM_TOKEN`.

## Licence

MIT, see `LICENSE`. The datasets keep their own licences.
