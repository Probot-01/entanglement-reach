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
| `three_input_search` | Search for a dataset that needs three inputs together |
| `proofs` | Proofs and numerical checks |
| `cybench/rc.py` | Helper that reads single files from a remote zip archive |

`PLAN*.md` files hold the rules written before a run, `LOCK*.txt` files the hashes stored at that time, `results*.txt` the printed results. Errors of the trained models are included. Trained weights are left out because of their size, except the gate weights that the processor run needs.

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
- US maize trials, doi 10.5281/zenodo.11167576

## Running

Python 3 with the packages in `requirements.txt`. Run a script from inside its own folder. `qgate.py` and `qgate2.py` need the C files beside them compiled first: `gcc -O3 -march=native -shared -fPIC gate.c -o gate.so -lm`, and the same for `gate2.c` and `gate2.so`. The scripts use scratch folders such as `/tmp/ds`, `/root/w` and `/root/r1` for downloads and intermediate files, and `/mnt/project-files/gate-pilot` in the time-stamped files; change these paths to suit your machine. The side check on the maize trials also needs the folders `maize`, `weeds` and `part1` and the shared gate code of the companion repository beside these folders.

The processor run can be analysed without an IBM account: `python hw2.py analyse hw_result.pkl` in `processor_run`. A new run needs your own key in `IBM_QUANTUM_TOKEN`.

## Licence

MIT, see `LICENSE`. The datasets keep their own licences.
