# Small variational quantum gates under data shift

Code, dated plans and results for two papers:

1. *Attributing transfer gains in hybrid quantum-classical models: a controlled study on crop stress and weed data*
2. *How Far Should Entanglement Reach? Choosing the Entangling Range of a Variational Gate for Deployment Under Data Shift*

## Where things are

| Folder | Paper | Content |
|---|---|---|
| `gates_v2.py`, `gates_v3.py`, `qmodel.py`, `models.py`, `conv_backbone.py` | 1 | Shared gate and network code; put this folder on `PYTHONPATH` |
| `cybench`, `maize`, `weeds` | 1 | Download and preparation of the regional maize, maize trial and maize weed data |
| `part1/final`, `part1/kernel` | 1 | Quantum gate and quantum kernel: rules, code and final results |
| `part1-proposal` | 1 | Cotton stress and black-grass tests |
| `part1-extra` | 1 | Random forests, shot and chip noise, sprayed area (post hoc) |
| `part1-rebuild` | 1 | Regional maize test rebuilt with separate code |
| `simulated_targets` | 2 | Simulated targets |
| `crop_model` | 2 | Crop model (WOFOST) |
| `field_test_1` | 2 | First field test: wheat, plant water use, barley, maize trials |
| `field_test_2` | 2 | Second field test: carbon uptake and fertilizer trials |
| `entanglement_and_gate_size` | 2 | Amount of entanglement, gate size, Fourier test (post hoc) |
| `slot` | 2 | Search for a dataset that needs three inputs together |
| `proof` | 2 | Draft of the proofs and numerical checks |
| `two-papers` | both | Later post hoc checks: folds, seeds, open chains, noise |

`PLAN*.md` files hold the rules written before a run, `LOCK*.txt` files the hashes stored at that time, `results*.txt` the printed results. For paper 2 the errors of the trained models are included (`main/`, `errors/`, `scores_*.csv.gz`). Trained weights are left out because of their size.

## Data

The datasets are public and are not copied here. Please get them from their sources:

- CY-Bench, doi 10.5281/zenodo.17279151
- US maize trials, doi 10.5281/zenodo.11167576
- Bronson Files (cotton), doi 10.15482/USDA.ADC/1524288, 1524303, 1524800, 1526358, 1526424
- WeedsGalore, doi 10.5281/zenodo.22275502
- Black-grass, doi 10.5281/zenodo.15212209 (its licence does not allow derived tables to be shared)
- SAPFLUXNET, doi 10.5281/zenodo.3971689
- FluxDataKit, doi 10.5281/zenodo.14808331
- Fertilizer trials, Dryad, doi 10.5061/dryad.fg15tg2, 10.5061/dryad.5v3b8gh, 10.5061/dryad.4t0v127
- Barley germination, dataset `hordeum` in the R package drcSeedGerm

## Running

Python 3 with the packages in `requirements.txt`. Run a script from inside its own folder. The preparation scripts use scratch folders such as `/tmp/ds` and `/root/w` for downloads; change these paths to suit your machine. `qgate.py` needs the C file `gate.c` compiled as a shared library.

## About the hashes

Before publication, paths were made relative and notes on internal messages were removed from some plans and scripts. Those files therefore no longer match the hashes in the `LOCK` files, which refer to the originals kept by the authors. The rules, settings and numbers were not changed.
