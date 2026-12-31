# Search for field data on which the readout-aware rule asks for entanglement (31 Dec 2026)
Result: none of the three candidates was accepted. Criteria were fixed and publicly time-stamped before the outcomes of each candidate were read. Only training places were analysed; outcomes of the unseen places were not written out, summarised or used.

| Candidate | Training / unseen places | Error cut by ridge | Input rule, grouped folds (votes 1, 2, 3) | Same, random folds | Readout-aware rule, linear readout |
|---|---|---|---|---|---|
| Leaf conductance, Lin et al. 2015 (figshare 1304289; no licence stated in its record) | 19 / 18 | 40% | 14, 6, 0 | 0, 0, 20 | 11, 6, 3 |
| Soil respiration, COSORE (CC BY 4.0) | 12 / 13 | 46% | 20, 0, 0 | 0, 0, 20 | 20, 0, 0 |
| Tree stem mass, BAAD 1.0.1 (CC0) | 22 / 22 | 57% | 18, 2, 0 | 0, 14, 6 | 19, 0, 1 |

Votes with the temporal network: leaf.log, soil.log and tree.log.
All three have a textbook law that multiplies two inputs. On held-out places the products did not lower the error clearly enough. With few places the one-standard-error step favours K=1, so this does not prove that no interaction exists.
By-product, not the aim of the search: random folds chose larger ranges than grouped folds on all three.
Amendment: AMENDMENT_2a.txt (impossible soil flux readings removed after a first look at the training summary).

## Files
`PLAN_search*.md`: criteria, one file per candidate. `LOCK_search*.txt`: hashes of plan and split script, with OpenTimestamps proofs (`.ots`). `split7.py`, `soil7_amended.py`, `tree7.py`: tables and split by place. `*_pick.py`: input rule. `*_linear.json`, `*_tcn.json`: votes of the readout-aware rule. The place list for leaf conductance is not included because its source states no licence; `split7.py` makes it again.
To run: copy the scripts of `../field_test_3_rivers` beside these files (this `loader.py` and `PICKS.json` replace the ones there), compile the gate as described in the main README and change the paths in `loader.py`. The data are not copied here: figshare 1304289, github.com/bpbond/cosore, github.com/dfalster/baad (release 1.0.1).
The rule for the network readout is run as `python rule3.py leaf tcn 1600 leaf_tcn.json`, for the linear readout with `linear`.
