# Experiment 3 preparation: result (2026-12-25). Training groups only; no gate trained, no unseen group opened.
| Dataset | Signal check (needs 5%) | K saved | Votes for K=1/2/3 | Predicted in the frozen plan |
|---|---|---|---|---|
| CY-Bench wheat | 6.1% (repeats 0.0 to 15.7): passes narrowly | 2 | 6 / 11 / 3 of 20 | 1 |
| SAPFLUXNET | 28.0% (17.7 to 42.1): passes | 1 | 19 / 1 / 0 of 20 | 2 |
| US maize trials (support) | does not decide; -18% on the other site | 2 | 27 / 32 / 1 of 60 | 2 |
| Barley (support) | does not decide; 68 to 79% | 3 in all 12 turns | 12 to 20 of 20 for K=3 | 3 |

Both main datasets decide. Exact picks and qubit order: PICKS.json (fixed; do not redo after an unseen group is opened).

## Changes made after the settings were locked (both must be disclosed)
1. **Wheat harvest years.** The first run failed the signal check (0.3%, no repeat reached 5%). The yields of India and Argentina were matched with the wrong season. ICRISAT writes "1966 relates to 1966-67", so Indian wheat is cut in the spring after the stated year. Argentina's file stores 1969/70 as 1970 although most regions harvest by December 1969. After the correction, season greenness and yield correlate at .46 in Argentina (.07 before) and .16 in India (-.03 before). The error was looked for because wheat failed, and the correction moved it from fail to pass, so the paper must give both numbers. The K pick was 2 both times (votes 6/8/6 before).
2. **SAPFLUXNET daily means.** The locked rule needed 3 of 4 readings on each file's time grid and wrongly dropped sites with slower sensors. It now needs 3 of 4 of what that column has on a full day. Changed before any SAPFLUXNET pick was computed. 33 training sites in 19 to 24 places are usable; 9 are not.
Part 1's maize does not have the wheat error: on its opened countries yield follows the same year's greenness, except India, Ethiopia and Italy, where there is little link in any year.

## Before the unseen groups are opened
- Find the harvest-year convention of every unseen wheat country in its documentation, and fix it before any yield is read. Australia matters most (harvest around December); its data card does not say.
- Hash the training and scoring code.

## What the picks mean for the claim
- On SAPFLUXNET the saved K is 1: no entanglement. A pass there says that full entanglement costs accuracy, not that some entanglement helps.
- Only barley needs three inputs together, and it does not decide.
