# Part 2, experiment 1. Written 2026-12-24 before any model was trained on the data below.
Follows FROZEN_plan_2026-12-24.md. Points marked (*) spell out what the frozen plan left open.

**Data.** Six independent N(0,1) inputs. Target = 6 one-input terms (k=1), 2 products of two inputs (0,1),(4,5) (k=2), or 2 products of three (0,1,2),(3,4,5) (k=3); random weights, variance 1. Noise SD 0.5 (*).
Two families (*): "copy": every one-input function is 2x/(1+x^2), which the circuit can represent; "rough": each input draws a kink max(x-c,0), |x-c|, a steep step tanh(4(x-c)) or tanh(1.5x), c in (-.5,.5), which it cannot copy exactly.
400 and 1,600 training samples, plus a quarter as many for validation. 30 paired repeats per cell, new seed base 20261224, never used before. Error = mean squared distance to the noise-free truth on 4,000 test points.

**Models.** Gate (scale and shift each input) + linear layer. Quantum gate, 2 layers, K = 1, 2, 3, 6. Controls: input mixing without entanglement, small tanh network, classical products of up to k inputs, no gate, plain two-layer network, and for k=1 a 3-layer K=1 circuit (matches the usable size of large K).
3 tuning trials each: learning rate .01/.03/.1 with a new start (plain network: width 8/32/128). Best validation error wins, per repeat. 2,000 steps, best checkpoint on validation. Length chosen on practice data only (old tanh target, other seeds): 4,000 steps changed nothing material (practice/).

**Shifts, test data only, fixed list (*).** Main: none; mean .5, 1, 1.5 (random sign per input); spread x.5, x1.5, x2; correlation .3, .6.
Pushed further only to find where the best K changes: mean 2, 3; spread x.25, x3; correlation .9.
Why a fixed list: the frozen plan says "every shift below the theorem's limit", but the proof check (../proof-review/REVIEW.md) found that limit cannot be certified in advance for trained circuits. In simulation the floor for too-small K can be computed, so for each main shift I also report whether the matched gate's real error is under it, and the frozen rule on just those shifts.

**Main comparison.** log(error K=k) - log(error K=6), per repeat; 95% bootstrap interval of the mean over the 30 repeats.
**Pass** = matched lower with interval below 0 in EVERY cell: 3 k x 2 families x 2 sizes x 9 main shifts = 108 cells; and for k=2, 3 also against K=1 (72 cells). All must hold, so no multiplicity correction is needed. Anything less is reported as "not passed", with the cells that failed.

**Second question: does the choice stay right?** Best K = lowest geometric-mean error among 1, 2, 3, 6. For each cell: does it equal k at each strength, and at which strength does it first change. Per repeat: share where the K best without shift is still best, and the error cost of keeping it.
**The K-picking rule (secondary):** order picked by cross-validated ridge on products of up to 1, 2, 3 inputs (smallest order within one standard error of the best), against validation pick, always K=1, always K=6. Blocks are taken as known here.
**Exploratory:** noise SD 2, n=400, copy family, k=1 and 3, K=k against 6, because the proof check shows extra entanglement can help when noise is high. Controls. Arithmetic means.
