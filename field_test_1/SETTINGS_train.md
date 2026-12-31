# Training settings fixed before training (2026-12-25)
- 64 rows per step (experiments 1 and 2: 200). A dated row holds 6 to 8 gate evaluations, so a step still sees about 400 to 500. Practice on opened maize: validation error no worse than with 200 (.795 against .823 for K=6, .781 against .784 without a gate). 2,000 steps, learning rates .01/.03/.1, plain network widths 8/32/128, check every 25 steps.
- Same circuit as before in faster code (gate.c); outputs and gradients agree with the old code to about 1e-6 (gatetest.py).
- TCN: Part 1's, with the position in the season as an extra ungated input, one output, squared error. Linear layer: one weight per input and date. Inputs and target standardised on the training rows; inputs cut at 8 standard deviations.
- Maize: after setting rows aside only about 340 to 560 training rows remain, so it is run once, with all of them (the plan said 400 and all). Barley: 400 and all (about 1,540) rows.
- 5,000 rows shown beside for wheat and SAPFLUXNET.
