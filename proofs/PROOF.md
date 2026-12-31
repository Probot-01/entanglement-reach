# Ranking theorem, 2026-12-24 (draft; needs an independent check before it goes in the paper)

**Setting.** y = f(x) + noise (variance s2). Training inputs follow P = P_1 x ... x P_d (independent). Test inputs follow Q; the labels' rule f does not change. A model with entangling range K (blocks of K qubits, one-qubit readouts) is a sum of functions of single blocks. f is a sum of terms of at most k inputs; f_T is the part of f that needs exactly the k inputs in T. "K covers f" means every such T lies inside a block. R_Q = mean squared error against f under Q.

**Part 1. Too little entanglement cannot be repaired.** Let Q be a product too. For ANY model g with range K that covers no T (however trained, however much data):
R_Q(g) >= nu^k * sum_T ||f_T||^2_P, with nu = smallest value of Var_Q(h)/Var_P(h) over the one-input functions h that f is built from.
*Proof.* Apply to g - f the operator A_T = prod_{i in T}(I - E_{Q_i}) prod_{i not in T} E_{Q_i}. It is an orthogonal projection in L2(Q), and different T give orthogonal ranges. A_T g = 0, because each block function misses some i in T. A_T kills every other term of f, since none contains T. So ||g - f||^2_Q >= sum_T ||prod_{i in T}(I - E_{Q_i}) f_T||^2_Q. In each input this map takes a P-centred h to h - E_Q h, whose squared Q-norm is Var_Q(h) >= nu ||h||^2_P. The k-fold tensor product of forms bounded below by nu is bounded below by nu^k. QED.
If Q is not a product but Q >= c Q' for a product Q', the bound holds with an extra factor c.

**Part 2. Too much entanglement never wins, whatever the shift.** Let V_K in V_K' be the feature spaces of two ranges that both cover f, fitted by ordinary least squares on the same n inputs X (full column rank). Then at EVERY point x the expected squared error of the larger is at least that of the smaller; hence for every Q, correlated or not.
*Proof.* Both are unbiased, so the error at x is s2 phi(x)'(Phi'Phi)^-1 phi(x). Adding columns adds a square to it (block inverse). QED.

**Part 3. The ranking.** With least squares and covering ranges nested, the smallest covering K is best under Q whenever
s2 * mean_Q[phi(x)'(Phi'Phi)^-1 phi(x)]  <  nu^k * sum_T ||f_T||^2_P.
The left side needs only UNLABELLED target inputs, and falls like 1/n. So for a fixed shift with nu > 0 there is a sample size after which the best K cannot change; for fixed n there is a shift strength below which it cannot change. This is the check used by the rule.

**What it does not cover.**
- Part 2 is for models linear in their weights on the block feature space. A trained circuit is not linear in its angles, and a circuit of range 1 is not strictly contained in one of range 6 with fixed CNOTs. For circuits Part 2 is a prediction to test, not a theorem. Part 1 does hold for trained circuits.
- Ranges 2 and 3 are not nested in each other; compare 1-2-6 and 1-3-6.
- Regularised fits can break Part 2. The label rule must not change between P and Q.
- Each step uses standard tools (functional ANOVA, leverage). The new thing is the combined statement for entangling range under shift.
