# Candidate 3: stem mass of trees (BAAD 1.0.1, CC0)
Written 2026-12-31 before any mass was read. Criteria as in PLAN_search.md, unchanged.
Candidate 2 so far (training places): entry check passed (error cut by 46%), input rule K=1 (20, 0, 0); the readout-aware votes are in soil.log.
Outcome: dry mass of the stem in kg (m.st), not transformed. A log would turn the product into a sum; this is stated wherever the result is used.
Inputs, each on two qubits as for barley: stem diameter at breast height, tree height, distance from the equator. One time step. Field-grown trees only (wild, field experiment, plantations), diameter 2 to 30 cm so that a few giants do not decide the squared error.
Why an interaction is expected: stem mass is close to wood density x diameter squared x height. The interaction is thus known beforehand. A pass makes this a positive control on field measurements and not a discovery.
Split: sites nearer than 100 km form one place; places with 5 or more trees are divided in half by a fixed seed after sorting by distance from the equator (tree7.py). The outcome of the unseen half is not written out.
This is the last candidate of this search. If it fails, the search is reported as without result.
