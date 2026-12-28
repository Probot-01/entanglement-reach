"""P2-c, first half: compiled cost of the six-qubit gate for each entangling range on the ibm_fez snapshot (heavy-hex). Prints a table, saves compiled circuits."""
import json, pickle, warnings; warnings.filterwarnings("ignore")
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit_ibm_runtime.fake_provider import FakeFez
B = FakeFez(); T = B.target; out = {}
def whole(K):   # all six qubits: two layers of RY (signal), RZ, RY on every qubit, then CNOTs j -> j+1 around the ring of each block (one CNOT for K = 2, none for K = 1), as in gate.c
    p = ParameterVector("p", 36); c = QuantumCircuit(6, 6)
    for l in range(2):
        for b, g in enumerate((c.ry, c.rz, c.ry)):
            for q in range(6): g(p[18 * l + 6 * b + q], q)
        for m in range(6 // K):
            for q in range(K if K > 2 else K - 1): c.cx(m * K + q, m * K + (q + 1) % K)
    c.measure(range(6), range(6)); return c
if __name__ == "__main__":
    for K in (1, 2, 3, 6):
        c = whole(K); best = None
        for s in range(20):
            t = transpile(c, B, optimization_level=3, seed_transpiler=s); n = t.count_ops().get("cz", 0); e = -sum(np.log(1 - T[i.operation.name][tuple(t.find_bit(q).index for q in i.qubits)].error) for i in t.data if i.operation.name in ("cz", "sx", "x", "measure"))
            if best is None or (n, e) < best[:2]: best = (n, e, s, t)
        n, e, s, t = best; o = t.count_ops(); out[K] = dict(logical_cx=c.count_ops().get("cx", 0), cz=n, cz_depth=t.depth(lambda i: i.operation.num_qubits == 2), sx=o.get("sx", 0) + o.get("x", 0), depth=t.depth(), qubits=sorted({t.find_bit(q).index for i in t.data for q in i.qubits}), success_all=float(np.exp(-e)), seed=s); print(K, out[K], flush=True); pickle.dump(t, open(f"/root/w/circ_{K}.pkl", "wb"))
    json.dump(out, open("/root/w/cost.json", "w"), indent=1)
