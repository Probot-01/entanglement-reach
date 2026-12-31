"""R2: compiled cost with an open chain of CNOTs in each block instead of a closed ring"""
import sys, json; sys.path.insert(0, "../two-papers"); import cost as C, numpy as np
from qiskit import QuantumCircuit, transpile; from qiskit.circuit import ParameterVector
o = {}
for K in (3, 6):
    p = ParameterVector("p", 36); c = QuantumCircuit(6, 6)
    for l in range(2):
        for b, g in enumerate((c.ry, c.rz, c.ry)):
            for q in range(6): g(p[18 * l + 6 * b + q], q)
        for m in range(6 // K):
            for q in range(K - 1): c.cx(m * K + q, m * K + q + 1)
    c.measure(range(6), range(6)); best = None
    for s in range(20):
        t = transpile(c, C.B, optimization_level=3, seed_transpiler=s); n = t.count_ops().get("cz", 0); e = -sum(np.log(1 - C.T[i.operation.name][tuple(t.find_bit(q).index for q in i.qubits)].error) for i in t.data if i.operation.name in ("cz", "sx", "x", "measure"))
        if best is None or (n, e) < best[:2]: best = (n, e, t)
    n, e, t = best; o[K] = dict(logical_cx=c.count_ops()["cx"], cz=n, cz_depth=t.depth(lambda i: i.operation.num_qubits == 2), success_all=float(np.exp(-e)))
print(o); json.dump(o, open("/root/w/chain.json", "w"))
