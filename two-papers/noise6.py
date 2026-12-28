"""P2-c, second half: gate and readout errors of the ibm_fez snapshot on trained six-qubit gates. usage: noise6.py check | run sap|flux K"""
import sys, os, json, pickle, warnings; warnings.filterwarnings("ignore"); H = "../"
import numpy as np, pandas as pd, torch
from qiskit.quantum_info import SuperOp
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeFez
NM = NoiseModel.from_backend(FakeFez()); SCALE = (0, 1, 3); DAYS = 12
def lin(e):   # every compiled angle is a constant plus a weighted sum of the 36 parameters
    if not getattr(e, "parameters", None): return float(e), np.zeros(36)
    ps = list(e.parameters); f = lambda v: float(e.bind({p: v[p.index] for p in ps})); z = f(np.zeros(36)); w = np.zeros(36)
    for p in ps: u = np.zeros(36); u[p.index] = 1; w[p.index] = f(u) - z
    r = np.random.default_rng(0).normal(size=36); assert abs(f(r) - z - w @ r) < 1e-9; return z, w
def split(S, n): d = 2 ** n; T = S.reshape([2] * (4 * n)); ax = lambda o: sum([[o + 2 * n - 1 - i, o + n - 1 - i] for i in range(n)], []); return T.transpose(ax(0) + ax(2 * n)).reshape(4 ** n, 4 ** n)
class Chip:
    def __init__(s, K):
        t = pickle.load(open(f"/root/w/circ_{K}.pkl", "rb")); s.K = K; ops = []; meas = {}; par = {}
        find = lambda q: q if par.setdefault(q, q) == q else find(par[q])
        for i in t.data:
            q = tuple(t.find_bit(b).index for b in i.qubits); [find(k) for k in q]
            if i.operation.name == "barrier": continue
            if len(q) == 2: par[find(q[0])] = find(q[1])
            if i.operation.name == "measure": meas[t.find_bit(i.clbits[0]).index] = q[0]
            else: ops.append((i.operation, q))
        s.comp = []
        for root in sorted({find(q) for q in par}):
            Q = sorted(q for q in par if find(q) == root); ix = {q: k for k, q in enumerate(Q)}; L = []
            for o, q in ops:
                if find(q[0]) != root: continue
                if o.name == "rz": L.append(("rz", ix[q[0]], *lin(o.params[0]))); continue
                e = NM._local_quantum_errors.get(o.name, {}).get(q); L.append((o.name, tuple(ix[k] for k in q), split(SuperOp(o).data, len(q)), None if e is None else split(SuperOp(e).data, len(q))))
            s.comp.append((len(Q), L, {c: (ix[q], np.array(NM._local_readout_errors[(q,)].probabilities)) for c, q in meas.items() if find(q) == root}))
    def z(s, P, k):
        """P: n x 36 angles; k: how many times the chip's errors. Returns n x 6 single-qubit Z values. Works in the real Pauli basis; single-qubit steps are collected and applied with the next CZ."""
        n = len(P); P = torch.as_tensor(P, dtype=torch.float32); out = torch.zeros(n, 6); I4 = torch.eye(4).expand(n, 4, 4)
        for m, L, M in s.comp:
            r = torch.zeros([n] + [4] * m); r[(slice(None),) + np.ix_(*[[0, 3]] * m)] = 1.; hold = [I4] * m   # |0..0> has value 1 for every product of I and Z
            for o in L:
                if o[0] == "rz":
                    a = P @ torch.tensor(o[3], dtype=torch.float32) + o[2]; c, d = torch.cos(a), torch.sin(a); R = torch.zeros(n, 4, 4); R[:, 0, 0] = R[:, 3, 3] = 1; R[:, 1, 1] = R[:, 2, 2] = c; R[:, 1, 2] = -d; R[:, 2, 1] = d; hold[o[1]] = R @ hold[o[1]]; continue
                E = np.linalg.matrix_power(o[3], k) @ o[2] if k and o[3] is not None else o[2]; q = len(o[1]); S = torch.tensor(ptm(E, q), dtype=torch.float32)
                if q == 1: hold[o[1][0]] = S @ hold[o[1][0]]; continue
                a, b = o[1]; A = torch.einsum("nac,nbd->nabcd", hold[a], hold[b]).reshape(n, 16, 16); A = S @ A; hold[a] = hold[b] = I4; v = r.movedim((1 + a, 1 + b), (1, 2)); sh = v.shape; r = torch.bmm(A, v.reshape(n, 16, -1)).reshape(sh).movedim((1, 2), (1 + a, 1 + b))
            for c, (q, e) in M.items():
                v = r[(slice(None),) + tuple(slice(None) if j == q else 0 for j in range(m))]; v = torch.einsum("na,na->n", hold[q][:, 3], v); a, b = min(.5, k * e[0, 1]), min(.5, k * e[1, 0]); out[:, c] = (1 - a - b) * v + (b - a)
        return out
PA = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1., -1.])]; U1 = np.stack([p.reshape(-1) for p in PA])   # rows: Pauli, index 2 ket + bra
def ptm(S, q):   # superoperator in the index (2 ket + bra per qubit) -> real Pauli transfer matrix
    U = U1 if q == 1 else np.kron(U1, U1); T = U.conj() @ S @ U.T / 2 ** q; assert abs(T.imag).max() < 1e-9; return T.real
if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "check":
        from qiskit_aer import AerSimulator; sys.path.insert(0, H + "part2-exp3"); os.chdir("/root/g"); sys.path.insert(0, "/root/g"); from qgate import Gate
        sim = AerSimulator(method="density_matrix", noise_model=NM); g = np.random.default_rng(0)
        for K in (1, 2, 3, 6):
            c = Chip(K); u, ph, th = torch.randn(1, 40, 2, 6) * 2, torch.randn(1, 2, 6) * 2, torch.randn(1, 2, 6) * 2; P = torch.cat([torch.cat([u[0, :, l], ph[0, l].expand(40, 6), th[0, l].expand(40, 6)], 1) for l in range(2)], 1); d0 = (c.z(P, 0) - Gate.apply(u, ph, th, K)[0]).abs().max().item(); z = c.z(P, 1); w = 0; t = pickle.load(open(f"/root/w/circ_{K}.pkl", "rb"))
            for i in range(3):
                q = sim.run(t.assign_parameters({p: float(P[i, p.index]) for p in t.parameters}), shots=200000, seed_simulator=i).result().get_counts(); v = np.zeros(6)
                for b, n in q.items(): v += n * (1 - 2 * np.array([int(x) for x in b[::-1]])) / 200000
                w = max(w, abs(v - z[i].numpy()).max())
            print("K", K, "blocks", [m for m, _, _ in c.comp], "noiseless against trained-gate code %.1e" % d0, "| noisy against Aer, 200,000 shots %.4f (chance about %.4f)" % (w, 3 / 200000 ** .5), "| mean |Z| %.3f -> %.3f" % (c.z(P, 0).abs().mean(), z.abs().mean()), flush=True)
        sys.exit()
    name, K = sys.argv[2:4]; os.chdir("/root/g"); sys.path.insert(0, "/root/g"); os.environ["OPEN_UNSEEN"] = "yes"
    import pick3 as P3, train3 as T, exp1 as E
    if name == "flux": import pick5, score5 as SC; run = H + "part2-exp5-fresh/runs/"; T.PK["flux"] = json.load(open(H + "part2-exp5-fresh/PICKS.json"))["flux"]
    else: import score3 as SC; run = H + "part2-exp3/runs/"
    SC.OPEN = True; X, y, g, sub = SC.unseen(name); r = np.random.default_rng(20261228); I = np.sort(np.concatenate([r.permutation(np.where(sub == s)[0])[:DAYS] for s in np.unique(sub)])); X, y, g, sub = X[I], y[I], g[I], sub[I]
    Z = P3.load(name); o = T.order(name, Z["names"]); L = [torch.load(run + T.fname([name, 1600, "tcn", K, t]), weights_only=False) for t in range(3)]; best = np.argmin([d["val"] for d in L], 0); C = Chip(int(K)); rows = []
    ms = []
    for d, t in zip(L, range(3)): m = T.Net("tcn", K, t, X.shape[1], int(K)); m.load_state_dict(d["state"]); m.eval(); ms.append(m)
    def pred(m, x, zfun):   # x: R, B, dates, 6 ; the rest of the model given the measured values
        g_ = m.g; B, D = x.shape[1:3]; f = x.reshape(T.R, B * D, 6); z = zfun(m, f); A, S = torch.tanh(z * g_.v[:, None, 0] + g_.b2[:, None, 0]), torch.tanh(z * g_.v[:, None, 1] + g_.b2[:, None, 1]); q = ((1 + A) * f + S).view(T.R, B, D, 6); return m.t(torch.cat([q, m.time.view(1, 1, -1, 1).expand(T.R, B, -1, 1)], -1))
    with torch.no_grad():
        for t in range(3):
            R = np.where(best == t)[0]
            if not len(R): continue
            d, m = L[t], ms[t]; x = torch.tensor(np.stack([np.clip((X[:, :, o] - d["mu"][k]) / d["sd"][k], -8, 8) for k in range(T.R)]), dtype=torch.float32)
            for k in SCALE:
                def zf(m, f):
                    a = E.at(f); out = torch.zeros(T.R, f.shape[1], 6)
                    for v in R:
                        par = torch.cat([torch.cat([a[v] * m.g.w[v, l], m.g.ph[v, l].expand(f.shape[1], 6), m.g.th[v, l].expand(f.shape[1], 6)], 1) for l in range(2)], 1); out[v] = torch.cat([C.z(c, k) for c in par.split(500)])
                    return out
                p = (m(x) if k == 0 else pred(m, x, zf)).numpy() * np.array(d["b"])[:, None] + np.array(d["a"])[:, None]; e = (p - y) ** 2
                for v in R:
                    for s in np.unique(sub): i = sub == s; rows.append((name, K, k, v, g[i][0], s, e[v, i].mean()))
    pd.DataFrame(rows, columns="name kind scale rep group sub mse".split()).to_csv(f"/root/w/noise6_{name}_{K}.csv", index=False); print(name, K, len(y), "rows done", flush=True)
