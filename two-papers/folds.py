"""P2-a: ridge rule with ordinary random folds against whole-group folds; everything else as pick3.run. usage: folds.py NAME OUT.json"""
import os, sys, json; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); sys.path.insert(0, "/root/g"); os.chdir("/root/g")
from multiprocessing import Pool
import numpy as np, pandas as pd, pick3 as P
if sys.argv[1] in ("flux", "fert"): import pick5
def run(a):
    name, s = a; D = P.load(name); I, _, _ = P.repeat(D, name, s); X = D["X"][I]; y = D["y"][I]; X = (X - X.mean((0, 1))) / (X.std((0, 1)) + 1e-9); g = D["group"][I]; F, S, _ = P.feats(X); o = {}
    G = len(np.unique(g)); rows = np.random.default_rng([s, 11]).permutation(len(y)) % min(30, len(y) // 4)   # random sets of rows, equal size
    for how, u in (("group", g), ("random", rows)):
        B = []
        for j in range(3): E = P.cv(F[:, :S[j]], y, u, 5, np.random.default_rng([s, 9])); B.append(E[:, int(E.mean(0).argmin())])
        i = int(np.argmin([b.mean() for b in B])); k = next(j + 1 for j in range(3) if j == i or (B[j] - B[i]).mean() <= (B[j] - B[i]).std(ddof=1) / np.sqrt(len(B[i]))); o[how] = dict(pick=k, cv=[float(b.mean() / y.var()) for b in B])
    return dict(name=name, s=s, groups=G, **o)
if __name__ == "__main__":
    n = sys.argv[1]; J = [f"barley:temp={v}" for v in (8, 12, 16, 20, 24, 28)] + [f"barley:water={v}" for v in (-1.5, -1.2, -.9, -.6, -.3, 0.)] if n == "barley" else [n]
    with Pool(4) as p: R = p.map(run, [(j, s) for j in J for s in range(20)], 1)
    json.dump(R, open(sys.argv[2], "w")); v = lambda h, r: [sum(x[h]["pick"] == k for x in r) for k in (1, 2, 3)]
    for j in J: r = [x for x in R if x["name"] == j]; print(j, {h: (v(h, r), np.round(np.mean([x[h]["cv"] for x in r], 0), 3).tolist()) for h in ("group", "random")}, flush=True)
