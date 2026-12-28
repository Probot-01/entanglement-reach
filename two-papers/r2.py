"""R2: main ratios with repeats resampled too, by training size; share of pair variance inside blocks; compiled chain instead of ring"""
import json, sys, numpy as np, pandas as pd; H = "../"; rng = np.random.default_rng(0); P1 = json.load(open(H + "part2-exp3/PICKS.json")); P2 = json.load(open(H + "part2-exp5-fresh/PICKS.json")); ex = lambda v: [round(float(np.exp(x)), 3) for x in v]
def tab(f, n):
    d = pd.read_csv(f, dtype={"kind": str, "group": str, "sub": str}); d = d[(d.name == n) & (d["where"] == "unseen") & (d.net == "tcn")]; d["l"] = np.log(d.mse); return d
def ci(t): g = t.mean(1); b = g[rng.integers(0, len(g), (10000, len(g)))].mean(1); w = np.array([t[rng.integers(0, len(t), len(t))][:, rng.integers(0, t.shape[1], t.shape[1])].mean() for _ in range(4000)]); return g.mean(), b, w
out = {}
for f, L in ((H + "part2-exp3/scores_final.csv.gz", (("wheat", "2"), ("sap", "1"))), (H + "part2-exp5-fresh/scores_final.csv.gz", (("flux", "2"), ("fert", "1b")))):
    mm = []
    for n, k in L:
        d = tab(f, n); kk = k if k in set(d.kind) else sorted(set(d.kind)); assert isinstance(kk, str), kk
        for z in (None, *sorted(d.n.unique())):
            q = d[d.n.isin([z] if z else [400, 1600] if n != "fert" else sorted(d.n.unique()))]; t = q.groupby(["group", "sub", "rep", "kind"]).l.mean().groupby(["group", "rep", "kind"]).mean().unstack("kind"); v = (t[k] - t["6"]).unstack("rep").to_numpy(); m, b, w = ci(v); out[f"{n} K={k}/6 n={z or 'main'}"] = [*ex([m, *np.percentile(b, [2.5, 97.5])]), *ex(np.percentile(w, [2.5, 97.5]))]
            if z is None: mm.append((m, b, w))
    out["both " + L[0][0] + "+" + L[1][0]] = [*ex([np.mean([x[0] for x in mm]), *np.percentile(np.mean([x[1] for x in mm], 0), [2.5, 97.5])]), *ex(np.percentile(np.mean([x[2] for x in mm], 0), [2.5, 97.5]))]
# pair variance inside blocks
for n, f, pk, K in (("wheat", "part2-exp3/prep/pick_wheat.json", P1["wheat"], 2), ("sap", "part2-exp3/prep/pick_sap.json", P1["sap"], 2), ("flux", "part2-exp5-fresh/pick_raw.json", P2["flux"], 2)):
    R = [x for x in json.load(open(H + f)) if x["name"] == n]; P = np.mean([x["P"] for x in R], 0); q = P.shape[0]; names = dict(wheat=['ndvi', 'fpar', 'temp', 'water', 'rain', 'rad'], sap=['ta', 'vpd', 'light', 'wind', 'rain30', 'daylen']).get(n); 
    if names is None: names = json.load(open(H + "part2-exp5-fresh/PICKS.json")).get("flux_names") or ["light", "fapar", "temp", "vpd", "co2", "rain30"]
    ix = [names.index(a) for a in pk["qubit_order"]]
    for k in (2, 3): S = sum(P[ix[a], ix[b]] for a in range(6) for b in range(a) if a // k == b // k); out[f"pairs inside blocks {n} K={k}"] = [round(float(S / np.triu(P, 1).sum()), 3), round((3 if k == 2 else 6) / 15, 3)]
    out[f"pair matrix {n}"] = {f"{names[a]}-{names[b]}": round(float(P[a, b]), 4) for a in range(q) for b in range(a + 1, q)}
print(json.dumps(out, indent=0)); json.dump(out, open("/root/w/r2.json", "w"), indent=1)
