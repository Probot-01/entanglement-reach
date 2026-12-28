"""P2-c summary: ratios over places, errors averaged inside a site on the log scale by repeat, as in the main tests"""
import sys, json, numpy as np, pandas as pd; rng = np.random.default_rng(0); o = {}
for n in sys.argv[1:]:
    d = pd.concat([pd.read_csv(f"/root/w/noise6_{n}_{k}.csv", dtype={"kind": str, "group": str}) for k in "1236"]); d["l"] = np.log(d.mse); t = d.groupby(["scale", "kind", "group", "sub", "rep"]).l.mean().groupby(["scale", "kind", "group", "rep"]).mean()
    def ci(a, b): v = (t.loc[a] - t.loc[b]).unstack("rep").to_numpy(); g = v.mean(1); q = g[rng.integers(0, len(g), (10000, len(g)))].mean(1); return [round(float(np.exp(x)), 4) for x in (g.mean(), *np.percentile(q, [2.5, 97.5]))]
    o[n] = {**{f"K{k} x{s} / noiseless": ci((s, k), (0, k)) for k in "1236" for s in (1, 3)}, **{f"K{k}/K6 x{s}": ci((s, k), (s, "6")) for s in (0, 1, 3) for k in "123"}}; print(n, t.index.get_level_values("group").nunique(), json.dumps(o[n]))
json.dump(o, open("/root/w/noise_eval.json", "w"), indent=1)
