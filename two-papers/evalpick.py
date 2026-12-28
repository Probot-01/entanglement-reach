"""P2-a and P2-b, second half: unseen-group error of the K each picking method names in each repeat (saved scores, TCN). For K = 1 the smaller unentangled gate of the original runs is used."""
import json, os, numpy as np, pandas as pd
H = "../"; W = "/root/w/"
A = pd.read_csv(H + "part2-exp3/scores_final.csv.gz", dtype={"kind": str, "group": str, "sub": str}); C = pd.read_csv(H + "part2-exp5-fresh/scores_final.csv.gz", dtype={"kind": str, "group": str, "sub": str}); A = pd.concat([A[~A.name.str.startswith("maize")], C]); A = A[(A.net == "tcn") & A.kind.isin(list("1236"))]; A["l"] = np.log(A.mse); rng = np.random.default_rng(0)
raw = {n: [x for x in json.load(open(H + ("part2-exp5-fresh/pick_raw.json" if n in ("flux", "fert") else f"part2-exp3/prep/pick_{n}.json"))) if x["name"].startswith(n)] for n in ("wheat", "sap", "flux", "fert", "barley")}; F = {n: json.load(open(f"{W}folds_{n}.json")) for n in raw if os.path.exists(f"{W}folds_{n}.json")}
for n in F: assert all(a["pick"] == b["group"]["pick"] for a, b in zip(sorted(raw[n], key=lambda x: (x["name"], x["s"])), sorted(F[n], key=lambda x: (x["name"], x["s"])))), n
out = {}
for n in raw:
    a = A[A.name.str.startswith(n)]; un = a[a["where"] == "unseen"]; T = un.groupby(["name", "group", "sub", "rep", "kind"]).l.mean().groupby(["name", "group", "rep", "kind"]).mean().unstack("kind"); T["6"]   # sizes, then sites averaged
    v = un.drop_duplicates(["name", "n", "rep", "kind"]).assign(val=lambda d: d.val).pivot_table(index=["name", "n", "rep"], columns="kind", values="val"); valK = v.idxmin(axis=1); K = {"group": {(x["name"], x["s"]): str(x["pick"]) for x in raw[n]}}
    if n in F: K["random"] = {(x["name"], x["s"]): str(x["random"]["pick"]) for x in F[n]}
    res = {"votes_validation": {int(z): valK.xs(z, level="n").value_counts().sort_index().to_dict() for z in valK.index.unique("n")}}
    e = {}
    for m, k in K.items(): e[m] = T.apply(lambda r: r[k[(r.name[0], r.name[2])]], axis=1)
    Tn = un.groupby(["name", "n", "group", "sub", "rep", "kind"]).l.mean().groupby(["name", "n", "group", "rep", "kind"]).mean().unstack("kind"); q = Tn[Tn.index.get_level_values("n").isin([400, 1600])]; e["validation"] = q.apply(lambda r: r[valK[(r.name[0], r.name[1], r.name[3])]], axis=1).groupby(["name", "group", "rep"]).mean()
    e = pd.DataFrame(e); e["K6"] = q["6"].groupby(["name", "group", "rep"]).mean(); base = q.groupby(["name", "group", "rep"]).mean()
    for m, k in K.items(): e[m] = base.apply(lambda r: r[k[(r.name[0], r.name[2])]], axis=1)
    def ci(d, both=False):
        t = d.groupby(["group", "rep"]).mean().unstack("rep").to_numpy(); g = t.mean(1); b = g[rng.integers(0, len(g), (10000, len(g)))].mean(1); w = [t[rng.integers(0, len(t), len(t))][:, rng.integers(0, t.shape[1], t.shape[1])].mean() for _ in range(4000)]; return [round(float(np.exp(x)), 3) for x in (g.mean(), *np.percentile(b, [2.5, 97.5]), *np.percentile(w, [2.5, 97.5]))]
    for a1, b1 in (("group", "random"), ("group", "validation"), ("group", "K6"), ("random", "K6"), ("validation", "K6")):
        if a1 in e and b1 in e: res[f"{a1}/{b1}"] = ci(e[a1] - e[b1])
    out[n] = res; print(n, json.dumps(res), flush=True)
json.dump(out, open(W + "evalpick.json", "w"), indent=1)
