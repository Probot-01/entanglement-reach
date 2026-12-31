"""Shared plot style, score loading and bootstrap intervals for the figure scripts."""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); GREY = "#666666"; DASH = (0, (4, 3))
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.3, "axes.labelsize": 9,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "legend.frameon": False, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlepad": 6, "pdf.fonttype": 42})

def save(fig, name):
    for e in ("pdf", "png"): fig.savefig(os.path.join(HERE, f"{name}.{e}"), dpi=400, facecolor="white")
    plt.close(fig); print("wrote", name)

def scores():
    """Errors of all trained models of the three field tests, models trained on 400 or 1,600 rows."""
    F = ("field_test_1/scores_final.csv.gz", "field_test_2/scores_final.csv.gz", "field_test_3_rivers/scores_river.csv.gz")
    d = pd.concat([pd.read_csv(os.path.join(ROOT, f), dtype={"kind": str, "group": str, "sub": str}, low_memory=False) for f in F]); d = d[d.n.isin([400, 1600])].copy(); d["l"] = np.log(d.mse); return d

def table(d, name, net="tcn", where="unseen"):
    """Mean log error per group, repeat and gate. Training sizes are averaged first, then the sites within a place."""
    q = d[(d.name.str.startswith("barley") if name == "barley" else d.name == name) & (d.net == net) & (d["where"] == where)]
    return q.groupby(["name", "group", "sub", "rep", "kind"]).l.mean().groupby(["name", "group", "rep", "kind"]).mean().unstack("kind")

def by_group(t): return t.groupby(["name", "group"]).mean()

def interval(v, B=10000):
    """Mean ratio with 95% bootstrap interval; v holds one mean log ratio per group."""
    v = np.asarray(v); r = np.random.default_rng(0); m = v[r.integers(0, len(v), (B, len(v)))].mean(1); return [float(np.exp(x)) for x in (v.mean(), *np.percentile(m, [2.5, 97.5]))]
