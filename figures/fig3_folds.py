"""Figure 3: grouped against random folds, from the stored cross-validation errors and the stored errors on unseen groups."""
from common import *
R = os.path.join(ROOT, "folds_and_noise", "results"); folds = {q: json.load(open(os.path.join(R, f"folds_{q}.json"))) for q in ("sap", "flux", "wheat", "fert", "barley")}
fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.15), layout="constrained", width_ratios=[1, 1, 1, 1.75])
for ax, q, title in zip(axs, ("sap", "flux", "fert"), ("(a) Water use", "(b) Carbon uptake", "(c) Fertilizer")):
    for m, st, k in (("group", "s-", dict(color="black", label="whole groups held out")), ("random", "o--", dict(color=GREY, mfc="white", label="random rows held out"))):
        y = np.mean([x[m]["cv"] for x in folds[q]], 0); print(q, m, np.round(y, 3)); ax.plot([1, 2, 3], y, st, ms=4.5, lw=1, **k)
    ax.set_xticks([1, 2, 3]); ax.set_xlim(.7, 3.3); ax.set_ylim(.33, .8); ax.set_title(title); ax.set_xlabel("Order r")
axs[0].set_ylabel("Held-out error / variance"); axs[1].set_yticklabels([]); axs[2].set_yticklabels([])
# (d): in each repeat, error of the circuit with the range named by grouped folds divided by that named by random folds (K = 1: smaller gate)
d = scores(); ax = axs[3]; rows = (("sap", "Water use"), ("flux", "Carbon uptake"), ("wheat", "Wheat"), ("fert", "Fertilizer"), ("barley", "Barley"))
for i, (q, _) in enumerate(rows):
    t = table(d, q); pick = {(x["name"], x["s"]): (str(x["group"]["pick"]), str(x["random"]["pick"])) for x in folds[q]}
    v = t.apply(lambda r: r[pick[(r.name[0], r.name[2])][0]] - r[pick[(r.name[0], r.name[2])][1]], axis=1); m, lo, hi = interval(v.groupby(["name", "group"]).mean()); print(f"{q:7s} grouped / random  {m:.3f} [{lo:.3f}, {hi:.3f}]")
    y = 4 - i; ax.plot([lo, hi], [y, y], "|-", color="black", lw=1, ms=5); ax.plot(m, y, "o", color="black", mfc="black" if hi < 1 else "white", ms=5); ax.text(1.04, y, f"{m:.3f}", va="center", fontsize=8.5)
ax.axvline(1, color="black", lw=.8, ls=DASH, zorder=0); ax.set_yticks(range(5), [r[1] for r in rows[::-1]]); ax.tick_params(axis="y", length=0); ax.set_xlim(.9, 1.08); ax.set_ylim(-.6, 4.6); ax.set_xticks([.9, .95, 1]); ax.set_xlabel("Unseen error, grouped / random pick"); ax.set_title("(d) What the choice of folds costs")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower left", ncol=2); save(fig, "fig3_folds")
