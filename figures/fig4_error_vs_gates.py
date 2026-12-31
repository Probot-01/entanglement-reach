"""Figure 4: error on unseen groups against the two-qubit gates of the compiled gate. Run limits.py first."""
from common import *
L = json.load(open(os.path.join(HERE, "limits.json"))); C = json.load(open(os.path.join(ROOT, "folds_and_noise", "results", "cost.json"))); X = {k: C[k]["cz"] for k in "1236"}; print("CZ gates", X)
SETS = (("wheat", "Wheat", "s", "2", "black", "-"), ("sap", "Water use", "o", "1", "black", "--"), ("flux", "Carbon uptake", "^", "2", "black", "-."), ("fert", "Fertilizer", "D", "1", ".55", "-"), ("river", "River flow", "v", "2", ".55", "--"))
plt.rcParams.update({"font.size": 8, "axes.titlelocation": "center"}); fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.15), sharey=True)
for ax, net, title in ((axs[0], "tcn", "(a) Temporal network"), (axs[1], "linear", "(b) Linear readout")):
    for q, name, m, pick, c, ls in SETS:
        y = {k: L[f"{q} {net} {k}"][0] for k in "123"}; y["6"] = 1; ax.plot([X[k] for k in y], list(y.values()), ls, color=c, marker=m, ms=3.2, lw=.8, mfc="white", mew=.8, label=name); ax.plot([X[pick]], [y[pick]], marker=m, ms=4.2, color=c, ls="none")
    ax.axhline(1, color="black", lw=.5, ls=":"); ax.set_xticks(list(X.values()), [f"{X[k]}\n{'$K$=1' if k == '1' else k}" for k in X]); ax.set_title(title, fontsize=8, pad=3); ax.set_xlabel("Two-qubit gates, $K$", labelpad=1, fontsize=8); ax.tick_params(labelsize=7); ax.set_xlim(-2, 36)
axs[0].set_ylabel("Unseen error / full ring", fontsize=8); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, fontsize=6.4, handlelength=1.6, columnspacing=.7, handletextpad=.3)
fig.subplots_adjust(left=.125, right=.995, top=.92, bottom=.29, wspace=.07); save(fig, "fig4_error_vs_gates")
