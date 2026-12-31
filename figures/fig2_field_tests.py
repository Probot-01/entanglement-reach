"""Figure 2: first two field tests, chosen range against full entanglement, from the stored errors on unseen groups."""
from common import *
d = scores(); names = []; fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.12), layout="constrained", width_ratios=[4.2, 1.15, 1.15]); ax = axs[0]
for i, (q, k, label) in enumerate((("sap", "1", "Water use\nK = 1"), ("wheat", "2", "Wheat\nK = 2"), ("barley", "3", "Barley\nK = 3"), ("flux", "2", "Carbon uptake\nK = 2"), ("fert", "1b", "Fertilizer\nK = 1"))):
    t = by_group(table(d, q)); v = (t[k] - t["6"]).values; m, lo, hi = interval(v); v = np.sort(v); print(f"{q:7s} K={k:2s} / K=6  {m:.3f} [{lo:.3f}, {hi:.3f}]  better in {(v < 0).sum()} of {len(v)}")
    ax.fill_between([i - .41, i + .41], lo, hi, color="#D5D5D5", lw=0); ax.plot([i - .41, i + .41], [m, m], color="black", lw=1.4); ax.scatter(np.linspace(i - .36, i + .36, len(v)), np.exp(v), s=9 if len(v) < 100 else 6, color="white", ec="black", lw=.6, zorder=3)
    ax.text(i, 1.25, f"{m:.3f}\n[{lo:.3f}, {hi:.3f}]", ha="center", va="bottom", fontsize=7.8, linespacing=1.25); names.append(label)
ax.set_xticks(range(5), names, fontsize=8); ax.axhline(1, color="black", lw=.8, ls=DASH, zorder=0); ax.axvline(2.5, color="#888888", lw=.6); ax.set_ylim(.48, 1.44); ax.set_yticks([.5, .6, .7, .8, .9, 1, 1.1, 1.2]); ax.tick_params(axis="x", length=0); ax.spines["bottom"].set_visible(False)
ax.set_ylabel("Error, picked K / K = 6"); ax.set_title("(a) Each unseen group: first test (left), second test (right)")
for ax, q, one, title in ((axs[1], "sap", "1", "(b) Water use"), (axs[2], "flux", "1b", "(c) Carbon uptake")):
    for where, c, m, fill, ls in (("familiar", GREY, "o", "white", "--"), ("unseen", "black", "s", "black", "-")):
        t = by_group(table(d, q, where=where)); r = {k: float(np.exp((t[k] - t["6"]).mean())) for k in t}; y = [r[one], r["2"], r["3"], 1]; print(q, where, np.round(y, 3)); ax.plot(range(4), y, color=c, marker=m, ms=4.5, mfc=fill, ls=ls, lw=1)
        j = int(np.argmin(y)); ax.scatter([j], [y[j]], s=85, fc="none", ec=c, lw=1, zorder=4)
        if one == "1b": ax.plot([0], [r["1"]], "x", color=c, ms=5, mew=1.1)
    ax.axhline(1, color="black", lw=.8, ls=DASH, zorder=0); ax.set_xticks(range(4), ["1", "2", "3", "6"]); ax.set_xlabel("Entangling range K"); ax.set_ylim(.9, 1.06); ax.set_yticks([.9, .95, 1, 1.05]); ax.set_title(title)
h = [axs[1].plot([], [], color=GREY, ls="--", lw=1, marker="o", mfc="white", ms=4.5)[0], axs[1].plot([], [], color="black", lw=1, marker="s", ms=4.5)[0], axs[1].plot([], [], "x", color="black", ms=5, mew=1.1)[0]]
fig.legend(h, ["Familiar groups, unseen rows", "Unseen groups", "Smaller K = 1 gate"], loc="outside lower right", ncol=3, handlelength=1.6, columnspacing=1.2); save(fig, "fig2_field_tests")
