"""Figure 1: the gate and its entangling ranges. A drawing, no data."""
from common import *
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch
S = 1.12; LIGHT = "#E6E6E6"
fig = plt.figure(figsize=(6.9, 3.45)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 6.9); ax.set_ylim(0, 3.45); ax.axis("off")
def text(x, y, s, size=7.6, **k): ax.text(x, y, s, **{**dict(fontsize=size * S, ha="center", va="center", zorder=5), **k})
def box(x, y, w, h, s, fill="white", size=7): ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=fill, ec="black", lw=.8, zorder=3)); text(x, y, s, size)
def wire(x0, x1, y): ax.plot([x0, x1], [y, y], color="black", lw=.8, zorder=1)
def cnot(x, a, b):
    r = .062; k = dict(color="black", lw=1.1); ax.plot([x, x], [a, b], zorder=3, **k); ax.add_patch(Circle((x, a), .032, fc="black", ec="black", zorder=4)); ax.add_patch(Circle((x, b), r, fc="white", ec="black", lw=1.1, zorder=4))
    ax.plot([x - r, x + r], [b, b], zorder=5, **k); ax.plot([x, x], [b - r, b + r], zorder=5, **k)
def panel(x, y, s): text(x, y, s, 8.4, ha="left", fontweight="bold")

y = 2.72; panel(.1, 3.3, "(a) One qubit in one layer"); wire(.75, 3.55, y); text(.7, y, r"$|0\rangle$", 8, ha="right")
box(1.25, y, .95, .28, r"$R_Y(w_q\,2\arctan x_q)$"); box(2.1, y, .5, .28, r"$R_Z(\varphi_q)$", LIGHT); box(2.7, y, .5, .28, r"$R_Y(\theta_q)$", LIGHT); box(3.25, y, .46, .28, "CNOTs", size=6.9)
text(2.2, 2.4, "two layers; $x_q$ is encoded again in the second", 7, color="#555555")
panel(3.95, 3.3, "(b) Readout on the qubit's own input"); wire(3.95, 4.25, y); box(4.33, y, .27, .27, "")
a = np.linspace(.15 * np.pi, .85 * np.pi, 30); ax.plot(4.33 + .097 * np.cos(a), y - .054 + .108 * np.sin(a), color="black", lw=.8, zorder=4); ax.plot([4.33, 4.3975], [y - .054, y + .0756], color="black", lw=.8, zorder=4)
text(4.55, y, r"$m_q=\langle Z_q\rangle$", ha="left"); ax.add_patch(FancyArrowPatch((5.2, y), (5.42, y), arrowstyle="-|>", mutation_scale=8, lw=.8, color="black", shrinkA=0, shrinkB=0)); box(6.12, 2.725, 1.4, .45, "$(1+A_q)\\,x_q+T_q$", LIGHT, 7.8)
text(5.38, 2.35, r"$A_q=\tanh(v_{0q}m_q+b_{0q})$,  $T_q=\tanh(v_{1q}m_q+b_{1q})$", 6.9, color="#555555")
panel(.1, 2.02, "(c) Entangling range K: which qubits the CNOTs connect"); W = 1.2; gap = .19
for j, (K, note) in enumerate(((1, "no entanglement"), (2, "3 blocks of 2"), (3, "2 blocks of 3"), (6, "full ring"))):
    x = .25 + 1.72 * j; ys = [1.55 - gap * i for i in range(6)]
    for q in ys: wire(x, x + W, q)
    for b in range(0, 6, K):
        ax.add_patch(Rectangle((x + .12, ys[b + K - 1] - .075), W - .24, (K - 1) * gap + .15, fc=LIGHT, ec="black", lw=.7, zorder=0)); n = K if K > 2 else K - 1; step = (W - .42) / max(n - 1, 1)
        for i in range(n): cnot(x + (.21 + i * step if K > 2 else W / 2), ys[b + i], ys[b + (i + 1) % K])
    text(x + W / 2, 1.76, f"K = {K}", 7.8, fontweight="bold"); text(x + W / 2, ys[-1] - .2, note, 7, color="#555555")
save(fig, "fig1_ranges")
