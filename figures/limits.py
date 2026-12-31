"""How much worse than full entanglement can a smaller range be? Added after the tests (post hoc), no new training.

Error of each range divided by that of K = 6 on unseen groups, with 95% intervals that resample the groups, and with intervals
that resample groups and training repeats. K = 1b is the unentangled gate of equal size. Writes limits.json."""
from common import *
CHOSEN = dict(wheat="2", sap="1", flux="2", fert="1b", river="2"); B = 10000; d = scores(); out = {}
def both(v):
    r = np.random.default_rng(0); g, R = v.shape; W = r.multinomial(g, np.ones(g) / g, B) / g; one = W @ v.mean(1); W = r.multinomial(g, np.ones(g) / g, B) / g; two = ((W @ v) * (r.multinomial(R, np.ones(R) / R, B) / R)).sum(1)
    return [float(np.exp(x)) for x in (v.mean(), *np.percentile(one, [2.5, 97.5]), *np.percentile(two, [2.5, 97.5]))]
print("dataset, readout, range: ratio [groups resampled] [groups and repeats resampled]")
for q, c in CHOSEN.items():
    for net in ("tcn", "linear"):
        t = table(d, q, net)
        for k in ("1", "1b", "2", "3"):
            if k in t: v = both((t[k] - t["6"]).unstack("rep").to_numpy()); out[f"{q} {net} {k}"] = v; print(f"{q:6s} {net:7s} {k:2s} {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}] [{v[3]:.3f}, {v[4]:.3f}]", "<- chosen by the input rule" if k == c else "")
json.dump(out, open(os.path.join(HERE, "limits.json"), "w"), indent=1)
