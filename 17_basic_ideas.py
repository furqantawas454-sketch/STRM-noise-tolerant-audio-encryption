# Basic ideas figure: shrinking against volume-preserving maps, and exclusive-or against addition under noise.
from common import *
rng = np.random.default_rng(5)
t = np.linspace(0, 2 * np.pi, 4000); r = np.sqrt(rng.random(4000))
fig, ax = plt.subplots(1, 3, figsize=(W2, 2.35), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
x, y = .1 + .12 * r * np.cos(t * 97), .12 * r * np.sin(t * 97); V = [(x, y)]
for _ in range(2): x, y = 1 - 1.4 * x * x + y, .3 * x; V.append((x, y))
q, p = .5 + .06 * r * np.cos(t * 97), .06 * r * np.sin(t * 97); S = [(q, p)]
for _ in range(2): p = p + 0.6 / (2 * np.pi) * np.sin(2 * np.pi * (q + .5)); q = q + p; S.append((q, p))
for a, O, tt in ((ax[0], V, "(a) volume shrinks"), (ax[1], S, "(b) volume is kept")):
    for k, c in ((0, C1), (1, C5), (2, C2)): a.plot(*O[k], ".", ms=.9, color=c, rasterized=True); a.plot([], [], "o", ms=4, color=c, label=f"step {k}")
    a.set_title(tt); a.set_xlabel("first variable"); a.legend(frameon=False, loc="upper left", handletextpad=.1, borderaxespad=.2)
ax[0].set_ylabel("second variable"); ax[0].set_ylim(-.3, 1.0); ax[1].set_ylim(-.16, .3)
n = np.arange(250); u = np.rint(9000 * np.sin(2 * np.pi * n / 125)).astype(int); k = rng.integers(0, 65536, 250); d = np.rint(rng.normal(0, 300, 250)).astype(int)
sg = lambda v: (v + 32768) % 65536 - 32768
ax[2].plot(n, sg(((((u % 65536) ^ k) + d) % 65536) ^ k), color=C5, lw=.6, label="exclusive-or"); ax[2].plot(n, sg((u + k + d - k) % 65536), color=C1, lw=1.2, label="addition")
ax[2].set_ylim(-34000, 48000); ax[2].set_yticks([-30000, 0, 30000]); ax[2].set_yticklabels(["-30k", "0", "30k"]); ax[2].legend(frameon=False, ncol=2, loc="upper center"); ax[2].set_title("(c) decrypted sine wave"); ax[2].set_xlabel("sample"); ax[2].set_ylabel("value")
fig.tight_layout(w_pad=.6); savefig(fig, "fig_basic")
