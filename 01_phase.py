# Phase portraits: the synchronised plane at four gains, and the (q1, q2, q3) and (p1, p2, p3) clouds.
from common import *
from strm import *

b, e = 0.05, 0.02; th = threshold(b, e); setnum(threshold=th)
fig, axs = plt.subplots(1, 4, figsize=(W2, 2.0), sharey=True); rng = np.random.default_rng(2)
cm = plt.get_cmap("viridis")
for t, (ax, a) in enumerate(zip(axs, (0.03, 0.12, 0.30, 0.60))):
    st = [(0.5 + d, 0.0) for d in np.linspace(0.01, 0.49, 22)] + [(u, v) for u, v in rng.random((22, 2))]
    for i, (q, p) in enumerate(st):
        O = orbit(np.array([a, a, a, b, e]), np.array([q, q, q, p, p, p]), 1200)
        ax.scatter(O[:, 0], (O[:, 3] + .5) % 1 - .5, s=.22, lw=0, color=cm(.9 * i / len(st)), rasterized=True)
    ax.set_xlim(0, 1); ax.set_ylim(-.5, .5); ax.set_title(f"({'abcd'[t]}) $a={a:.2f}$", fontsize=9); ax.set_xlabel("$q$"); ax.set_xticks([0, .5, 1])
axs[0].set_ylabel("$p$"); fig.tight_layout(w_pad=0.5); savefig(fig, "fig_plane")

fig = plt.figure(figsize=(W2, 2.5))
for t, (a, ttl) in enumerate(((0.10, "$a=0.1$, near the centre"), (0.60, "$a=0.6$, same start"), (None, "key domain"))):
    ax = fig.add_subplot(1, 3, t + 1, projection="3d")
    P = DEFAULT if a is None else np.array([a, a * 1.1, a * 1.2, b, e])
    x = X0 if a is None else np.array([.58, .43, .54, 0.02, 0.0, -0.03]); O = orbit(P, x, 6000)
    ax.scatter(O[:, 0], O[:, 1], O[:, 2], s=(6 if t == 0 else 2.2), c=O[:, 3], cmap="cividis", lw=0, rasterized=True)
    style3d(ax, "$q_1$", "$q_2$", "$q_3$"); lo, h = (.36, .64) if t == 0 else (0, 1); ax.set_xlim(lo, h); ax.set_ylim(lo, h); ax.set_zlim(lo, h)
    for A in (ax.xaxis, ax.yaxis, ax.zaxis): A.set_ticks([.4, .5, .6] if t == 0 else [.2, .5, .8])
    ax.set_title(f"({'abc'[t]}) {ttl}", fontsize=8.5, pad=-2); ax.view_init(22, -55)
    print(ttl, les(P, x, 20000).round(4))
fig.subplots_adjust(0, .05, .93, .93, .24); savefig(fig, "fig_cloud")
