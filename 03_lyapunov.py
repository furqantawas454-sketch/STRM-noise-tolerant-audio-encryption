# All six Lyapunov exponents against each parameter, the share of regular starts, and lambda_3 over parameter planes.
from common import *
from strm import *
rng = np.random.default_rng(4)
hi = [100, 100, 100, 5, 1]; fig, axs = plt.subplots(2, 3, figsize=(W2, 4.0)); axs = axs.ravel(); mn = []
for c in range(5):
    V = np.linspace(0, hi[c], 401); PP = np.tile(DEFAULT, (len(V), 1)); PP[:, c] = V; L = les_many(PP, rng.random((len(V), 6)), 6000); mn.append(L[:, 2].min())
    for j, co in enumerate((C1, C2, C3, C4, C5, C6)): axs[c].plot(V, L[:, j], color=co, lw=.8, label=rf"$\lambda_{j+1}$")
    axs[c].axhline(0, color="0.5", lw=.5); axs[c].set_xlabel("$%s$" % PNAMES[c]); axs[c].set_xlim(0, hi[c]); axs[c].set_title("(%s)" % "abcde"[c], fontsize=9)
    print(PNAMES[c], "min l3 %.3f" % L[:, 2].min(), "at", V[L[:, 2].argmin()])
axs[0].set_ylabel("exponents"); axs[3].set_ylabel("exponents"); setnum(sweep_min_l3=min(mn))
G = np.concatenate([np.linspace(0, .1, 11), np.linspace(.12, .6, 25)]); cnt = np.zeros((len(G), 4)); M = 400
for i, a in enumerate(G):
    k = (les_many(np.tile([a, a, a, .05, .02], (M, 1)), rng.random((M, 6)), 8000)[:, :3] > .004).sum(1); cnt[i] = np.bincount(k, minlength=4) / M
axs[5].stackplot(G, *cnt.T, colors=PLE); axs[5].set_xlim(0, .3); axs[5].set_ylim(0, 1); axs[5].set_xlabel("$a_1=a_2=a_3$"); axs[5].set_ylabel("share of starts"); axs[5].set_title("(f)", fontsize=9)
for g, c in zip(G, cnt): print("a %.2f" % g, c)
setnum(all3_from=float(G[np.argmax([(cnt[i:, 3] == 1).all() for i in range(len(G))])]))
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, ncol=6, loc="upper center", frameon=False, bbox_to_anchor=(.36, 1.005))
fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in PLE], ["0", "1", "2", "3 positive"], ncol=4, loc="upper center", frameon=False, bbox_to_anchor=(.83, 1.005), handlelength=1, columnspacing=.9)
fig.tight_layout(h_pad=.6, w_pad=.6, rect=(0, 0, 1, .95)); savefig(fig, "fig_le")

pl = [(0, 1, 0, 100), (0, 3, 0, 100), (3, 4, 0, 5), (0, 4, 0, 100)]; fig = plt.figure(figsize=(W2, 5.6)); n = 41
for t, (u, v, *_) in enumerate(pl):
    U, V = np.meshgrid(np.linspace(0, hi[u], n), np.linspace(0, hi[v], n)); PP = np.tile(DEFAULT, (n * n, 1)); PP[:, u] = U.ravel(); PP[:, v] = V.ravel()
    Z = les_many(PP, rng.random((n * n, 6)), 2500)[:, 2].reshape(n, n); ax = fig.add_subplot(2, 2, t + 1, projection="3d")
    sf_ = ax.plot_surface(U, V, Z, cmap="cividis", lw=0, rcount=n, ccount=n); ax.contourf(U, V, Z, 12, zdir="z", offset=0, cmap="cividis", alpha=.8)
    style3d(ax, "$%s$" % PNAMES[u], "$%s$" % PNAMES[v], r"$\lambda_3$", 9); ax.set_zlim(0, None); ax.view_init(26, -125); ax.set_title("(%s)" % "abcd"[t], fontsize=9, pad=-2); ax.tick_params(labelsize=7)
    print("plane", PNAMES[u], PNAMES[v], "min l3 %.3f" % Z.min(), "share>0 %.4f" % (Z > 0).mean())
fig.subplots_adjust(.02, .04, .95, .96, .1, .1); savefig(fig, "fig_le3d")
