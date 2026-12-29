# Route from regular motion to hyperchaos (start near the centre point) and bifurcation diagrams of all six states.
from common import *
from strm import *
b, e = 0.05, 0.02; th = threshold(b, e)
C0_ = np.array([.51, .495, .505, .004, -.003, .002])
A = np.linspace(0, .9, 700)
fig, axs = plt.subplots(3, 1, figsize=(W2, 4.6), sharex=True)
PP = np.array([[a, a, a, b, e] for a in A]); L = les_many(PP, np.tile(C0_, (len(A), 1)), 20000)
n = (L[:, :3] > .003).sum(1)
for a, k in zip(A, n):
    O = orbit(np.array([a, a, a, b, e]), C0_, 220, 3000)
    axs[0].scatter(np.full(220, a), O[:, 0], s=.25, lw=0, color=PLE[k], rasterized=True); axs[1].scatter(np.full(220, a), (O[:, 3] + .5) % 1 - .5, s=.25, lw=0, color=PLE[k], rasterized=True)
for j, c in enumerate((C1, C2, C3, C4, C5, C6)): axs[2].plot(A, L[:, j], color=c, lw=.8, label=rf"$\lambda_{j+1}$")
axs[2].legend(ncol=3, loc="upper left", frameon=False); axs[2].set_ylim(-1.6, 2.2)
for ax, y, t in zip(axs, ("$q_1$", "$p_1$", "exponents"), "abc"):
    ax.axvline(th, color="k", ls="--", lw=.7); ax.set_ylabel(y); ax.text(.985, .88, f"({t})", transform=ax.transAxes, ha="right")
axs[2].set_xlabel("$a_1=a_2=a_3=a$"); axs[2].set_xlim(0, .9)
h = [plt.Line2D([], [], marker="s", ls="", color=c, ms=5) for c in PLE]
fig.legend(h, ["regular", "chaos (1 positive)", "hyperchaos (2 positive)", "hyperchaos (3 positive)"], ncol=4, loc="upper center", frameon=False, bbox_to_anchor=(.53, 1.005))
fig.tight_layout(h_pad=.3, rect=(0, 0, 1, .965)); savefig(fig, "fig_route")
first = A[np.argmax(L[:, 0] > .003)]; f3 = A[np.argmax(n == 3)]; setnum(route_first=first, route_three=f3)
print("first positive at", first, "three at", f3, "threshold", th, "regular below th:", (n[A < th] == 0).mean(), "after:", np.bincount(n[A > th], minlength=4))

base = np.array([.3, .3, .3, .05, .02]); hi = [1, 1, 1, 1, .3]
fig, axs = plt.subplots(6, 5, figsize=(W2, 7.4), sharey=True, sharex="col")
for c in range(5):
    V = np.linspace(0, hi[c], 420); PP = np.tile(base, (len(V), 1)); PP[:, c] = V
    k = (les_many(PP, np.tile(C0_, (len(V), 1)), 12000)[:, :3] > .004).sum(1); print(PNAMES[c], np.bincount(k, minlength=4))
    X = np.empty((len(V), 110, 6))
    for i in range(len(V)): X[i] = orbit(PP[i], C0_, 110, 3000)
    X[:, :, 3:] = (X[:, :, 3:] + .5) % 1 - .5
    for r in range(6):
        ax = axs[r, c]; ax.scatter(np.repeat(V, 110), X[:, :, r] if r < 3 else X[:, :, r] + .5, s=.08, lw=0, c=np.repeat(np.array(PLE, object)[k], 110), rasterized=True)
        ax.set_xlim(0, hi[c]); ax.set_ylim(0, 1); ax.set_yticks([0, .5, 1])
        if c == 0: ax.set_ylabel("$%s$" % NAMES[r] if r < 3 else "$%s+0.5$" % NAMES[r])
    axs[5, c].set_xlabel("$%s$" % PNAMES[c]); axs[5, c].set_xticks([0, hi[c] / 2, hi[c]]); axs[5, c].set_xticklabels(["0", "%g" % (hi[c] / 2), "%g" % hi[c]])
fig.legend(h, ["regular", "chaos (1 positive)", "hyperchaos (2 positive)", "hyperchaos (3 positive)"], ncol=4, loc="upper center", frameon=False)
fig.tight_layout(h_pad=.25, w_pad=.5, rect=(0, 0, 1, .975)); savefig(fig, "fig_bif")
