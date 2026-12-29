# Uniformity of the states, separation of nearby orbits, and cycle lengths when the states are kept with B bits.
from common import *
from strm import *
from scipy.stats import chi2, norm
O = orbit(DEFAULT, X0, 1_000_000); n = len(O); rows = []
for j in range(6):
    v = O[:, j]; h = np.bincount((v * 1024).astype(int), minlength=1024); x2 = ((h - n / 1024) ** 2 / (n / 1024)).sum()
    r = max(abs(np.corrcoef(v[:-k], v[k:])[0, 1]) for k in range(1, 11)); rows.append(("$%s$" % NAMES[j], fmt(v.mean(), 4), fmt(v.var(), 5), fmt(x2, 1), fmt(chi2.sf(x2, 1023), 3), fmt(r, 4)))
C = np.corrcoef(O.T); setnum(max_cross=np.abs(C - np.eye(6)).max()); print(rows, "max cross", np.abs(C - np.eye(6)).max())
write_table("t_uniform", "Distribution of the six states over one orbit of a million steps.", "tab:uniform", ["State", "Mean", "Variance", "$\\chi^2$", "$p$-value", "Largest $|r|$, lags 1--10"], rows, "lrrrrr", "A uniform variable on $[0,1)$ has mean 0.5 and variance 0.08333. $\\chi^2$ uses 1,024 bins.")
fig, ax = plt.subplots(1, 2, figsize=(W2, 2.1))
for d, c in ((1e-6, C1), (1e-10, C2), (1e-15, C3)):
    y = X0.copy(); y[0] += d; D = np.abs((orbit(DEFAULT, X0, 14) - orbit(DEFAULT, y, 14) + .5) % 1 - .5).max(1); ax[0].semilogy(range(1, 15), D, "-o", ms=3, color=c, lw=.9, label="$10^{%d}$" % round(np.log10(d))); print(d, D)
ax[0].set_xlabel("step"); ax[0].set_xticks(range(2, 15, 2)); ax[0].set_ylabel("distance"); ax[0].legend(title="start distance", frameon=False); ax[0].set_title("(a)", fontsize=9)
h = np.histogram(O[:, 0], 100, (0, 1), density=True)[0]; h2 = np.histogram(O[:, 3], 100, (0, 1), density=True)[0]
ax[1].step(np.arange(100) / 100, h, color=C1, lw=.8, label="$q_1$"); ax[1].step(np.arange(100) / 100, h2, color=C2, lw=.8, label="$p_1$"); ax[1].set_ylim(0, 1.5); ax[1].set_xlim(0, 1); ax[1].legend(frameon=False, ncol=2); ax[1].set_xlabel("state value"); ax[1].set_ylabel("density"); ax[1].set_title("(b)", fontsize=9)
fig.tight_layout(); savefig(fig, "fig_separation")

@njit
def cyc(P, x0, B, cap):
    M = 2.0 ** B; x = np.floor(x0 * M) / M; y = x.copy(); pw = 1; lam = 0
    while True:                                  # Brent's cycle search
        if pw == lam: x = y.copy(); pw *= 2; lam = 0
        step(y, P); y = np.floor(y * M) / M; lam += 1
        if (x == y).all(): return lam
        if pw > cap: return -1
rng = np.random.default_rng(5); R = []
for B in (4, 5, 6, 7, 8):
    m = 60 if B < 7 else 20 if B == 7 else 8
    c = np.array([cyc(LO + (HI - LO) * rng.random(5), rng.random(6), B, 2 ** 28) for _ in range(m)]); exp_ = np.sqrt(np.pi / 8) * 2.0 ** (3 * B)
    R.append((B, 6 * B, m, f"{int(np.median(c)):,}", f"{exp_:,.0f}")); print(R[-1], (c < 0).sum(), flush=True)
write_table("t_cycles", "Median cycle length of the 6D-STRM when every state is cut to $B$ bits.", "tab:cycles", ["$B$", "State bits $6B$", "Runs", "Median cycle", "Random map"], R, "rrrrr", "Random parameters from the key domain and random starts. Random map: mean cycle length $\\sqrt{\\pi/8}\\,2^{3B}$ of a random function on the same number of states.")
