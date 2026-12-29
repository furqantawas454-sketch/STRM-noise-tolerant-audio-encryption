# Spectral entropy, permutation entropy and C0 over the a1-a2 plane, the 0-1 test, and sample entropy of several maps.
from common import *
from strm import *
from math import factorial
def SE(X):
    P = np.abs(np.fft.rfft(X - X.mean(0), axis=0)) ** 2; P = P[1:] / P[1:].sum(0); return -(P * np.log(P + 1e-300)).sum(0) / np.log(len(P))
def PE(X, m=5):
    N = len(X) - m + 1; idx = np.argsort(np.stack([X[i:i + N] for i in range(m)]), 0); code = np.zeros((N, X.shape[1]), np.int64)
    for i in range(m): code = code * m + idx[i]
    o = []
    for j in range(X.shape[1]): c = np.unique(code[:, j], return_counts=True)[1] / N; o.append(-(c * np.log(c)).sum() / np.log(factorial(m)))
    return np.array(o)
def C0(X, r=5.):
    X = X - X.mean(0); F = np.fft.fft(X, axis=0); A = np.abs(F) ** 2; Y = np.fft.ifft(np.where(A > r * A.mean(0), F, 0), axis=0).real
    return ((X - Y) ** 2).sum(0) / (X ** 2).sum(0)
def sampen(x, m=2, r=.2):
    r *= x.std(); N = len(x)
    def cnt(k):
        T = np.stack([x[i:N - k + i + 1] for i in range(k)], 1)[:N - m]; return sum((np.abs(T[i + 1:] - T[i]).max(1) <= r).sum() for i in range(len(T) - 1))
    B, A = cnt(m), cnt(m + 1); return -np.log(A / B)
def K01(x, nc=40):
    g = np.random.default_rng(0); x = x - x.mean(); N = len(x); n = np.arange(1, N // 10); o = []; t = np.arange(1, N + 1)
    for c in g.uniform(np.pi / 5, 4 * np.pi / 5, nc):
        p, q = np.cumsum(x * np.cos(c * t)), np.cumsum(x * np.sin(c * t)); o.append(np.corrcoef(n, [((p[j:] - p[:-j]) ** 2 + (q[j:] - q[:-j]) ** 2).mean() for j in n])[0, 1])
    return np.median(o)
G = 36; U, V = np.meshgrid(np.linspace(0, 20, G), np.linspace(0, 20, G)); X = np.empty((4000, G * G))
for i in range(G * G): X[:, i] = orbit(np.array([U.ravel()[i], V.ravel()[i], 40, 2, .5]), X0, 4000, 500)[:, 0]
fig = plt.figure(figsize=(W2, 2.5))
for t, (k, f) in enumerate((("SE", SE), ("PE", PE), ("C_0", C0))):
    Z = f(X); setnum(**{f"cx{k[0]}_min": Z.min(), f"cx{k[0]}_mean": Z.mean()}); print(k, Z.min(), Z.mean(), Z.max()); ax = fig.add_subplot(1, 3, t + 1, projection="3d")
    ax.plot_surface(U, V, Z.reshape(G, G), cmap="cividis", vmin=.85, vmax=1.02, lw=0, rcount=G, ccount=G); style3d(ax, "$a_1$", "$a_2$", ""); ax.set_zlim(.8, 1); ax.view_init(24, -55); ax.set_title(f"({'abc'[t]}) ${k}$" if t == 2 else f"({'abc'[t]}) {k}", fontsize=9, pad=-2); ax.tick_params(labelsize=7)
    ax.set_xticks([0, 10, 20]); ax.set_yticks([0, 10, 20]); ax.set_zticks([.8, .85, .9, .95, 1]); ax.set_zticklabels(["0.80", "0.85", "0.90", "0.95", "1.00"]); ax.tick_params(axis="z", pad=1)
fig.subplots_adjust(0, .04, .95, .93, .14); savefig(fig, "fig_complexity")
S0 = np.array([.51, .495, .505, .004, -.003, .002])
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.0), sharey=True); A1 = np.linspace(.02, .9, 45); A2 = np.linspace(1, 100, 50)
k1 = np.array([K01(orbit(np.array([a, a, a, .05, .02]), S0, 3000, 500)[::2, 0]) for a in A1]); k2 = np.array([K01(orbit(np.array([a, 30, 40, 2, .5]), X0, 3000)[:, 0]) for a in A2])
for ax, A, k, t in zip(axs, (A1, A2), (k1, k2), "ab"): ax.plot(A, k, "-o", color=C1, ms=2.4, lw=.8); ax.axhline(1, color="0.6", lw=.5, ls="--"); ax.set_ylim(-.15, 1.12); ax.set_title(f"({t})", fontsize=9)
axs[0].axvline(threshold(.05, .02), color="k", ls="--", lw=.7); axs[0].set_xlabel("$a_1=a_2=a_3$"); axs[1].set_xlabel("$a_1$"); axs[0].set_ylabel("$K$"); fig.tight_layout(); savefig(fig, "fig_01test")
setnum(K_min=k2.min(), K_low=np.abs(k1[A1 < .35]).max()); print("K dom min", k2.min(), "K low", k1.round(2))
n = 3000
def run(f, x, tr=500):
    o = []
    for i in range(n + tr):
        x = f(*x); o.append(x[0])
    return np.array(o[tr:])
P = np.pi
rows = [("Logistic map \\cite{may1976}", "1D", run(lambda x: (4 * x * (1 - x),), (.31,))), ("H\\'enon map \\cite{henon1976}", "2D", run(lambda x, y: (1 - 1.4 * x * x + y, .3 * x), (.1, .1))),
 ("2D-SLMM \\cite{hua2015slmm}", "2D", run(lambda x, y: (lambda u: (u, 1 * (np.sin(P * u) + 3) * y * (1 - y)))(1 * (np.sin(P * y) + 3) * x * (1 - x)), (.3, .4))),
 ("2D-LSCM \\cite{hua2018lscm}", "2D", run(lambda x, y: (lambda u: (u, np.sin(P * (4 * .99 * y * (1 - y) + .01 * np.sin(P * u)))))(np.sin(P * (4 * .99 * x * (1 - x) + .01 * np.sin(P * y)))), (.3, .4))),
 ("Standard map, $K=6.9$ \\cite{chirikov1979}", "2D", run(lambda q, p: (lambda v: ((q + v) % 1, v))((p + 6.9 / (2 * P) * np.sin(2 * P * q)) % 1), (.3, .4))),
 ("\\textbf{6D-STRM (proposed)}", "6D", orbit(DEFAULT, X0, n)[:, 0])]
g = np.random.default_rng(1); T = [(a, d, fmt(SE(x[:, None])[0], 3), fmt(PE(x[:, None])[0], 3), fmt(sampen(x), 3)) for a, d, x in rows + [("Uniform random numbers", "--", g.random(n))]]
write_table("t_sampen", "Complexity of the 6D-STRM and of well-known maps. Higher values mean a less regular signal.", "tab:sampen", ["Map", "Dim.", "SE", "PE", "SampEn"], T[:-1] + ["MID", T[-1]], "llrrr", "First state variable, 3,000 values. SampEn with $m=2$ and $r=0.2$ standard deviations. The last row is the reference for a random signal.")
print(T)
