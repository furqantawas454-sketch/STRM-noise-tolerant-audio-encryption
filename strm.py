# The six-dimensional symplectic twist ring map (6D-STRM), its Jacobian and its Lyapunov exponents.
#   p_i' = p_i + a_i s(q_i) + e [ s(q_{i+1} - q_i) - s(q_i - q_{i-1}) ]   (mod 1)     kick
#   q_i' = q_i + p_i' + b s(p_i')                                          (mod 1)     twist
# with i = 1, 2, 3 on a ring and s(u) = sin(2 pi u). The sine is computed with additions and multiplications only,
# so every machine that follows IEEE 754 gets the same bits.
# State order: q1 q2 q3 p1 p2 p3. Parameter order: a1 a2 a3 b e.
import numpy as np
from math import factorial, pi
from numba import njit, prange

DEFAULT = np.array([20.0, 30.0, 40.0, 2.0, 0.5])
X0 = np.array([0.12, 0.34, 0.56, 0.21, 0.43, 0.65])
NAMES = ["q_1", "q_2", "q_3", "p_1", "p_2", "p_3"]
PNAMES = ["a_1", "a_2", "a_3", "b", "e"]
# Taylor coefficients of sin(2 pi u) in odd powers of u, up to degree 23
CO = np.array([(-1) ** k * (2 * pi) ** (2 * k + 1) / factorial(2 * k + 1) for k in range(12)])
C_ = tuple(float(c) for c in CO)


@njit(cache=True, inline="always")
def s(u):
    u = u - np.floor(u + 0.5)              # to [-1/2, 1/2)
    if u > 0.25: u = 0.5 - u               # to [-1/4, 1/4]
    elif u < -0.25: u = -0.5 - u
    t = u * u; r = C_[11]
    r = r * t + C_[10]; r = r * t + C_[9]; r = r * t + C_[8]; r = r * t + C_[7]; r = r * t + C_[6]
    r = r * t + C_[5]; r = r * t + C_[4]; r = r * t + C_[3]; r = r * t + C_[2]; r = r * t + C_[1]; r = r * t + C_[0]
    return r * u


@njit(cache=True, inline="always")
def cosine(u): return s(u + 0.25)


@njit(cache=True, inline="always")
def fr(v): return v - np.floor(v)


@njit(cache=True, inline="always")
def step(x, P):
    """One iteration in place."""
    q1, q2, q3 = x[0], x[1], x[2]
    d12 = s(q2 - q1); d23 = s(q3 - q2); d31 = s(q1 - q3)
    p1 = fr(x[3] + P[0] * s(q1) + P[4] * (d12 - d31))
    p2 = fr(x[4] + P[1] * s(q2) + P[4] * (d23 - d12))
    p3 = fr(x[5] + P[2] * s(q3) + P[4] * (d31 - d23))
    x[0] = fr(q1 + p1 + P[3] * s(p1)); x[1] = fr(q2 + p2 + P[3] * s(p2)); x[2] = fr(q3 + p3 + P[3] * s(p3))
    x[3] = p1; x[4] = p2; x[5] = p3


@njit(cache=True)
def orbit(P, x0, n, tr=0):
    x = x0.copy(); out = np.empty((n, 6))
    for i in range(tr): step(x, P)
    for i in range(n):
        step(x, P); out[i] = x
    return out


@njit(cache=True)
def kick_matrix(q, P):
    """A = d(kick)/dq, a symmetric matrix."""
    T = 2 * np.pi; A = np.zeros((3, 3))
    for i in range(3):
        j = (i + 1) % 3
        c = T * P[4] * cosine(q[j] - q[i])
        A[i, i] += T * P[i] * cosine(q[i]) - c; A[j, j] -= c; A[i, j] += c; A[j, i] += c
    return A


@njit(cache=True)
def les(P, x0, n, tr=500):
    """All six Lyapunov exponents (tangent vectors re-orthogonalised at every step)."""
    x = x0.copy(); Q = np.eye(6); S = np.zeros(6); T = 2 * np.pi
    for i in range(tr): step(x, P)
    for i in range(n):
        A = kick_matrix(x[:3], P); step(x, P)
        V = np.empty((6, 6))
        for k in range(6):
            for r in range(3):
                V[3 + r, k] = Q[3 + r, k] + A[r, 0] * Q[0, k] + A[r, 1] * Q[1, k] + A[r, 2] * Q[2, k]
            for r in range(3):
                V[r, k] = Q[r, k] + (1 + P[3] * T * cosine(x[3 + r])) * V[3 + r, k]
        for k in range(6):                      # modified Gram-Schmidt, applied twice for accuracy
            for rep in range(2):
                for m in range(k):
                    d = 0.0
                    for r in range(6): d += V[r, k] * V[r, m]
                    for r in range(6): V[r, k] -= d * V[r, m]
                if rep == 0:
                    nr = 0.0
                    for r in range(6): nr += V[r, k] ** 2
                    nr = np.sqrt(nr); S[k] += np.log(nr)
                    for r in range(6): V[r, k] /= nr
        for k in range(6):
            nr = 0.0
            for r in range(6): nr += V[r, k] ** 2
            nr = np.sqrt(nr)
            for r in range(6): V[r, k] /= nr
        Q = V
    return S / n


@njit(cache=True, parallel=True)
def les_many(PP, XX, n, tr=500):
    out = np.empty((PP.shape[0], 6))
    for i in prange(PP.shape[0]): out[i] = les(PP[i], XX[i], n, tr)
    return out


def threshold(b, e):
    """Gain a below which the centre point q = (1/2, 1/2, 1/2), p = 0 is stable when a1 = a2 = a3 = a."""
    return 2 / (pi * (1 + 2 * pi * b)) - 3 * e


# key domain
LO = np.array([10, 10, 10, 1.0, 0.1]); HI = np.array([100, 100, 100, 5.0, 1.0])

if __name__ == "__main__":
    import time
    u = np.linspace(-2, 2, 100001); f = np.array([s(v) for v in u]); print("sine error", np.abs(f - np.sin(2 * pi * u)).max())
    print("LE default", les(DEFAULT, X0, 20000)); t = time.time()
    rng = np.random.default_rng(1); PP = LO + (HI - LO) * rng.random((2000, 5)); L = les_many(PP, rng.random((2000, 6)), 3000)
    print("domain: min l3 %.3f, max |sum| %.1e, l1+l6 max %.1e, %.1fs" % (L[:, 2].min(), abs(L.sum(1)).max(), abs(L[:, 0] + L[:, 5]).max(), time.time() - t))
    for a in (0.40, 0.42, 0.43, 0.45):       # threshold check with b = .05, e = .02
        P = np.array([a, a, a, .05, .02]); x = np.array([.5, .5, .5, 0, 0, 0.]) + 1e-6 * rng.standard_normal(6)
        O = orbit(P, x, 20000); dev = np.abs((O - np.array([.5, .5, .5, 0, 0, 0]) + .5) % 1 - .5).max()
        print("a", a, "threshold %.4f" % threshold(.05, .02), "largest distance %.2e" % dev)
