# Receiver-side repair: filling lost samples and removing the residual channel noise. Neither step needs the key.
import numpy as np


def _win(sr): return 1024 if sr >= 32000 else 512 if sr >= 16000 else 256


def _stft(x, W):
    h = W // 4; w = np.hanning(W + 1)[:-1]; p = np.pad(x, (W, W + (-len(x)) % h))
    i = np.arange(0, len(p) - W + 1, h)[:, None] + np.arange(W)[None]
    return np.fft.rfft(p[i] * w, axis=1), i, w, len(p)


def _istft(Z, i, w, N, n, W):
    f = np.fft.irfft(Z, W, axis=1) * w
    o = np.bincount(i.ravel(), f.ravel(), N); d = np.bincount(i.ravel(), np.tile(w * w, len(i)), N)
    return (o / np.maximum(d, 1e-9))[W:W + n]


def fill(y, m, sr, iters=40):
    """Fill the samples marked in m: linear interpolation, then iterative thresholding of the spectrum."""
    y = y.copy(); W = _win(sr); t = np.arange(len(y))
    for c in range(y.shape[1]):
        b = m[:, c]
        if not b.any() or b.all(): continue
        x = y[:, c].copy(); x[b] = np.interp(t[b], t[~b], x[~b])
        Z, i, w, N = _stft(x, W); top = np.abs(Z).max(1, keepdims=True)
        for r in range(iters):
            Z = _stft(x, W)[0]; th = top * 10 ** (-(10 + 50 * r / (iters - 1)) / 20)
            x[b] = _istft(np.where(np.abs(Z) > th, Z, 0), i, w, N, len(x), W)[b]
        y[:, c] = x
    return y


def denoise(y, sd, sr):
    """Wiener filter. sd: standard deviation of the (white) noise at every sample, known from pilots and gains."""
    W = _win(sr); o = np.empty_like(y)
    for c in range(y.shape[1]):
        Z, i, w, N = _stft(y[:, c], W); v = np.pad(sd[:, c] ** 2, (W, N - W - len(y)), mode="edge")
        Nz = (v[i] * w * w).sum(1, keepdims=True); P = np.abs(Z) ** 2
        Q = np.pad(P, 1, mode="edge"); S = sum(Q[1 + a:Q.shape[0] - 1 + a, 1 + b:Q.shape[1] - 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9
        o[:, c] = _istft(Z * np.maximum(1 - Nz / np.maximum(S, 1e-12), 0.03), i, w, N, len(y), W)
    return o
