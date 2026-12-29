# Two common designs used for comparison. Both work on 16-bit words and are given the same receiver-side filling.
#   AES-CTR: c = p XOR k with a standard stream cipher.
#   XOR chain: frame shuffle, then forward and backward  c_i = p_i XOR c_{i-1} XOR k_i , the usual chaotic design.
import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cipher import frames, seeds, _stream, _perm, H, NA


def aes_ctr(x, key, nonce):
    V, n, ch = frames(x); u = V.reshape(-1).view(np.uint16)
    k = np.frombuffer(Cipher(algorithms.AES(key), modes.CTR(nonce)).encryptor().update(bytes(2 * u.size)), "<u2")
    return u ^ k, (k, n, ch)


def aes_ctr_dec(c, aux):
    k, n, ch = aux; return (c.reshape(-1) ^ k).view(np.int16)[:n * ch].reshape(n, ch)


def chain(x, key, nonce):
    V, n, ch = frames(x); u = V.view(np.uint16); nf = len(V)
    W = _stream(*seeds(key, nonce, "live", [bytes(16)] * nf, nf), 3 * NA); pi = _perm(W[:, :NA]); k = W[:, NA:].astype(np.uint16)
    c = np.take_along_axis(u, pi, 1); c = np.bitwise_xor.accumulate(c ^ k[:, :NA], axis=1)
    c = np.bitwise_xor.accumulate((c ^ k[:, NA:])[:, ::-1], axis=1)[:, ::-1]
    return c.copy(), (pi, k, n, ch)


def chain_dec(c, aux, lost=None):
    """Returns the audio and, if words are lost, the mask of audio words that depend on a lost word."""
    pi, k, n, ch = aux; nf = len(pi); c = c.reshape(nf, NA)
    d = c.copy(); d[:, :-1] ^= c[:, 1:]; d ^= k[:, NA:]; e = d.copy(); e[:, 1:] ^= d[:, :-1]; e ^= k[:, :NA]
    out = np.empty_like(e); np.put_along_axis(out, pi, e, 1); y = out.reshape(-1).view(np.int16)[:n * ch].reshape(n, ch)
    if lost is None: return y
    L = lost.reshape(nf, NA); a = L.copy(); a[:, :-1] |= L[:, 1:]; b = a.copy(); b[:, 1:] |= a[:, :-1]
    m = np.empty_like(b); np.put_along_axis(m, pi, b, 1); return y, m.reshape(-1)[:n * ch].reshape(n, ch)
