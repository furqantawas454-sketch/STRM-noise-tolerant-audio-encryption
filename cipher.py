# STRM-AC: a stereo 16-bit audio cipher that tolerates channel noise, lost packets and high-rate audio coding.
# Per frame (4096 audio words, that is 2048 stereo samples):
#   1. a whole-number gain per block of 128 words lifts quiet passages (exactly reversible);
#   2. 64 zero words (pilots) are appended, so that the receiver can measure the channel noise;
#   3. a keyed shuffle over all 4160 words;
#   4. c_i = (u_i + k_i) mod 2^16 with a keystream from the 6D-STRM.
# The frame seeds come from the key, a public nonce and a 128-bit tag that hashes the audio itself, so any change of
# the audio gives a new keystream. A small header carries the tag(s) and the encrypted gains and is authenticated.
import hashlib, hmac
import numpy as np
from numba import njit, prange
from strm import step, LO, HI

NA, NP = 4096, 64          # audio words and pilot words per frame
NW = NA + NP               # cipher words per frame
BL = 128; NB = NA // BL    # gain block length, gain blocks per frame
PK = 26000                 # largest value after the gain
WARM = 32
GAIN = np.floor(2 ** (np.arange(49) / 4) + 1e-9).astype(np.int64)      # 1, 1, 1, 1, 2, ..., 4096


def H(n, *parts):
    h = hashlib.shake_256()
    for p in parts: h.update(len(p).to_bytes(8, "little")); h.update(p)      # length prefix: no ambiguity
    return h.digest(n)


def b8(i): return int(i).to_bytes(8, "little")


def seeds(key, nonce, mode, tags, nfr):
    """Map parameters (nfr, 5) and start states (nfr, 6)."""
    U = np.empty((nfr, 11))
    for j in range(nfr):
        t = tags[0] if mode == "file" else tags[j]
        U[j] = (np.frombuffer(H(88, b"STRM-AC seed", mode.encode(), key, nonce, t, b8(j)), "<u8") >> np.uint64(11)) / 2.0 ** 53
    return LO + (HI - LO) * U[:, :5], U[:, 5:]


@njit(cache=True, parallel=True)
def _stream(P, S, n):
    out = np.empty((P.shape[0], n), np.int64)
    for f in prange(P.shape[0]):
        x = S[f].copy(); par = P[f]; i = 0; M = 2.0 ** 36
        for t in range(WARM): step(x, par)
        while i < n:
            step(x, par)
            for r in range(3):              # one word from q_{r+1} and p_{r+2}: bits 21-36 of both, added
                if i < n:
                    out[f, i] = (np.int64(np.floor(x[r] * M)) + np.int64(np.floor(x[3 + (r + 1) % 3] * M))) & 0xFFFF; i += 1
    return out


@njit(cache=True, parallel=True)
def _perm(W):
    out = np.empty(W.shape, np.int64)
    for f in prange(W.shape[0]):
        out[f] = np.argsort(W[f] * 8192 + np.arange(W.shape[1]))
    return out


def material(key, nonce, mode, tags, nfr, source="map"):
    """Keystream k, permutation and gain mask of every frame."""
    n = 2 * NW + NB
    if source == "map":
        W = _stream(*seeds(key, nonce, mode, tags, nfr), n)
    else:                                                       # ChaCha20 in place of the map (baseline)
        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
        W = np.empty((nfr, n), np.int64)
        for j in range(nfr):
            s = H(48, b"chacha", key, nonce, tags[0] if mode == "file" else tags[j], b8(j))
            W[j] = np.frombuffer(Cipher(algorithms.ChaCha20(s[:32], s[32:]), None).encryptor().update(bytes(2 * n)), "<u2")
    return W[:, :NW].astype(np.uint16), _perm(W[:, NW:2 * NW]), W[:, 2 * NW:] % 64


def frames(x):
    x = np.asarray(x, np.int16); x = x[:, None] if x.ndim == 1 else x
    n, ch = x.shape; nfr = max(1, -(-(n * ch) // NA)); v = np.zeros(nfr * NA, np.int16); v[:n * ch] = x.reshape(-1)
    return v.reshape(nfr, NA), n, ch


def make_tags(V, key, nonce, mode, n, ch):
    meta = b8(n) + b8(ch)
    if mode == "file": return [H(16, b"STRM-AC tag", b"file", key, nonce, meta, V.astype("<i2").tobytes())]
    return [H(16, b"STRM-AC tag", b"live", key, nonce, b8(j) + b8(ch), V[j].astype("<i2").tobytes()) for j in range(len(V))]


def block_gains(V, use=True):
    """Index of the largest gain that keeps the block within +-PK."""
    m = np.abs(V.astype(np.int64)).reshape(len(V), NB, BL).max(2)
    return np.searchsorted(GAIN, np.maximum(PK // np.maximum(m, 1), 1), side="right") - 1 if use else np.zeros((len(V), NB), int)


def encrypt(x, key, nonce, mode="file", gain=True, shuffle=True, source="map", tagged=True):
    """x: int16 (n, channels). The last four switches exist only for the ablation study and the baselines."""
    V, n, ch = frames(x); nfr = len(V)
    tags = make_tags(V, key, nonce, mode, n, ch) if tagged else [bytes(16)] * (1 if mode == "file" else nfr)
    k, pi, gm = material(key, nonce, mode, tags, nfr, source)
    gi = block_gains(V, gain); G = np.repeat(GAIN[gi], BL, 1)
    U = np.zeros((nfr, NW), np.int64); U[:, :NA] = V.astype(np.int64) * G
    if shuffle: U = np.take_along_axis(U, pi, 1)
    c = ((U + k) & 0xFFFF).astype(np.uint16)
    hdr = dict(nonce=nonce, mode=mode, n=n, ch=ch, tags=tags, gains=((gi + gm) % 64).astype(np.uint8))
    hdr["mac"] = macs(hdr, key)
    return dict(c=c, hdr=hdr, opt=(shuffle, source))


def macs(h, key):
    """Header authentication: one 128-bit code per file, or one per frame in live mode."""
    a = (b"STRM-AC header", key, h["nonce"], h["mode"].encode())
    if h["mode"] == "file": return [H(16, *a, b8(h["n"]), b8(h["ch"]), h["tags"][0], h["gains"].tobytes())]
    return [H(16, *a, b8(j), b8(h["ch"]), t, g.tobytes()) for j, (t, g) in enumerate(zip(h["tags"], h["gains"]))]


def to_wav(ct):
    """The cipher as a playable int16 signal with the channel count of the original."""
    ch = ct["hdr"]["ch"]; return (ct["c"].astype(np.int64) - 32768).astype(np.int16).reshape(-1, ch)


def from_wav(w, ct):
    v = np.zeros(ct["c"].size, np.int64); w = np.asarray(w, np.int64).reshape(-1)[:v.size]; v[:w.size] = w
    return dict(ct, c=((v + 32768) & 0xFFFF).astype(np.uint16).reshape(ct["c"].shape))


def mend(y, g, m, a, lim, sg, sr, wiener):
    """Repair of a stretch of audio. m: missing samples, a: samples that noise may have wrapped around."""
    from repair import fill, denoise
    if m.any() or a.any():
        z = fill(y, m | a, sr); alt = y - np.sign(y) * 65536 / g               # the other candidate value
        y = np.clip(np.where(m, z, np.where(a & (np.abs(alt - z) < np.abs(y - z)), alt, y)), -lim, lim)
    return denoise(y, sg / g, sr) if sg > 0 and wiener else y


def decrypt(ct, key, sr=44100, lost=None, repair=True, info=None, chunked=False):
    """lost: boolean array like ct['c'], True where the receiver knows that a word is missing.
    repair: True for the full repair, "wrap" to skip the noise filter, False for none.
    chunked: repair every frame with only the frame before and the frame after it, as in a live call."""
    h = ct["hdr"]; n, ch, mode = h["n"], h["ch"], h["mode"]; nfr = len(ct["c"]); shuffle, source = ct["opt"]
    if info is not None: info["header_ok"] = all(hmac.compare_digest(a, b) for a, b in zip(macs(h, key), h["mac"]))
    k, pi, gm = material(key, h["nonce"], mode, h["tags"], nfr, source)
    D = ((ct["c"].astype(np.int64) - k + 32768) & 0xFFFF) - 32768           # signed difference
    L = np.zeros(D.shape, bool) if lost is None else lost.copy()
    if shuffle:
        T = np.empty_like(D); np.put_along_axis(T, pi, D, 1); D = T
        T = np.empty_like(L); np.put_along_axis(T, pi, L, 1); L = T
    G = np.repeat(GAIN[np.minimum((h["gains"].astype(np.int64) - gm) % 64, 48)], BL, 1)
    ok = ~L[:, NA:]; sg = float(np.sqrt((D[:, NA:][ok].astype(float) ** 2).mean())) if ok.any() else 0.0   # noise from the pilots
    if info is not None: info["sigma"] = sg
    Y = D[:, :NA].astype(float)
    top = np.where(G > 1, PK, 32768)                                          # largest value the sender can produce
    amb = (np.abs(Y) > 65536 - top - (5 if sg < 4000 else 3) * sg) & ~L[:, :NA] if repair and sg > 0 else np.zeros(Y.shape, bool)
    Y = np.where(L[:, :NA], 0, Y) / G                                         # amb: noise may have wrapped these around
    y = Y.reshape(-1)[:n * ch].reshape(n, ch); g = G.reshape(-1)[:n * ch].reshape(n, ch); m = L[:, :NA].reshape(-1)[:n * ch].reshape(n, ch)
    a = amb.reshape(-1)[:n * ch].reshape(n, ch); lim = top.reshape(-1)[:n * ch].reshape(n, ch) / g
    if repair and not chunked: y = mend(y, g, m, a, lim, sg, sr, repair is True)
    elif repair:                                                              # live call: one frame at a time, with its two neighbours
        F = NA // ch; o = np.empty_like(y)
        for f in range(-(-n // F)):
            w = slice(max(f - 1, 0) * F, min((f + 2) * F, n)); b = f * F - w.start; past = D[max(f - 20, 0):f + 2, NA:][~L[max(f - 20, 0):f + 2, NA:]]
            sf_ = float(np.sqrt((past.astype(float) ** 2).mean())) if past.size else sg
            o[f * F:(f + 1) * F] = mend(y[w], g[w], m[w], a[w], lim[w], sf_, sr, repair is True)[b:b + F]
        y = o
    y = np.clip(np.rint(y), -32768, 32767).astype(np.int16)
    if info is not None:
        t = make_tags(frames(y)[0], key, h["nonce"], mode, n, ch); info["exact"] = [a == b for a, b in zip(t, h["tags"])]
    return y
