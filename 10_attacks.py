# Special signals, the chosen-audio attack with and without the audio tag, and tests of the raw keystream.
from scipy.stats import chi2
from common import *
from cipher import *
from cipher import _stream
rows = []
for cid in ("SG1", "SG2", "SG3", "SG4", "SG5", "SG6"):
    x, sr = load(cid); a = to_wav(encrypt(x, KB, NB16)); n2 = bytes([NB16[0] ^ 1]) + NB16[1:]; b = to_wav(encrypt(x, KB, n2)); m, sd = expected_entropy16(a.size)
    rows.append([cid, TESTSET[cid]["desc"].split(" (")[0].split(",")[0], fmt(entropy16(a)), fmt(chi2.sf(chi2_16(a), 65535), 3), fmt(corr_adjacent(a)), fmt(corr_lr(a)), fmt(nscr_uaci(a, b)[0])]); print(rows[-1])
setnum(SGent=m); write_table("t_special", "Cipher statistics for six generated signals.", "tab:special", ["ID", "Signal", "$H_{16}$", "$\\chi^2$ $p$-value", "Adjacent", "L--R", "NSCR, new nonce (\\%)"], rows, "llrrrrr", f"A random signal of this length has a mean 16-bit entropy of {m:.4f}. The last column compares two nonces that differ in one bit.")
z = load("SG1")[0]; g = np.random.default_rng(8); M = 1000
p = np.array([chi2.sf(chi2_16(to_wav(encrypt(z, KB, t.to_bytes(16, "little")))), 65535) for t in range(M)]); q = np.array([chi2.sf(chi2_16(g.integers(-32768, 32768, a.size)), 65535) for t in range(M)])
setnum(ChiFail=100 * (p < .05).mean(), ChiP=p.mean(), ChiFailRnd=100 * (q < .05).mean()); print("silence, 1000 nonces: fail %.1f%%, mean p %.3f; random numbers %.1f%%, %.3f" % (100 * (p < .05).mean(), p.mean(), 100 * (q < .05).mean(), q.mean()))

# --- chosen-audio attack under a repeated nonce. The attacker knows the design and has an encryption box, not the key.
def attack(target, tagged):
    n, ch = target.shape; ct = encrypt(target, KB, NB16, tagged=tagged); nf = len(ct["c"]); V = np.zeros(nf * NA, np.int16)
    box = lambda v: encrypt(v[:n * ch].reshape(n, ch), KB, NB16, tagged=tagged)
    z = box(V); k = z["c"].astype(np.int64)                                                       # silence shows the keystream
    r = np.tile(8192 + np.arange(NA), nf).astype(np.int16); r[n * ch:] = 0; u = (box(r)["c"].astype(np.int64) - k) & 0xFFFF   # a ramp shows the shuffle
    gm = (z["hdr"]["gains"].astype(np.int64) - block_gains(V.reshape(nf, NA))) % 64                    # and the gain mask
    R = r.reshape(nf, NA).astype(np.int64) * np.repeat(GAIN[block_gains(r.reshape(nf, NA))], BL, 1)
    G = np.repeat(GAIN[np.minimum((ct["hdr"]["gains"].astype(np.int64) - gm) % 64, 48)], BL, 1); D = ((ct["c"].astype(np.int64) - k + 32768) & 0xFFFF) - 32768; o = np.zeros((nf, NA))
    for f in range(nf):
        s = np.argsort(R[f]); pos = np.minimum(np.searchsorted(R[f][s], u[f]), NA - 1); hit = R[f][s][pos] == u[f]; o[f, s[pos[hit]]] = D[f, hit]
    y = np.clip(np.rint(o / G), -32768, 32767).reshape(-1)[:n * ch].reshape(n, ch); return y
rows = []
for cid in ("SP1", "MU1", "EN4"):
    x, sr = load(cid); r = [cid]
    for tg in (False, True): y = attack(x, tg); q = x != 0; r += [fmt(100 * (y == x)[q].mean(), 3), fmt(snr(x, y), 2) if (y != x).any() else r"$\infty$"]
    rows.append(r); print(r)
write_table("t_cpa", "Chosen-audio attack with two chosen signals when the nonce is repeated.", "tab:cpa", ["Clip", "No tag: recovered (\\%)", "No tag: SNR (dB)", "With tag: recovered (\\%)", "With tag: SNR (dB)"], rows, note="No tag: the same cipher without the audio tag. With tag: the proposed cipher. Recovered: share of the non-zero samples that the attacker gets exactly right.")

# --- raw keystream
P, S = seeds(KB, NB16, "live", [bytes(16)] * 1000, 1000); W = _stream(P, S, 12000).astype(np.int64); w = W.ravel(); n = w.size
h = np.bincount(w, minlength=65536); c2 = ((h - n / 65536) ** 2 / (n / 65536)).sum(); v = w - w.mean(); s2 = (v * v).mean()
r = [abs((v[:-k] * v[k:]).mean() / s2) for k in range(1, 51)]; bits = [abs(((w >> b) & 1).mean() - .5) for b in range(16)]
pair = np.bincount(((w[:-1] >> 8) << 8) | (w[1:] >> 8), minlength=65536); c3 = ((pair - (n - 1) / 65536) ** 2 / ((n - 1) / 65536)).sum(); f = np.corrcoef(W[:200])
T = [("Words tested", f"{n:,}", "--"), ("$\\chi^2$ test, 65,536 values, $p$", fmt(chi2.sf(c2, 65535), 3), "above 0.05"), ("$\\chi^2$ test, neighbouring high bytes, $p$", fmt(chi2.sf(c3, 65535), 3), "above 0.05"), ("Largest $|r|$, lags 1--50", fmt(max(r), 5), "below %.5f" % (3.5 / n ** .5)), ("Largest bit bias", fmt(max(bits), 5), "below %.5f" % (3.5 * .5 / n ** .5)), ("Largest $|r|$ between 200 frames", fmt(np.abs(f - np.eye(200)).max(), 4), "below %.4f" % (4.7 / 12000 ** .5))]
write_table("t_stream", "Tests of the raw keystream of the 6D-STRM.", "tab:stream", ["Test", "Result", "Random data"], T, "lrr", "1,000 frames of 12,000 words, each frame with its own seed. The bounds are about what random data stay below."); print(T)
