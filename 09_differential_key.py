# Differential analysis (NSCR, UACI) in both modes and key sensitivity.
from scipy.signal import spectrogram
from common import *
from cipher import *
setnum(NSCRideal=100 * (1 - 2 ** -16), UACIideal=100 * 65537 / (3 * 65536)); rng = np.random.default_rng(21); rows = []; A = []
for cid in CLIPS:
    x, sr = load(cid); F, S = encrypt(x, KB, NB16)["c"], encrypt(x, KB, NB16, "live")["c"]; v = []
    for t in range(5):
        x2 = x.copy(); i, ch = rng.integers(len(x)), rng.integers(x.shape[1]); x2[i, ch] ^= 1; j = (i * x.shape[1] + ch) // NA
        F2, S2 = encrypt(x2, KB, NB16)["c"], encrypt(x2, KB, NB16, "live")["c"]
        assert (np.delete(S2, j, 0) == np.delete(S, j, 0)).all(); v.append((*nscr_uaci(F, F2), *nscr_uaci(S[j], S2[j])))
    m = np.mean(v, 0); A.append(m); rows.append([cid] + [fmt(q) for q in m]); print(rows[-1], flush=True)
A = np.array(A); setnum(AvgNSCR=A[:, 0].mean(), AvgUACI=A[:, 1].mean(), AvgNSCRframe=A[:, 2].mean(), AvgUACIframe=A[:, 3].mean()); print("ranges", A.min(0), A.max(0), A.mean(0))
write_table("t_npcr", "NSCR and UACI after a change of one bit in one random sample (mean of five trials).", "tab:npcr", ["Clip", "NSCR file (\\%)", "UACI file (\\%)", "NSCR frame (\\%)", "UACI frame (\\%)"], rows, note="File mode: the whole cipher file. Live mode: the frame that holds the changed sample; the other frames do not change. Ideal values: 99.9985\\% and 33.3338\\%.")
x, sr = load("SP1"); ct = encrypt(x, KB, NB16); c0 = ct["c"]; rows = []
def flip(b, i): return b[:i // 8] + bytes([b[i // 8] ^ (1 << (i % 8))]) + b[i // 8 + 1:]
for lab, i, kind in (("Key bit 0", 0, "k"), ("Key bit 89", 89, "k"), ("Key bit 191", 191, "k"), ("Key bit 247", 247, "k"), ("Nonce bit 52", 52, "n")):
    k2, n2 = (flip(KB, i), NB16) if kind == "k" else (KB, flip(NB16, i)); c2 = encrypt(x, k2, n2)["c"]; ns, ua = nscr_uaci(c0, c2)
    d = decrypt(dict(ct, hdr=dict(ct["hdr"], nonce=n2)), k2, sr, repair=False); rows.append([lab, fmt(ns), fmt(ua), fmt(snr(x, d), 2), fmt(np.corrcoef(x[:, 0].astype(float), d[:, 0].astype(float))[0, 1])])
xs, _ = load("SP1s"); cs = encrypt(xs, KB, NB16)["c"]; q = [nscr_uaci(cs, encrypt(xs, flip(KB, i), NB16)["c"]) for i in range(256)]; q = np.array(q)
rows.append(["All 256 key bits, mean", fmt(q[:, 0].mean()), fmt(q[:, 1].mean()), "--", "--"]); rows.append(["All 256 key bits, smallest", fmt(q[:, 0].min()), fmt(q[:, 1].min()), "--", "--"]); setnum(KeyNSCRmin=q[:, 0].min(), KeyNSCRmean=q[:, 0].mean()); print(rows)
write_table("t_keysens", "Key sensitivity: one bit of the key or the nonce is flipped.", "tab:keysens", ["Changed bit", "NSCR (\\%)", "UACI (\\%)", "SNR (dB)", "Correlation"], rows, note="NSCR and UACI compare the two cipher files. SNR and correlation compare the original with the audio decrypted under the changed key. The first five rows use SP1 and the last two its first 3 s.")
d = decrypt(ct, flip(KB, 0), sr, repair=False); e1, e2 = to_wav(ct)[:len(x)].astype(int), to_wav(encrypt(x, flip(KB, 0), NB16))[:len(x)].astype(int); t = np.arange(len(x)) / sr
fig, axs = plt.subplots(2, 3, figsize=(W2, 3.0))
for k, (s_, ttl, col) in enumerate([(x, "(a) decrypted, correct key", C3), (d, "(b) decrypted, one key bit wrong", C2), (e1 - e2, "(c) difference of two cipher files", C4)]):
    axs[0, k].plot(t, s_[:, 0] / 32768, color=col, lw=.25, rasterized=True); axs[0, k].set_title(ttl, fontsize=8); L = 2.05 if k == 2 else 1.05; axs[0, k].set_ylim(-L, L); axs[0, k].set_xlim(0, t[-1])
    f, tt, S = spectrogram(s_[:, 0].astype(float) / 32768, fs=sr, nperseg=512, noverlap=256); axs[1, k].pcolormesh(tt, f / 1000, 10 * np.log10(S + 1e-14), cmap="magma", vmin=-130, vmax=-30, shading="auto", rasterized=True); axs[1, k].set_xlabel("time (s)")
axs[0, 0].set_ylabel("amplitude"); axs[1, 0].set_ylabel("freq. (kHz)"); fig.tight_layout(h_pad=.5, w_pad=.5); savefig(fig, "fig_keysens")
