# Gaussian noise on the cipher: audio SNR for the four ciphers, the predicted SNR, and STOI for speech.
from multiprocessing import Pool
from chan import *
from pystoi import stoi
DB = [80, 70, 60, 50, 40, 30, 20, 15, 10]
def predict(x, db):
    """Before the Wiener filter: noise variance / gain^2 plus nothing else; rounding adds 1/12 when it matters."""
    V, n, ch = frames(x); g = np.repeat(GAIN[block_gains(V)], BL, 1).reshape(-1)[:n * ch].astype(float); s2 = 65536 ** 2 / 12 / 10 ** (db / 10)
    return 10 * np.log10((x.astype(float) ** 2).mean() / (s2 * (1 / g ** 2).mean() + 0))
def go(cid):
    x, sr = load(cid); o = {}
    for s in SCHEMES: o[s] = [snr(x, run(s, x, sr, lambda c: noisy(c, d, np.random.default_rng(d)))) for d in DB]
    o["plain"] = [snr(x, run("Proposed", x, sr, lambda c: noisy(c, d, np.random.default_rng(d)), repair="wrap")) for d in DB]; o["pred"] = [predict(x, d) for d in DB]
    if TESTSET[cid]["cat"] == "Speech":
        for s in SCHEMES: o["stoi " + s] = [stoi(x[:, 0].astype(float), run(s, x, sr, lambda c: noisy(c, d, np.random.default_rng(d)))[:, 0], sr) for d in (40, 20, 10)]
    return cid, o
if __name__ == "__main__":
    with Pool(4) as p: R = dict(p.map(go, CLIPS, chunksize=1))
    json.dump(R, open(os.path.join(OUT, "noise.json"), "w")); I = [DB.index(d) for d in (80, 60, 40, 30, 20, 10)]
    rows = [[c] + [fmt(R[c]["Proposed"][i], 1) for i in I] for c in CLIPS] + ["MID"]
    for s in SCHEMES: rows.append([s + ", mean"] + [fmt(np.mean([R[c][s][i] for c in CLIPS]), 1) for i in I]); print(rows[-1], [np.min([R[c][s][i] for c in CLIPS]) for i in I], [np.max([R[c][s][i] for c in CLIPS]) for i in I])
    write_table("t_noise", "Audio SNR (dB) after decryption when Gaussian noise is added to the cipher.", "tab:noise", ["Clip or cipher"] + [f"{DB[i]} dB" for i in I], rows, note="Columns: SNR of the cipher on the channel. Upper part: proposed cipher, clip by clip. Lower part: mean over the 11 clips.")
    d = np.array([[R[c]["plain"][j] - R[c]["pred"][j] for j in range(len(DB))] for c in CLIPS]); print("measured - predicted by level", d.mean(0).round(2), np.abs(d).max(0).round(2)); g = np.array([[R[c]["Proposed"][j] - R[c]["plain"][j] for j in range(len(DB))] for c in CLIPS]); print("gain of repair", g.mean(0).round(2))
    setnum(pred_err=np.abs(d[:, 2:6]).max()); sp = [c for c in CLIPS if "stoi AES-CTR" in R[c]]
    T = [[c, s] + [fmt(v, 3) for v in R[c]["stoi " + s]] for c in sp for s in SCHEMES]; print(T)
    write_table("t_stoi", "STOI of the decrypted speech when noise is added to the cipher (1 is perfect).", "tab:stoi", ["Cipher"] + [f"{c}, {d} dB" for d in (40, 20, 10) for c in sp], [[s] + [fmt(R[c]["stoi " + s][k], 2) for k in range(3) for c in sp] for s in SCHEMES], size="footnotesize")
    q = "tables/t_stoi.tex"; L = open(q).read().split("\n"); k = [i for i, l in enumerate(L) if l.startswith("Cipher &")][0]
    L[k] = "& \\multicolumn{3}{c}{40 dB} & \\multicolumn{3}{c}{20 dB} & \\multicolumn{3}{c}{10 dB} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\nCipher & " + " & ".join(sp * 3) + " \\\\"
    open(q, "w").write("\n".join(L))
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.7))
    for s in SCHEMES:
        M = np.array([R[c][s] for c in CLIPS]); ax[0].plot(DB, M.mean(0), "-o" if s != SCHEMES[1] else "--s", ms=3.2, lw=1, color=SC[s], label=s)
    ax[0].axhline(0, color="0.6", lw=.6); ax[0].legend(frameon=False, loc="upper right", fontsize=8); ax[0].set_ylim(-18, 88); ax[0].invert_xaxis(); ax[0].set_xlabel("cipher SNR on the channel (dB)"); ax[0].set_ylabel("audio SNR (dB)"); ax[0].set_title("(a) mean over 11 clips", fontsize=9)
    for c, m, co in zip(CLIPS, "ov^sDP*Xd<>", [C1, C1, C1, C2, C2, C2, C3, C3, C3, C3, C3]): ax[1].plot(R[c]["pred"], R[c]["plain"], m, ms=3.2, color=co, label=c, lw=0)
    ax[1].plot([-5, 85], [-5, 85], color="0.4", lw=.7); ax[1].set_xlim(-5, 85); ax[1].set_ylim(-5, 85); ax[1].set_xlabel("predicted audio SNR (dB)"); ax[1].set_ylabel("measured audio SNR (dB)"); ax[1].legend(frameon=False, ncol=2, fontsize=6.5, loc="lower right"); ax[1].set_title("(b) before the noise filter", fontsize=9)
    fig.tight_layout(); savefig(fig, "fig_noise")
