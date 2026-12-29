# Packet loss and cropping: audio SNR of the four ciphers with the same filling method at the receiver.
from multiprocessing import Pool
from chan import *
PL = [.01, .05, .1, .2, .3, .4]
def go(cid):
    x, sr = load(cid); o = {s: [np.mean([snr(x, run(s, x, sr, loss=p, rng=np.random.default_rng(100 * t + int(100 * p)))) for t in range(2)]) for p in PL] for s in SCHEMES}
    ct = encrypt(x, KB, NB16, "live"); L = np.zeros(ct["c"].size, bool); a = L.size // 3; L[a:a + L.size // 20] = True; L = L.reshape(ct["c"].shape); o["crop"] = snr(x, decrypt(dict(ct, c=np.where(L, 0, ct["c"]).astype(np.uint16)), KB, sr, L)); return cid, o
if __name__ == "__main__":
    with Pool(4) as p: R = dict(p.map(go, CLIPS, chunksize=1))
    json.dump(R, open(os.path.join(OUT, "loss.json"), "w"))
    rows = [[c] + [fmt(v, 1) for v in R[c]["Proposed"]] for c in CLIPS] + ["MID"]
    for s in SCHEMES: M = np.array([R[c][s] for c in CLIPS]); rows.append([s + ", mean"] + [fmt(v, 1) for v in M.mean(0)]); print(rows[-1], M.min(0).round(1), M.max(0).round(1))
    print("crop 5%", {c: round(R[c]["crop"], 1) for c in CLIPS})
    write_table("t_loss", "Audio SNR (dB) after decryption when packets of the cipher are lost.", "tab:loss", ["Clip or cipher"] + [f"{int(100 * p)}\\%" for p in PL], rows, note="Columns: share of lost packets, mean of two random patterns. All ciphers use the same method to fill the missing samples. Lower part: mean over the 11 clips. $\\infty$: only silent parts were lost, or nothing, so the audio is exact.")
    fig, ax = plt.subplots(figsize=(W1 * 1.25, 2.6))
    for s in SCHEMES: ax.plot([100 * p for p in PL], np.array([R[c][s] for c in CLIPS]).mean(0), "-o" if s != SCHEMES[1] else "--s", ms=3.2, lw=1, color=SC[s], label=s)
    ax.legend(frameon=False); ax.set_xlabel("lost packets (%)"); ax.set_ylabel("audio SNR (dB)"); ax.set_ylim(0, None); savefig(fig, "fig_loss")
