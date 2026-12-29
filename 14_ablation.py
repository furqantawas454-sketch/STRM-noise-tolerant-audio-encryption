# What each part of the design adds: gain, shuffle and receiver-side repair are switched off one at a time. Also the audio figure.
from multiprocessing import Pool
from scipy.signal import spectrogram
from chan import *
VA = [("Full cipher", {}), ("Without the gain step", dict(gain=False)), ("Without the shuffle", dict(shuffle=False)), ("Without the repair", dict(repair=False))]; ST = ["SP1", "SP2", "MU1", "MU3", "EN1", "EN4"]
def go(a):
    v, c = a; x, sr = load(c); x = x[:5 * sr]; kw = VA[v][1]; N = lambda d: (lambda q: noisy(q, d, np.random.default_rng(d))); f, _ = codec(sr, x.shape[1], "Vorbis", 500 if x.shape[1] == 2 else 240) if sr > 40000 else (None, 0)
    return v, c, [snr(x, run("Proposed", x, sr, N(40), **kw)), snr(x, run("Proposed", x, sr, N(20), **kw)), snr(x, run("Proposed", x, sr, loss=.05, rng=np.random.default_rng(1), **kw)), snr(x, run("Proposed", x, sr, loss=.2, rng=np.random.default_rng(2), **kw)), snr(x, run("Proposed", x, sr, f, **kw)) if f else np.nan]
if __name__ == "__main__":
    with Pool(4) as p: R = p.map(go, [(v, c) for v in range(4) for c in ST], chunksize=1)
    rows = [[VA[v][0]] + [fmt(m, 1) for m in np.nanmean([r for a, c, r in R if a == v], 0)] for v in range(4)]; [print(r) for r in rows]
    write_table("t_ablation", "Mean audio SNR (dB) when one part of the cipher is removed.", "tab:ablation", ["Version", "Noise 40 dB", "Noise 20 dB", "5\\% lost", "20\\% lost", "Vorbis"], rows, note="Mean over SP1, SP2, MU1, MU3, EN1 and EN4 (first 5~s). Vorbis: 500~kbit/s for stereo and 240~kbit/s for mono, 44.1~kHz clips only. Without the repair, lost samples are set to zero.")
    x, sr = load("SP1"); fig, axs = plt.subplots(3, 4, figsize=(W2, 4.1), sharex=True, sharey=True); f = lambda q: noisy(q, 20, np.random.default_rng(3))
    for r, s in enumerate(("Proposed", "AES-CTR", "XOR chain")):
        S_ = [x, run(s, x, sr, f), run(s, x, sr, lambda q: noisy(q, 40, np.random.default_rng(4))), run(s, x, sr, loss=.2, rng=np.random.default_rng(5))]
        for c, y in enumerate(S_):
            ff, t, S = spectrogram(np.asarray(y)[:, 0].astype(float) / 32768, fs=sr, nperseg=512, noverlap=256); im = axs[r, c].pcolormesh(t, ff / 1000, 10 * np.log10(S + 1e-14), cmap="magma", vmin=-120, vmax=-30, shading="auto", rasterized=True)
            axs[r, c].set_title((["original", "noise, 20 dB", "noise, 40 dB", "20% packets lost"][c] + "\n" if r == 0 else "") + ("" if c == 0 else "SNR %.1f dB" % snr(x, y)), fontsize=8)
        axs[r, 0].set_ylabel(f"{s}\nfreq. (kHz)", fontsize=8.5)
    for c in range(4): axs[2, c].set_xlabel("time (s)")
    fig.tight_layout(h_pad=.4, w_pad=.4); cb = fig.colorbar(im, ax=axs, shrink=.6, pad=.01); cb.set_label("power (dB/Hz)"); savefig(fig, "fig_damage")
