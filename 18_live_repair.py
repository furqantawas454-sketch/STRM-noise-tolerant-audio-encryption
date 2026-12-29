# The same damage, repaired once with the whole recording and once frame by frame as in a live call.
from multiprocessing import Pool
from chan import *
def go(c):
    x, sr = load(c); o = []
    for ck in (False, True):
        N = lambda d: (lambda q: noisy(q, d, np.random.default_rng(d)))
        o.append([snr(x, run("Proposed", x, sr, N(d), chunked=ck)) for d in (40, 30, 20, 10)] + [snr(x, run("Proposed", x, sr, loss=p, rng=np.random.default_rng(int(100 * p)), chunked=ck)) for p in (.05, .2)])
    return o
if __name__ == "__main__":
    with Pool(4) as p: R = np.array(p.map(go, CLIPS, chunksize=1))
    print(R[:, 0].mean(0).round(2), R[:, 1].mean(0).round(2), "largest loss per clip", (R[:, 0] - R[:, 1]).max(0).round(2))
    write_table("t_live", "Mean audio SNR (dB) when the repair sees the whole recording or only a few frames.", "tab:live", ["Repair", "Noise 40 dB", "30 dB", "20 dB", "10 dB", "5\\% lost", "20\\% lost"], [[n] + [fmt(v, 1) for v in R[:, k].mean(0)] for k, n in enumerate(("Whole recording", "Frame by frame"))], note="Mean over the 11 clips, one random pattern each. Frame by frame: every frame is repaired with the frame before and the frame after it; the noise level comes from the known zeros of these frames and of up to 19 earlier ones.")
    import time; x, _ = load("LONG"); y = x[44100:44100 + 3 * NA // 2].astype(float); m = np.repeat((np.random.default_rng(1).random(len(y)) < .2)[:, None], 2, 1); T = []
    for _ in range(30): t = time.perf_counter(); fill(y, m, 44100); T.append(1e3 * (time.perf_counter() - t))
    setnum(FrameLossLive=np.median(T)); print("filling, three frames: %.1f ms" % np.median(T))
