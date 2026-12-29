# Encryption and decryption time, real-time factor and the time for one frame.
import time, platform, repair
from common import *
from cipher import *
rows = []; x44, _ = load("LONG"); x16, _ = load("SP1"); x8, _ = load("SP3"); encrypt(x8, KB, NB16)
def best(f, n=3):
    o = []
    for _ in range(n): t = time.perf_counter(); f(); o.append(time.perf_counter() - t)
    return min(o)
for lab, x, sr, D in (("8 kHz mono", np.tile(x8, (12, 1)), 8000, (10, 60)), ("16 kHz mono", np.tile(x16, (6, 1)), 16000, (10, 60)), ("44.1 kHz stereo", x44, 44100, (10, 30, 60))):
    for d in D:
        y = x[:d * sr]; r = [lab, d]
        for m in ("file", "live"): ct = encrypt(y, KB, NB16, m); e, q = best(lambda: encrypt(y, KB, NB16, m)), best(lambda: decrypt(ct, KB, sr)); r += [fmt(e, 3), fmt(q, 3), fmt(e / d, 4)]
        rows.append(r); print(r, flush=True); setnum(**{f"Enc_{sr}_{d}": e, f"RTF_{sr}_{d}": e / d})
write_table("t_speed", "Encryption and decryption time in seconds.", "tab:speed", ["Format", "Length (s)", "Enc., file", "Dec., file", "RTF, file", "Enc., live", "Dec., live", "RTF, live"], rows, "lrrrrrrr", "Best of three runs. Python 3 with NumPy and Numba, 4 cores, Intel Xeon. RTF: encryption time divided by the length of the audio.")
f = x44[44100:44100 + 2048]; ct = encrypt(f, KB, NB16, "live"); a = np.median([best(lambda: encrypt(f, KB, NB16, "live"), 1) for _ in range(200)]); b = np.median([best(lambda: decrypt(ct, KB), 1) for _ in range(200)])
c = noisy = np.clip(ct["c"] + np.rint(np.random.default_rng(0).normal(0, 189, ct["c"].shape)), 0, 65535).astype(np.uint16); w = np.median([best(lambda: decrypt(dict(ct, c=c), KB), 1) for _ in range(50)])
L = np.repeat(np.random.default_rng(1).random((1, 16)) < .2, 260, 1); L[0, :260] = True; w2 = np.median([best(lambda: decrypt(ct, KB, lost=L), 1) for _ in range(30)])
setnum(FrameEnc=1e3 * a, FrameDec=1e3 * b, FrameNoise=1e3 * w, FrameLoss=1e3 * w2); print("frame ms", 1e3 * a, 1e3 * b, 1e3 * w, 1e3 * w2, platform.processor())
