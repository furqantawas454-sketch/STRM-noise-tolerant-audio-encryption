# The cipher audio is compressed with MP3, AAC, Vorbis or Opus, decompressed and decrypted (four stereo clips).
from multiprocessing import Pool
from chan import *
CO = [("Vorbis", 500), ("Vorbis", 400), ("Vorbis", 320), ("Opus", 510), ("Opus", 384), ("AAC", 512), ("AAC", 384), ("AAC", 320), ("MP3", 320), ("MP3", 256)]; ST = ["MU1", "MU2", "MU3", "EN4"]
def go(a):
    cid, (n, r) = a; x, sr = load(cid); x = x[:5 * sr]; o = {}
    for s in ("Proposed", "AES-CTR", "XOR chain"):
        f, i = codec(sr, 2, n, r); o[s] = snr(x, run(s, x, sr, f)); o["ch " + s] = i["snr"]; o["kbps"] = i["kbps"]
    return cid, n, r, o
if __name__ == "__main__":
    with Pool(4) as p: R = p.map(go, [(c, k) for k in CO for c in ST], chunksize=1)
    rows = []
    for n, r in CO:
        q = {c: o for c, a, b, o in R if (a, b) == (n, r)}; m = lambda k: np.mean([q[c][k] for c in ST])
        rows.append([n, r, fmt(m("kbps"), 0), fmt(m("ch Proposed"), 1)] + [fmt(q[c]["Proposed"], 1) for c in ST] + ["\\textbf{%.1f}" % m("Proposed"), fmt(m("AES-CTR"), 1), fmt(m("XOR chain"), 1)]); print(rows[-1], flush=True)
    write_table("t_codec", "Audio SNR (dB) after the cipher has been compressed and decompressed.", "tab:codec", ["Coder", "Set", "Real", "Channel", *ST, "Mean", "AES-CTR", "XOR chain"], rows, "lrrrrrrrrrr", "Set and Real: requested and measured bit rate in kbit/s; uncompressed stereo audio at 44.1~kHz needs 1,411~kbit/s. Channel: SNR of the cipher after the coder (dB). Mean: proposed cipher. The last two columns are means for the other ciphers. First 5~s of each clip.")
    json.dump(R, open(os.path.join(OUT, "codec.json"), "w"))
