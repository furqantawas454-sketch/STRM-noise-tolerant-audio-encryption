# Channel models and the four ciphers of the robustness study behind one interface.
import subprocess, tempfile
from common import *
from cipher import *
from baselines import *
from repair import fill
SCHEMES = ["Proposed", "Proposed, ChaCha20", "AES-CTR", "XOR chain"]; SC = dict(zip(SCHEMES, (C1, C6, C3, C2)))
def noisy(c, db, rng): return np.clip(np.rint(c + rng.normal(0, 65536 / 12 ** .5 / 10 ** (db / 20), c.shape)), 0, 65535).astype(np.uint16)
def lossmask(size, pkt, p, rng): return np.repeat(rng.random(-(-size // pkt)) < p, pkt)[:size]
def run(s, x, sr, channel=None, loss=None, rng=None, **kw):
    """channel: function on the cipher words (1-D). loss: packet loss rate. Returns the received audio as float."""
    if s.startswith("Proposed"):
        ct = encrypt(x, KB, NB16, "live", source="chacha" if "ChaCha" in s else "map", **{k: v for k, v in kw.items() if k not in ("repair", "chunked")}); c = ct["c"].reshape(-1); L = None
        if channel: c = channel(c)
        if loss is not None:                     # 16 packets per frame; the frame header is copied into eight of them
            m = rng.random((len(ct["c"]), 16)) < loss; m[m[:, ::2].all(1)] = True; L = np.repeat(m, NW // 16, 1); c = np.where(L.ravel(), 0, c)
        return decrypt(dict(ct, c=np.asarray(c, np.uint16).reshape(-1, NW)), KB, sr, L, repair=kw.get("repair", True), chunked=kw.get("chunked", False)).astype(float)
    enc, dec = (aes_ctr, aes_ctr_dec) if s == "AES-CTR" else (chain, chain_dec); c, aux = enc(x, KB, NB16); c = c.reshape(-1)
    if channel: c = np.asarray(channel(c), np.uint16)
    if loss is None: return dec(c, aux).astype(float)
    L = lossmask(c.size, 256, loss, rng); c = np.where(L, 0, c).astype(np.uint16)
    if s == "AES-CTR": y, m = dec(c, aux), L[:x.size].reshape(x.shape)
    else: y, m = dec(c, aux, L)
    return np.rint(fill(np.where(m, 0, y.astype(float)), m, sr))
def codec(sr, ch, name, rate):
    """Returns the channel function of an audio coder and a dict that receives its measured SNR and rate."""
    info = {}; ext, args = {"MP3": ("mp3", ["-c:a", "libmp3lame"]), "AAC": ("m4a", ["-c:a", "aac"]), "Vorbis": ("ogg", ["-c:a", "libvorbis"]), "Opus": ("opus", ["-c:a", "libopus", "-vbr", "off"])}[name]
    def f(c):
        w = (c.astype(np.int64) - 32768).astype(np.int16); w = np.pad(w, (0, (-w.size) % ch)).reshape(-1, ch)
        with tempfile.TemporaryDirectory() as d:
            a, b, o = f"{d}/a.wav", f"{d}/b.{ext}", f"{d}/c.wav"; sf.write(a, w, sr)
            for cmd in (["-i", a, *args, "-b:a", f"{rate}k", b], ["-i", b, "-ar", str(sr), "-ac", str(ch), "-c:a", "pcm_s16le", o]): subprocess.run(["ffmpeg", "-y", "-v", "error", "-threads", "1", *cmd], check=True)
            y = sf.read(o, dtype="int16", always_2d=True)[0]; info["kbps"] = os.path.getsize(b) * 8 / (len(w) / sr) / 1000
        z = np.zeros_like(w); z[:min(len(y), len(w))] = y[:len(w)]; info["snr"] = snr(w, z); return (z.astype(np.int64) + 32768).reshape(-1)[:c.size]
    return f, info
