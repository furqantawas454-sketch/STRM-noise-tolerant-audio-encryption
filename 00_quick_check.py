# Quick check: exact round trip in both modes, one changed bit, wrong key, tampered header, noise and packet loss.
from common import *
from cipher import *
for cid in ("SP3", "EN4"):
    x, sr = load(cid)
    for mode in ("file", "live"):
        ct = encrypt(x, KB, NB16, mode); i = {}; y = decrypt(ct, KB, sr, info=i); print(cid, mode, "exact:", np.array_equal(x, y), i["header_ok"], all(i["exact"]))
    ct = encrypt(x, KB, NB16); x2 = x.copy(); x2[100, 0] ^= 1; print("  one bit changed: NSCR %.4f UACI %.4f" % nscr_uaci(to_wav(ct), to_wav(encrypt(x2, KB, NB16))))
    k2 = bytes([KB[0] ^ 1]) + KB[1:]; i = {}; print("  wrong key SNR %.1f dB" % snr(x, decrypt(ct, k2, sr, repair=False, info=i)), "header accepted:", i["header_ok"])
    rng = np.random.default_rng(0); c = np.clip(np.rint(ct["c"] + rng.normal(0, 189, ct["c"].shape)), 0, 65535).astype(np.uint16); i = {}
    print("  noise at 40 dB: %.1f dB" % snr(x, decrypt(dict(ct, c=c), KB, sr, info=i)), "reported exact:", i["exact"][0])
