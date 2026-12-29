# STRM-AC: stereo audio encryption that survives noise, packet loss and compression

Code for the paper "Noise-Tolerant Stereo Audio Encryption Based on a Six-Dimensional Symplectic Hyperchaotic Map" by Furqan Ahmad: the 6D symplectic twist ring map (6D-STRM) and the audio cipher STRM-AC built on it.

## Install and run

    pip install -r requirements.txt      # script 13 also needs ffmpeg
    python 00_quick_check.py
    bash run_all.sh                      # all figures and tables

## Core files

| File | Content |
|---|---|
| strm.py | the map, its Jacobian and Lyapunov exponents |
| cipher.py | encryption and decryption, file mode and live mode |
| repair.py | noise filter and filling of lost samples |
| baselines.py | AES-CTR and the XOR chain used for comparison |
| chan.py | noise, packet loss and audio coders |
| common.py | plot style, test audio, measures |

## Scripts, figures and tables

| Script | What it does | In the paper | Output files |
|---|---|---|---|
| 00_quick_check.py | Quick check of the cipher | printed only | printed only |
| 01_phase.py | Phase portraits | Fig. 2, Fig. 3 | fig_plane, fig_cloud |
| 02_bifurcation.py | Route to hyperchaos and bifurcation diagrams | Fig. 4, Fig. 5 | fig_route, fig_bif |
| 03_lyapunov.py | Lyapunov exponents | Fig. 6, Fig. 7 | fig_le, fig_le3d |
| 04_complexity.py | Complexity and 0-1 test | Fig. 8, Fig. 9, Table 2 | fig_complexity, fig_01test, t_sampen |
| 05_precision.py | Uniformity, separation of orbits, cycles | Fig. 10, Table 3, Table 4 | fig_separation, t_uniform, t_cycles |
| 06_keydomain.py | 20,000 points of the key range | Table 1 | t_domain |
| 07_encrypt_and_plots.py | Encrypts all clips, checks exact decryption | Fig. 16, Fig. 17, Fig. 18 | fig_wave, fig_spec, fig_hist |
| 08_statistics.py | Entropy, chi-square, correlation, quality | Fig. 19, Table 18, Table 16, Table 20 | fig_corr, t_corr, t_entropy, t_quality |
| 09_differential_key.py | NSCR, UACI, key sensitivity | Fig. 15, Table 22, Table 14 | fig_keysens, t_npcr, t_keysens |
| 10_attacks.py | Special signals, chosen-audio attack, keystream | Table 25, Table 24, Table 26 | t_special, t_cpa, t_stream |
| 11_noise.py | Noise on the cipher | Fig. 12, Table 6, Table 7 | fig_noise, t_noise, t_stoi |
| 12_loss.py | Packet loss and a lost block | Fig. 14, Table 8 | fig_loss, t_loss |
| 13_codecs.py | MP3, AAC, Vorbis, Opus (needs ffmpeg) | Table 10 | t_codec |
| 14_ablation.py | Parts of the design switched off | Fig. 13, Table 11 | fig_damage, t_ablation |
| 15_speed.py | Speed | Table 27 | t_speed |
| 16_testset_table.py | Table of the test audio | Table 5 | t_testset |
| 17_basic_ideas.py | Figure of the preliminaries | Fig. 1 | fig_basic |
| 18_live_repair.py | Repair frame by frame, as in a live call | Table 9 | t_live |

Figures are written to `figs/`, tables to `tables/`, single numbers to `numbers.json`.
The random seeds are fixed in the scripts. Times depend on the computer.

## Example

    import os, soundfile as sf
    from cipher import encrypt, decrypt
    x, sr = sf.read("audio/SP1.wav", dtype="int16", always_2d=True)
    key, nonce = os.urandom(32), os.urandom(16)      # a new nonce for every message
    ct = encrypt(x, key, nonce, "live")
    y = decrypt(ct, key, sr)

This is research code. It has not been audited for use in products.

## Test audio

`audio/testset.json` lists the source and licence of each clip. Some clips have a non-commercial licence.
