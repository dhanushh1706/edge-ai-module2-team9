"""mission2_offline.py -- Mission 2: Sampling, Aliasing, Quantisation SQNR, and Starter Storage Limits
Team 9: OPTIMA
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from team_audio import get_clip, clip_list
from audio_utils import quantise, sqnr_db
from board_link import Board

TEAM = 9
USB_PORT = "COM3"


def spectrum_db(x: np.ndarray, fs: int):
    w = np.hanning(len(x))
    X = np.fft.rfft(x * w)
    mag = np.abs(X) / (np.sum(w) / 2.0)
    db = 20.0 * np.log10(np.maximum(mag, 1e-12))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    return freqs, db


def main():
    clips = clip_list(TEAM)
    # Find first word clip ('on', id=0) and first silence clip ('_silence', id=120)
    word_id = next(cid for cid, lab in clips if lab == "on")
    sil_id = next(cid for cid, lab in clips if lab == "_silence")

    # 1. Aliasing check on silence clip
    s48 = get_clip(TEAM, sil_id, fs=48000, antialias=False)
    s8_no_aa = get_clip(TEAM, sil_id, fs=8000, antialias=False)
    s8_aa = get_clip(TEAM, sil_id, fs=8000, antialias=True)

    f48, db48 = spectrum_db(s48, 48000)
    f8n, db8n = spectrum_db(s8_no_aa, 8000)
    f8a, db8a = spectrum_db(s8_aa, 8000)

    # Find dominant high-freq peak (>1000 Hz) in 48 kHz and peak (>200 Hz) in 8 kHz no-AA
    mask48 = f48 > 1000
    peak_f48 = float(f48[mask48][np.argmax(db48[mask48])])
    peak_db48 = float(np.max(db48[mask48]))

    mask8n = f8n > 200
    peak_f8n = float(f8n[mask8n][np.argmax(db8n[mask8n])])
    peak_db8n = float(np.max(db8n[mask8n]))

    mask8a = f8a > 200
    peak_f8a = float(f8a[mask8a][np.argmax(db8a[mask8a])])
    peak_db8a = float(np.max(db8a[mask8a]))

    # Plot spectra
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharey=True)
    axes[0].plot(f48, db48, lw=0.8)
    axes[0].axvline(peak_f48, color="r", ls="--", label=f"Whine peak @ {peak_f48:.1f} Hz ({peak_db48:.1f} dB)")
    axes[0].set_title(f"Silence clip (id={sil_id}) at 48 kHz")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Magnitude (dB)")
    axes[0].set_xlim(0, 24000)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(f8n, db8n, lw=0.9, color="tab:orange")
    axes[1].axvline(peak_f8n, color="r", ls="--", label=f"Aliased peak @ {peak_f8n:.1f} Hz ({peak_db8n:.1f} dB)")
    axes[1].set_title("Same silence clip at 8 kHz WITHOUT anti-alias filter (antialias=False)")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Magnitude (dB)")
    axes[1].set_xlim(0, 4000)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    axes[2].plot(f8a, db8a, lw=0.9, color="tab:green")
    axes[2].set_title("Same silence clip at 8 kHz WITH anti-alias filter (antialias=True)")
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_ylabel("Magnitude (dB)")
    axes[2].set_xlim(0, 4000)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("mission2_aliasing.png", dpi=150)

    # 2. SQNR measurements
    xw = get_clip(TEAM, word_id, fs=16000, antialias=True)
    xs = get_clip(TEAM, sil_id, fs=16000, antialias=True)

    sqnr_res = {}
    for name, sig in [("word_on", xw), ("silence", xs)]:
        sqnr_res[name] = {"peak_abs": float(np.max(np.abs(sig))), "rms": float(np.sqrt(np.mean(sig ** 2)))}
        for fmt in ["i16", "i8"]:
            scales = [1.0] if fmt == "i16" else [1.0, 0.5, 0.25, 0.1, 0.05]
            for S in scales:
                _, xhat = quantise(sig, fmt=fmt, scale=S)
                clipped = int(np.sum(np.abs(sig) > S))
                sqnr_res[name][f"{fmt}_S{S}"] = {
                    "sqnr_db": round(sqnr_db(sig, xhat), 3),
                    "clipped_samples": clipped,
                }

    # Check peak distribution across ALL 144 clips at 16 kHz
    all_peaks = [float(np.max(np.abs(get_clip(TEAM, cid, fs=16000, antialias=True)))) for cid, _ in clips]
    word_peaks = [float(np.max(np.abs(get_clip(TEAM, cid, fs=16000, antialias=True)))) for cid, lab in clips if lab != "_silence"]

    # 3. Test starter SRAM limit and PSRAM error on board
    b = Board(USB_PORT)
    info0 = b.info()
    # Try binary search / probing max SRAM allocation on starter firmware
    sram_test = {}
    try:
        b.stream(b"\x00" * 320, fs=16000, fmt="i16", feat=False, store="psram", max_bytes=1000)
        sram_test["psram_starter"] = "unexpectedly succeeded"
    except RuntimeError as e:
        sram_test["psram_starter"] = str(e)

    largest = info0.get("heap_largest", 0)
    # Probe store="sram" sizes around heap_largest
    max_ok = 0
    for want in [largest, largest - 8192, largest - 16384, largest - 24576, 180000, 160000, 150000, 128000]:
        if want <= 0:
            continue
        # make want even
        want = (want // 2) * 2
        try:
            r = b.stream(b"\x00" * min(want, 3200), fs=16000, fmt="i16", feat=False,
                         store="sram", max_bytes=want, speed=0.0)
            max_ok = want
            sram_test[f"sram_{want}"] = "OK"
            b.free()
            break
        except RuntimeError as e:
            sram_test[f"sram_{want}"] = str(e)
    b.close()

    out = {
        "aliasing": {
            "silence_id": sil_id,
            "peak_48k_hz": peak_f48,
            "peak_48k_db": peak_db48,
            "peak_8k_no_aa_hz": peak_f8n,
            "peak_8k_no_aa_db": peak_db8n,
            "expected_alias_8000_minus_f": 8000.0 - peak_f48,
            "peak_8k_aa_hz": peak_f8a,
            "peak_8k_aa_db": peak_db8a,
        },
        "sqnr": sqnr_res,
        "clip_peaks_16k": {
            "max_all": max(all_peaks),
            "median_word": float(np.median(word_peaks)),
            "p95_word": float(np.percentile(word_peaks, 95)),
            "p99_word": float(np.percentile(word_peaks, 99)),
        },
        "starter_info": info0,
        "starter_storage_probe": sram_test,
        "max_sram_bytes_ok": max_ok,
        "max_sram_seconds_16k_i16": max_ok / 32000.0,
    }
    with open("mission2_offline_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
