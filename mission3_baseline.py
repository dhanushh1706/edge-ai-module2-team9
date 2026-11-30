"""mission3_baseline.py -- Mission 3 (Part 1): NumPy log-mel plots & starter features.h board benchmark.
Team 9: OPTIMA
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from team_audio import CLASSES, get_clip
from audio_utils import pack, unpack, features
from board_link import Board

TEAM = 9
USB_PORT = "COM3"
COM_PORT = "COM7"
FS = 16000
WIN = 480
HOP = 320
NFFT = 512
MELS = 40


def plot_classes():
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)
    for idx, cls in enumerate(CLASSES):
        cid = idx * 24  # first clip of each class
        x = get_clip(TEAM, cid, fs=FS, antialias=True)
        feat = features(x, fs=FS, win=WIN, hop=HOP, nfft=NFFT, mels=MELS)  # (49, 40)
        ax = axes.flat[idx]
        im = ax.imshow(feat.T, origin="lower", aspect="auto", cmap="magma",
                       extent=[0, 1.0, 0, MELS], vmin=-95, vmax=-10)
        ax.set_title(f"Class: {cls} (clip {cid})")
        if idx >= 3:
            ax.set_xlabel("Time (s)")
        if idx % 3 == 0:
            ax.set_ylabel("Mel band (0..39)")
    fig.colorbar(im, ax=axes.ravel().tolist(), label="Log-mel power (dB)")
    fig.suptitle("Mission 3: NumPy Log-Mel Spectrograms (Team 9, 16 kHz, win=30ms, hop=20ms)")
    plt.savefig("mission3_logmel_classes.png", dpi=150, bbox_inches="tight")
    print("Saved mission3_logmel_classes.png")


def bench_10s(port: str, label: str):
    xs = [get_clip(TEAM, i, fs=FS, antialias=True) for i in range(10)]
    x10 = np.concatenate(xs)
    payload = pack(x10, fmt="i16", scale=1.0)
    xhat = unpack(payload, fmt="i16", scale=1.0)
    np_feat = features(xhat, fs=FS, win=WIN, hop=HOP, nfft=NFFT, mels=MELS)

    b = Board(port, baud=921600)
    r = b.stream(payload, fs=FS, fmt="i16", scale=1.0, win=WIN, hop=HOP, nfft=NFFT, mels=MELS,
                 feat=True, store="none", speed=1.0, samples_per_packet=320)
    b.close()

    bd = r["board"] or {}
    us = r["compute_us"]
    lag = r["lag_s"]
    err = np.abs(r["features"] - np_feat[: len(r["features"])]) if len(r["features"]) else np.array([])
    res = {
        "port": label,
        "expected_features": r["expected_features"],
        "got_features": len(r["features"]),
        "lost_features": r["lost_features"],
        "board": bd,
        "compute_us_min": int(np.min(us)) if len(us) else None,
        "compute_us_avg": float(np.mean(us)) if len(us) else None,
        "compute_us_max": int(np.max(us)) if len(us) else None,
        "lag_s_min": float(np.min(lag)) if len(lag) else None,
        "lag_s_avg": float(np.mean(lag)) if len(lag) else None,
        "lag_s_max": float(np.max(lag)) if len(lag) else None,
        "max_abs_diff_db_vs_numpy": float(np.max(err)) if len(err) else None,
    }
    print(f"[{label}] got={res['got_features']}/{res['expected_features']}, "
          f"avg_us={res['compute_us_avg']:.1f}, max_us={res['compute_us_max']}, "
          f"lag_avg={res['lag_s_avg']:.4f}s, lag_max={res['lag_s_max']:.4f}s, "
          f"gaps={bd.get('seq_gaps')}, crc={bd.get('bad_crc')}, max_diff={res['max_abs_diff_db_vs_numpy']:.5f} dB")
    return res


def main():
    plot_classes()
    res_usb = bench_10s(USB_PORT, "USB_starter")
    res_com = bench_10s(COM_PORT, "COM_921600_starter")
    out = {"usb": res_usb, "com": res_com}
    with open("mission3_baseline_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved mission3_baseline_results.json")


if __name__ == "__main__":
    main()
