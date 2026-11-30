"""mission3_optimized.py -- Mission 3 (Part 2): Optimized features.h benchmarks, speed sweep, 25ms/10ms + MFCC.
Team 9: OPTIMA
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from team_audio import get_clip
from audio_utils import pack, unpack, features
from board_link import Board

TEAM = 9
USB_PORT = "COM3"
COM_PORT = "COM7"
FS = 16000


def run_10s(port: str, label: str, win: int = 480, hop: int = 320, nfft: int = 512,
            mels: int = 40, mfcc: int = 0, duration_s: int = 10, speed: float = 1.0):
    xs = [get_clip(TEAM, i, fs=FS, antialias=True) for i in range(duration_s)]
    x = np.concatenate(xs)
    payload = pack(x, fmt="i16", scale=1.0)
    xhat = unpack(payload, fmt="i16", scale=1.0)
    np_feat = features(xhat, fs=FS, win=win, hop=hop, nfft=nfft, mels=mels, mfcc=mfcc)

    b = Board(port, baud=921600)
    r = b.stream(payload, fs=FS, fmt="i16", scale=1.0, win=win, hop=hop, nfft=nfft,
                 mels=mels, mfcc=mfcc, feat=True, store="none", speed=speed, samples_per_packet=320)
    b.close()

    bd = r["board"] or {}
    us = r["compute_us"]
    lag = r["lag_s"]
    got = len(r["features"])
    err = np.abs(r["features"] - np_feat[:got]) if got else np.array([])
    dim = mfcc if mfcc else mels
    fps = FS / hop
    wire_bps_back = fps * (21 + 4 * dim)
    pay_bps_back = fps * (8 + 4 * dim)
    res = {
        "label": label,
        "win": win, "hop": hop, "nfft": nfft, "mels": mels, "mfcc": mfcc,
        "expected_features": r["expected_features"],
        "got_features": got,
        "lost_features": r["lost_features"],
        "board": bd,
        "compute_us_min": int(np.min(us)) if len(us) else None,
        "compute_us_avg": float(np.mean(us)) if len(us) else None,
        "compute_us_max": int(np.max(us)) if len(us) else None,
        "lag_s_min": float(np.min(lag)) if len(lag) else None,
        "lag_s_avg": float(np.mean(lag)) if len(lag) else None,
        "lag_s_max": float(np.max(lag)) if len(lag) else None,
        "max_abs_diff_vs_numpy": float(np.max(err)) if len(err) else None,
        "mean_abs_diff_vs_numpy": float(np.mean(err)) if len(err) else None,
        "payload_bps_back": pay_bps_back,
        "wire_bps_back": wire_bps_back,
    }
    print(f"[{label}] got={got}/{r['expected_features']} lost={r['lost_features']} "
          f"avg_us={res['compute_us_avg']:.1f} max_us={res['compute_us_max']} "
          f"lag_avg={res['lag_s_avg']:.4f}s lag_max={res['lag_s_max']:.4f}s "
          f"max_diff={res['max_abs_diff_vs_numpy']:.6f} back={wire_bps_back:.0f} B/s")
    return res, lag


def speed_sweep(port: str, baud: int, label: str):
    xs = [get_clip(TEAM, i, fs=FS, antialias=True) for i in range(3)]
    x3 = np.concatenate(xs)
    payload = pack(x3, fmt="i16", scale=1.0)
    speeds = [1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 0.0]
    out = {}
    b = Board(port, baud=921600)
    if baud != 921600:
        b.set_baud(baud)
    for feat_on in [False, True]:
        k = "feat_on" if feat_on else "feat_off"
        out[k] = []
        for sp in speeds:
            r = b.stream(payload, fs=FS, fmt="i16", scale=1.0, win=480, hop=320, nfft=512,
                         mels=40, mfcc=0, feat=feat_on, store="none", speed=sp, samples_per_packet=320)
            bd = r["board"] or {}
            ok = (bd.get("why") == "end" and bd.get("seq_gaps") == 0 and bd.get("bad_crc") == 0
                  and bd.get("uart_errors") == 0 and (not feat_on or r["lost_features"] == 0))
            eff_speed = r["audio_seconds"] / max(1e-6, bd.get("ms", 1) / 1000.0)
            entry = {
                "requested_speed": sp,
                "effective_speed": round(eff_speed, 2),
                "board_ms": bd.get("ms"),
                "seq_gaps": bd.get("seq_gaps"),
                "bad_crc": bd.get("bad_crc"),
                "uart_errors": bd.get("uart_errors"),
                "lost_features": r["lost_features"],
                "why": bd.get("why"),
                "zero_loss": ok,
            }
            out[k].append(entry)
            print(f"  [{label} {k}] sp={sp:4.1f} -> eff={eff_speed:5.2f}x ms={bd.get('ms')} "
                  f"gaps={bd.get('seq_gaps')} crc={bd.get('bad_crc')} lost={r['lost_features']} ok={ok}")
    if baud != 921600:
        b.set_baud(921600)
    b.close()
    return out


def main():
    res_usb, lag_usb = run_10s(USB_PORT, "USB_opt_30_20_mel40", win=480, hop=320, mels=40, mfcc=0, duration_s=10)
    res_com, lag_com = run_10s(COM_PORT, "COM_921600_opt_30_20_mel40", win=480, hop=320, mels=40, mfcc=0, duration_s=10)

    res_25_10_mel, _ = run_10s(USB_PORT, "USB_opt_25_10_mel40", win=400, hop=160, mels=40, mfcc=0, duration_s=5)
    res_25_10_mfcc, _ = run_10s(USB_PORT, "USB_opt_25_10_mfcc13", win=400, hop=160, mels=40, mfcc=13, duration_s=5)

    print("\n=== Speed Sweep (feat=False vs feat=True) ===")
    sw_usb = speed_sweep(USB_PORT, 921600, "USB")
    sw_com_921 = speed_sweep(COM_PORT, 921600, "COM_921600")
    sw_com_2m = speed_sweep(COM_PORT, 2000000, "COM_2000000")

    results = {
        "usb_10s": res_usb,
        "com_10s": res_com,
        "usb_25_10_mel40": res_25_10_mel,
        "usb_25_10_mfcc13": res_25_10_mfcc,
        "speed_sweep": {"USB": sw_usb, "COM_921600": sw_com_921, "COM_2000000": sw_com_2m},
    }
    with open("mission3_optimized_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Load baseline to plot before vs after
    with open("mission3_baseline_results.json") as f:
        base = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    labels = ["Starter DFT\n(USB)", "Optimized FFT\n(USB 30/20)", "Optimized FFT\n(COM 30/20)", "Optimized FFT\n(USB 25/10 MFCC)"]
    vals_ms = [
        base["usb"]["compute_us_avg"] / 1000.0,
        res_usb["compute_us_avg"] / 1000.0,
        res_com["compute_us_avg"] / 1000.0,
        res_25_10_mfcc["compute_us_avg"] / 1000.0,
    ]
    bars = axes[0].bar(labels, vals_ms, color=["tab:red", "tab:green", "tab:blue", "tab:purple"])
    axes[0].axhline(20.0, color="k", ls="--", label="20 ms hop budget")
    axes[0].axhline(10.0, color="gray", ls=":", label="10 ms hop budget")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Compute time per frame (ms, log scale)")
    axes[0].set_title("Mission 3: Board Compute Time Before vs After")
    for b_bar, v in zip(bars, vals_ms):
        axes[0].text(b_bar.get_x() + b_bar.get_width() / 2, v * 1.15, f"{v:.2f} ms", ha="center", fontsize=8)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis="y")

    axes[1].plot(lag_usb * 1000.0, label="USB (COM3) lag (ms)", lw=1.2)
    axes[1].plot(lag_com * 1000.0, label="COM (COM7 @ 921600) lag (ms)", lw=1.2, alpha=0.8)
    axes[1].set_xlabel("Frame number (10 s @ hop=20 ms)")
    axes[1].set_ylabel("Arrival lag after sample due (ms)")
    axes[1].set_title("Mission 3: Real-Time Feature Arrival Lag (Optimized)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("mission3_speedup.png", dpi=150)
    print("Saved mission3_optimized_results.json and mission3_speedup.png")


if __name__ == "__main__":
    main()
