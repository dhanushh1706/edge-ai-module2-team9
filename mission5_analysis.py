"""mission5_analysis.py -- Mission 5: Laptop vs Board domain shift, heatmaps, and nearest-centroid classifier.
Team 9: OPTIMA
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from team_audio import CLASSES, CLIPS_PER_CLASS, clip_list, get_clip
from audio_utils import pack, unpack, features
from board_link import Board

TEAM = 9
PORT = "COM3"


def stream_setting(fs: int, fmt: str, scale: float, antialias: bool,
                   win: int, hop: int, nfft: int, mels: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stream all 144 clips with given settings; return (board_clean (144,49,40), laptop_orig, numpy_quant)."""
    clips = clip_list(TEAM)
    orig_clips = [get_clip(TEAM, cid, fs=fs, antialias=antialias) for cid, _ in clips]
    full = np.concatenate(orig_clips)
    payload = pack(full, fmt=fmt, scale=scale)

    b = Board(PORT)
    r = b.stream(payload, fs=fs, fmt=fmt, scale=scale, win=win, hop=hop, nfft=nfft,
                 mels=mels, mfcc=0, feat=True, store="none", speed=4.0, samples_per_packet=320)
    b.close()
    assert r["board"]["seq_gaps"] == 0 and r["board"]["bad_crc"] == 0 and r["lost_features"] == 0

    first_all = r["first_sample"]
    keep = (first_all // fs) == ((first_all + win - 1) // fs)
    board_clean = r["features"][keep].reshape(len(clips), 49, mels).astype(np.float32)

    laptop_ref_clips = [get_clip(TEAM, cid, fs=fs, antialias=True) for cid, _ in clips]
    laptop_orig = np.stack([features(x, fs=fs, win=win, hop=hop, nfft=nfft, mels=mels) for x in laptop_ref_clips])

    q_clips = [unpack(pack(x, fmt=fmt, scale=scale), fmt=fmt, scale=scale) for x in orig_clips]
    numpy_quant = np.stack([features(x, fs=fs, win=win, hop=hop, nfft=nfft, mels=mels) for x in q_clips])
    return board_clean, laptop_orig, numpy_quant


def diff_stats(board_f: np.ndarray, ref_f: np.ndarray) -> dict:
    diff = np.abs(board_f - ref_f)  # (144, 49, 40)
    per_band_mean = diff.mean(axis=(0, 1))
    per_band_max = diff.max(axis=(0, 1))
    per_class = {}
    for c_idx, cls in enumerate(CLASSES):
        sl = diff[c_idx * CLIPS_PER_CLASS:(c_idx + 1) * CLIPS_PER_CLASS]
        per_class[cls] = {"mean_db": float(sl.mean()), "max_db": float(sl.max())}
    return {
        "mean_db": float(diff.mean()),
        "max_db": float(diff.max()),
        "per_band_mean_db": [round(float(v), 5) for v in per_band_mean],
        "per_band_max_db": [round(float(v), 5) for v in per_band_max],
        "per_class": per_class,
    }


def clip_vectors(feat_3d: np.ndarray) -> np.ndarray:
    """(144, 49, 40) -> (144, 80) using per-clip mean and std of each mel band."""
    return np.concatenate([feat_3d.mean(axis=1), feat_3d.std(axis=1)], axis=1)


def nearest_centroid_eval(train_laptop: np.ndarray, test_vecs: np.ndarray,
                          y_train: np.ndarray, y_test: np.ndarray) -> dict:
    mu = train_laptop.mean(axis=0, keepdims=True)
    sd = np.maximum(train_laptop.std(axis=0, keepdims=True), 1e-8)
    Xtr = (train_laptop - mu) / sd
    Xte = (test_vecs - mu) / sd
    centroids = np.stack([Xtr[y_train == c].mean(axis=0) for c in range(len(CLASSES))])
    dists = np.sum((Xte[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    preds = np.argmin(dists, axis=1)
    acc = float(np.mean(preds == y_test))
    per_cls = {CLASSES[c]: float(np.mean(preds[y_test == c] == c)) for c in range(len(CLASSES))}
    return {"accuracy": acc, "correct": int(np.sum(preds == y_test)), "total": int(len(y_test)), "per_class_acc": per_cls}


def main():
    clips = clip_list(TEAM)
    y_all = np.array([cid // CLIPS_PER_CLASS for cid, _ in clips])
    # Stratified 2/3 train (first 16 clips/class), 1/3 test (last 8 clips/class)
    train_mask = np.array([(cid % CLIPS_PER_CLASS) < 16 for cid, _ in clips])
    test_mask = ~train_mask
    y_train, y_test = y_all[train_mask], y_all[test_mask]

    # Setting 1: Load 16 kHz i16 S=1.0 from Mission 4's team_09_dataset.npz!
    ds = np.load("team_09_dataset.npz")
    board_16_i16 = ds["features"].reshape(144, 49, 40)
    orig_16_clips = [get_clip(TEAM, cid, fs=16000, antialias=True) for cid, _ in clips]
    laptop_16 = np.stack([features(x, fs=16000, win=480, hop=320, nfft=512, mels=40) for x in orig_16_clips])
    quant_16_i16 = np.stack([features(unpack(pack(x, "i16", 1.0), "i16", 1.0), 16000, 480, 320, 512, 40) for x in orig_16_clips])

    # Settings 2, 3, 4 streamed on the board
    print("Streaming Setting 2: 16 kHz i8 S=1.0...")
    board_16_i8_s1, _, quant_16_i8_s1 = stream_setting(16000, "i8", 1.0, True, 480, 320, 512, 40)
    print("Streaming Setting 3: 16 kHz i8 S=0.25...")
    board_16_i8_s025, _, quant_16_i8_s025 = stream_setting(16000, "i8", 0.25, True, 480, 320, 512, 40)
    print("Streaming Setting 4: 8 kHz i16 S=1.0 antialias=False (vs 8 kHz filtered laptop)...")
    board_8_noaa, laptop_8_aa, quant_8_noaa = stream_setting(8000, "i16", 1.0, False, 240, 160, 256, 40)

    settings = [
        ("16k_i16_S1.0", board_16_i16, laptop_16, quant_16_i16),
        ("16k_i8_S1.0",  board_16_i8_s1, laptop_16, quant_16_i8_s1),
        ("16k_i8_S0.25", board_16_i8_s025, laptop_16, quant_16_i8_s025),
        ("8k_i16_noAA",  board_8_noaa, laptop_8_aa, quant_8_noaa),
    ]

    report = {}
    V_lap16 = clip_vectors(laptop_16)
    V_lap8 = clip_vectors(laptop_8_aa)

    lap16_eval = nearest_centroid_eval(V_lap16[train_mask], V_lap16[test_mask], y_train, y_test)
    lap8_eval = nearest_centroid_eval(V_lap8[train_mask], V_lap8[test_mask], y_train, y_test)
    report["laptop_16k_f32"] = lap16_eval
    report["laptop_8k_aa_f32"] = lap8_eval
    print(f"Laptop 16k f32 test acc: {lap16_eval['accuracy']*100:.2f}% ({lap16_eval['correct']}/{lap16_eval['total']})")
    print(f"Laptop  8k f32 test acc: {lap8_eval['accuracy']*100:.2f}% ({lap8_eval['correct']}/{lap8_eval['total']})")

    for name, b_f, lap_ref, q_ref in settings:
        vs_lap = diff_stats(b_f, lap_ref)
        vs_q = diff_stats(b_f, q_ref)
        V_b = clip_vectors(b_f)
        V_tr = V_lap8[train_mask] if name.startswith("8k") else V_lap16[train_mask]
        clf_res = nearest_centroid_eval(V_tr, V_b[test_mask], y_train, y_test)
        report[name] = {
            "board_vs_laptop_orig": vs_lap,
            "board_vs_numpy_same_quant": vs_q,
            "classifier_on_board_test": clf_res,
        }
        print(f"[{name}] vs laptop: mean={vs_lap['mean_db']:.4f} dB, max={vs_lap['max_db']:.4f} dB | "
              f"vs same-quant NumPy: mean={vs_q['mean_db']:.5f} dB, max={vs_q['max_db']:.5f} dB | "
              f"clf_acc={clf_res['accuracy']*100:.2f}%")

    with open("mission5_results.json", "w") as f:
        json.dump(report, f, indent=2)

    # Plot heatmaps of |board - laptop| (144 clips x 40 mel bands, averaged over 49 frames per clip)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    for ax, (name, b_f, lap_ref, _) in zip(axes.flat, settings):
        err_clip_band = np.abs(b_f - lap_ref).mean(axis=1)  # (144, 40)
        vmax = 0.5 if name == "16k_i16_S1.0" else 15.0
        im = ax.imshow(err_clip_band.T, origin="lower", aspect="auto", cmap="inferno", vmin=0, vmax=vmax)
        for boundary in range(24, 144, 24):
            ax.axvline(boundary - 0.5, color="cyan", ls="--", lw=0.7)
        ax.set_title(f"{name} | mean={report[name]['board_vs_laptop_orig']['mean_db']:.3f} dB, "
                     f"max={report[name]['board_vs_laptop_orig']['max_db']:.2f} dB")
        ax.set_ylabel("Mel band (0..39)")
        ax.set_xlabel("Clip index (24 per class: on, off, stop, go, _unk, _sil)")
        fig.colorbar(im, ax=ax, label="Mean |Board - Laptop| (dB)")
    fig.suptitle("Mission 5: Domain Shift Heatmaps (Board vs Original Float32 Laptop Features)")
    plt.tight_layout()
    plt.savefig("mission5_heatmaps.png", dpi=150)

    # Plot classifier accuracy comparison
    fig2, ax2 = plt.subplots(figsize=(8, 4.5))
    bar_names = ["Laptop\n16k f32", "Board\n16k i16 S=1", "Board\n16k i8 S=1", "Board\n16k i8 S=0.25",
                 "Laptop\n8k AA f32", "Board\n8k i16 no-AA"]
    accs = [
        report["laptop_16k_f32"]["accuracy"] * 100,
        report["16k_i16_S1.0"]["classifier_on_board_test"]["accuracy"] * 100,
        report["16k_i8_S1.0"]["classifier_on_board_test"]["accuracy"] * 100,
        report["16k_i8_S0.25"]["classifier_on_board_test"]["accuracy"] * 100,
        report["laptop_8k_aa_f32"]["accuracy"] * 100,
        report["8k_i16_noAA"]["classifier_on_board_test"]["accuracy"] * 100,
    ]
    bars = ax2.bar(bar_names, accs, color=["#2b5c8f", "#2ca02c", "#ff7f0e", "#d62728", "#6b6ecf", "#8c564b"])
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Test Accuracy (%) (48 held-out clips)")
    ax2.set_title("Mission 5: Nearest-Centroid Accuracy (Trained on Laptop Features)")
    for b_bar, v in zip(bars, accs):
        ax2.text(b_bar.get_x() + b_bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)
    ax2.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("mission5_accuracy.png", dpi=150)
    print("Saved mission5_results.json, mission5_heatmaps.png, and mission5_accuracy.png")


if __name__ == "__main__":
    main()
