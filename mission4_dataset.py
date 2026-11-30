"""mission4_dataset.py -- Mission 4: Stream all 144 clips at speed=1.0, account for every frame,
drop boundary-straddling frames, save dataset (.npz + .csv), and save recording to flash.
Team 9: OPTIMA
"""
import csv
import json
import zlib
import numpy as np

from team_audio import CLASSES, clip_list, get_clip
from audio_utils import pack
from board_link import Board

TEAM = 9
PORT = "COM3"
FS = 16000
FMT = "i16"
SCALE = 1.0
WIN = 480
HOP = 320
NFFT = 512
MELS = 40
SPP = 320


def main():
    clips = clip_list(TEAM)
    xs = [get_clip(TEAM, cid, fs=FS, antialias=True) for cid, _ in clips]
    full = np.concatenate(xs)
    payload = pack(full, fmt=FMT, scale=SCALE)
    sent_crc = zlib.crc32(payload)

    n_samples = len(full)
    pred_packets = len(payload) // (SPP * 2)
    pred_features = 1 + (n_samples - WIN) // HOP
    print(f"Predicted: samples={n_samples:,}, data_packets={pred_packets:,}, "
          f"frames_ok={pred_packets + 1:,}, expected_features={pred_features:,}, crc={sent_crc:08x}")

    b = Board(PORT)
    r = b.stream(payload, fs=FS, fmt=FMT, scale=SCALE, win=WIN, hop=HOP, nfft=NFFT,
                 mels=MELS, mfcc=0, feat=True, store="psram", max_bytes=len(payload),
                 speed=1.0, samples_per_packet=SPP)
    save_res = b.save()
    crc_flash = b.crc("flash")
    b.close()

    bd = r["board"]
    print("Board summary:", bd)
    print("SAVE:", save_res, "CRC flash:", crc_flash)

    # Verify zero loss across every counter
    assert r["packets_sent"] == pred_packets
    assert bd["frames_ok"] == pred_packets + 1
    assert bd["seq_gaps"] == 0
    assert bd["bad_crc"] == 0
    assert bd["dup"] == 0
    assert bd["samples"] == n_samples
    assert bd["stored"] == len(payload)
    assert r["expected_features"] == pred_features
    assert r["lost_features"] == 0
    assert r["bad_crc_back"] == 0
    assert save_res["crc"] == sent_crc
    assert crc_flash["crc"] == sent_crc

    # Label frames using first_sample and drop boundary-straddling frames
    feats_all = r["features"]
    first_all = r["first_sample"]
    us_all = r["compute_us"]

    c_start = first_all // FS
    c_end = (first_all + WIN - 1) // FS
    keep = (c_start == c_end)
    n_straddle = int(np.sum(~keep))

    feats_clean = feats_all[keep].astype(np.float32)
    first_clean = first_all[keep].astype(np.int64)
    us_clean = us_all[keep].astype(np.int32)
    clip_ids = c_start[keep].astype(np.int32)

    clip_to_label = {cid: lab for cid, lab in clips}
    label_to_id = {lab: idx for idx, lab in enumerate(CLASSES)}
    labels = np.array([clip_to_label[int(cid)] for cid in clip_ids])
    label_ids = np.array([label_to_id[str(lab)] for lab in labels], dtype=np.int32)

    frames_per_class = {lab: int(np.sum(labels == lab)) for lab in CLASSES}
    print(f"Kept {len(feats_clean):,} pure frames (dropped {n_straddle} straddling frames).")
    print("Frames per class:", frames_per_class)

    # Save .npz
    np.savez_compressed(
        "team_09_dataset.npz",
        features=feats_clean,
        label=labels,
        label_id=label_ids,
        clip_id=clip_ids,
        first_sample=first_clean,
        compute_us=us_clean,
        classes=np.array(CLASSES),
        team=np.int32(TEAM),
        fs=np.int32(FS),
        fmt=np.array(FMT),
        scale=np.float32(SCALE),
        win=np.int32(WIN),
        hop=np.int32(HOP),
        nfft=np.int32(NFFT),
        mels=np.int32(MELS),
    )

    # Save .csv too for easy inspection
    with open("team_09_dataset.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "label", "label_id", "first_sample", "compute_us"] + [f"mel_{i}" for i in range(MELS)])
        for cid, lab, lid, fs_i, us_i, row in zip(clip_ids, labels, label_ids, first_clean, us_clean, feats_clean):
            w.writerow([int(cid), str(lab), int(lid), int(fs_i), int(us_i)] + [f"{v:.5f}" for v in row])

    # Save all raw received frames too (including straddling) for Mission 5 exact alignment
    np.savez_compressed(
        "team_09_raw_144_board.npz",
        features=feats_all.astype(np.float32),
        first_sample=first_all,
        compute_us=us_all,
        lag_s=r["lag_s"],
    )

    summary = {
        "team": TEAM,
        "predicted": {
            "samples": n_samples,
            "data_packets": pred_packets,
            "frames_ok": pred_packets + 1,
            "expected_features": pred_features,
            "bytes": len(payload),
            "crc_hex": f"{sent_crc:08x}",
        },
        "actual_laptop": {
            "packets_sent": r["packets_sent"],
            "bytes_sent": r["bytes_sent"],
            "send_seconds": r["send_seconds"],
            "expected_features": r["expected_features"],
            "got_features": len(feats_all),
            "lost_features": r["lost_features"],
            "bad_crc_back": r["bad_crc_back"],
            "lag_s_avg": float(np.mean(r["lag_s"])),
            "lag_s_max": float(np.max(r["lag_s"])),
        },
        "board": bd,
        "save": save_res,
        "crc_flash": crc_flash,
        "dataset": {
            "total_frames_received": int(len(feats_all)),
            "straddling_dropped": n_straddle,
            "clean_frames": int(len(feats_clean)),
            "frames_per_class": frames_per_class,
        },
    }
    with open("mission4_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved team_09_dataset.npz, team_09_dataset.csv, and mission4_results.json")


if __name__ == "__main__":
    main()
