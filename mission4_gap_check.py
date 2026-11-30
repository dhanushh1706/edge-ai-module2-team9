"""mission4_gap_check.py -- Mission 4: Verify skip=(10,11,200) before and after fixing first_sample alignment.
Team 9: OPTIMA
"""
import json
import sys
import numpy as np

from team_audio import get_clip
from audio_utils import pack
from board_link import Board

TEAM = 9
PORT = "COM3"
FS = 16000


def run_check(tag: str):
    # 16 seconds (> 200 packets at 320 samples/pkt = 50 pkts/s -> 800 packets)
    xs = [get_clip(TEAM, i, fs=FS, antialias=True) for i in range(16)]
    x = np.concatenate(xs)
    payload = pack(x, fmt="i16", scale=1.0)

    b = Board(PORT)
    r_ok = b.stream(payload, fs=FS, fmt="i16", scale=1.0, win=480, hop=320, nfft=512,
                    mels=40, feat=True, store="none", speed=4.0, samples_per_packet=320, skip=())
    r_skip = b.stream(payload, fs=FS, fmt="i16", scale=1.0, win=480, hop=320, nfft=512,
                      mels=40, feat=True, store="none", speed=4.0, samples_per_packet=320, skip=(10, 11, 200))
    b.close()

    fs_ok = r_ok["first_sample"]
    fs_skip = r_skip["first_sample"]

    # Check clip index shift at the end (last frame, originally in clip 15)
    orig_last_first = int(fs_ok[-1])
    skip_last_first = int(fs_skip[-1])

    # Identify frames in ok stream whose first_sample is missing in skip stream (if aligned)
    missing_firsts = sorted(set(fs_ok.tolist()) - set(fs_skip.tolist()))

    out = {
        "tag": tag,
        "ok_board": r_ok["board"],
        "skip_board": r_skip["board"],
        "ok_expected_features": r_ok["expected_features"],
        "skip_expected_features": r_skip["expected_features"],
        "skip_got_features": len(fs_skip),
        "skip_lost_features": r_skip["lost_features"],
        "sample_after_pkt12_firsts": fs_skip[8:14].tolist(),
        "sample_after_pkt200_firsts": fs_skip[194:202].tolist(),
        "orig_last_first_sample": orig_last_first,
        "skip_last_first_sample": skip_last_first,
        "end_shift_samples": skip_last_first - orig_last_first,
        "missing_first_samples": missing_firsts[:20],
        "missing_count": len(missing_firsts),
    }
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "before"
    res = run_check(tag)
    with open(f"mission4_gap_{tag}.json", "w") as f:
        json.dump(res, f, indent=2)
