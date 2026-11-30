"""mission2_store_test.py -- Mission 2: Stream 144 clips to PSRAM, SAVE to LittleFS flash, and verify across power cycle.
Team 9: OPTIMA
Usage:
  python mission2_store_test.py save
  python mission2_store_test.py verify
"""
import json
import sys
import zlib
import numpy as np

from board_link import Board
from team_audio import clip_list, get_clip
from audio_utils import pack

TEAM = 9
PORT = "COM3"
FS = 16000
FMT = "i16"
SCALE = 1.0


def build_all_clips_payload():
    clips = clip_list(TEAM)
    xs = [get_clip(TEAM, cid, fs=FS, antialias=True) for cid, _ in clips]
    full = np.concatenate(xs)
    payload = pack(full, fmt=FMT, scale=SCALE)
    return payload, zlib.crc32(payload)


def do_save():
    payload, sent_crc = build_all_clips_payload()
    print(f"Prepared {len(payload):,} bytes (144 clips @ {FS} Hz {FMT}), sent CRC32 = {sent_crc:08x}")

    b = Board(PORT)
    info_before = b.info()
    print("Info before stream:", info_before)

    # Stream at speed=4.0 (128 KB/s) with feat=False, store="psram"
    r = b.stream(payload, fs=FS, fmt=FMT, scale=SCALE, feat=False,
                 store="psram", max_bytes=len(payload), speed=4.0, samples_per_packet=320)
    print("Stream summary:", r["board"])
    assert r["board"]["seq_gaps"] == 0, f"seq_gaps={r['board']['seq_gaps']}"
    assert r["board"]["bad_crc"] == 0, f"bad_crc={r['board']['bad_crc']}"
    assert r["board"]["stored"] == len(payload), f"stored={r['board']['stored']}"

    crc_psram = b.crc("psram")
    print("CRC psram:", crc_psram)
    assert crc_psram["crc"] == sent_crc, f"PSRAM CRC mismatch: {crc_psram['crc']:08x} != {sent_crc:08x}"

    save_res = b.save()
    print("SAVE result:", save_res)
    assert save_res["crc"] == sent_crc, f"SAVE CRC mismatch: {save_res['crc']:08x} != {sent_crc:08x}"

    crc_flash = b.crc("flash")
    print("CRC flash:", crc_flash)
    assert crc_flash["crc"] == sent_crc

    info_after = b.info()
    print("Info after SAVE:", info_after)
    b.close()

    meta = {
        "sent_bytes": len(payload),
        "sent_crc_hex": f"{sent_crc:08x}",
        "sent_crc_int": sent_crc,
        "info_before": info_before,
        "stream_board": r["board"],
        "crc_psram": crc_psram,
        "save_res": save_res,
        "crc_flash_before_unplug": crc_flash,
        "info_after": info_after,
    }
    with open("mission2_store_results.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("Saved mission2_store_results.json. Ready for unplug/replug test!")


def do_verify():
    payload, sent_crc = build_all_clips_payload()
    with open("mission2_store_results.json") as f:
        meta = json.load(f)

    b = Board(PORT)
    info_replug = b.info()
    crc_psram = b.crc("psram")
    crc_flash = b.crc("flash")
    print("Info after replug:", info_replug)
    print("CRC psram after replug:", crc_psram)
    print("CRC flash after replug:", crc_flash)

    dumped = b.dump("flash")
    dumped_crc = zlib.crc32(dumped)
    b.close()

    match_bytes = (dumped == payload)
    print(f"Dumped {len(dumped):,} bytes from flash; CRC={dumped_crc:08x}, expected={sent_crc:08x}, exact_byte_match={match_bytes}")
    assert len(dumped) == len(payload)
    assert dumped_crc == sent_crc
    assert match_bytes

    meta["after_unplug"] = {
        "info_replug": info_replug,
        "crc_psram_after_replug": crc_psram,
        "crc_flash_after_replug": crc_flash,
        "dumped_bytes": len(dumped),
        "dumped_crc_hex": f"{dumped_crc:08x}",
        "exact_byte_match": match_bytes,
    }
    with open("mission2_store_results.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("Persistence verified 100%!")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "save"
    if mode == "save":
        do_save()
    elif mode == "verify":
        do_verify()
    else:
        raise ValueError("use 'save' or 'verify'")
