"""mission1_pipe.py -- Mission 1: The pipe (data rate and data type)
Team 9: OPTIMA
Runs real throughput benchmarks on COM (UART bridge) and USB (native CDC),
tests packet-size overhead, and fills the real-time feasibility table.
"""
import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from board_link import Board
from team_audio import get_clip

TEAM = 9
USB_PORT = "COM3"
COM_PORT = "COM7"


def make_payload(n_seconds: float, fs: int, fmt: str) -> bytes:
    """Create deterministic packed audio payload of n_seconds from Team 9 clip 0."""
    x = get_clip(TEAM, 0, fs=fs, antialias=True)
    reps = int(np.ceil(n_seconds))
    x = np.tile(x, reps)[: int(round(n_seconds * fs))]
    if fmt == "f32":
        return x.astype("<f4").tobytes()
    elif fmt == "i16":
        q = np.clip(np.round(x * 32767.0), -32768, 32767).astype("<i2")
        return q.tobytes()
    elif fmt == "i8":
        q = np.clip(np.round(x * 127.0), -128, 127).astype(np.int8)
        return q.tobytes()
    raise ValueError(fmt)


def bench_stream(b: Board, payload: bytes, fs: int, fmt: str, speed: float = 0.0,
                 samples_per_packet: int = 320) -> dict:
    """Run stream() and measure both board-side and wall-clock throughput."""
    t0 = time.perf_counter()
    r = b.stream(payload, fs=fs, fmt=fmt, feat=False, store="none",
                 speed=speed, samples_per_packet=samples_per_packet)
    wall_s = time.perf_counter() - t0
    bd = r["board"] or {}
    board_ms = max(1, int(bd.get("ms", 0)))
    nbytes = r["bytes_sent"]
    pkt_bytes = samples_per_packet * {"f32": 4, "i16": 2, "i8": 1}[fmt]
    wire_ratio = (pkt_bytes + 13) / pkt_bytes
    return {
        "bytes_sent": nbytes,
        "packets_sent": r["packets_sent"],
        "send_seconds_pyserial": r["send_seconds"],
        "wall_seconds_e2e": wall_s,
        "board_ms": int(bd.get("ms", 0)),
        "board_bps": nbytes / (board_ms / 1000.0),
        "wall_bps": nbytes / wall_s,
        "pyserial_bps": nbytes / max(1e-6, r["send_seconds"]),
        "wire_bps_board": (nbytes * wire_ratio) / (board_ms / 1000.0),
        "frames_ok": bd.get("frames_ok", 0),
        "bad_crc": bd.get("bad_crc", -1),
        "seq_gaps": bd.get("seq_gaps", -1),
        "uart_errors": bd.get("uart_errors", -1),
        "samples": bd.get("samples", 0),
    }


def main():
    results = {"team": TEAM, "usb_port": USB_PORT, "com_port": COM_PORT}

    # Payload for speed=0 benchmarks: 4 s of 16 kHz i16 = 128,000 bytes (~1 s at 115200 is ~11s -> use 1s for 115200)
    pay_1s_i16 = make_payload(1.0, 16000, "i16")   # 32,000 bytes
    pay_4s_i16 = make_payload(4.0, 16000, "i16")   # 128,000 bytes

    # 1. Warmup + Speed vs Baud on COM7 and COM3
    baud_rates = [115200, 921600, 2000000]
    com_baud_res = {}
    usb_baud_res = {}

    print("=== 1. Baud sweep on COM port (COM7) ===")
    b_com = Board(COM_PORT, baud=921600)
    assert b_com.ping(), "COM7 ping failed"
    # Warm-up run
    _ = bench_stream(b_com, pay_1s_i16, 16000, "i16", speed=0.0, samples_per_packet=320)
    for baud in baud_rates:
        b_com.set_baud(baud)
        time.sleep(0.1)
        assert b_com.ping(), f"COM7 ping failed at {baud}"
        pay = pay_1s_i16 if baud == 115200 else pay_4s_i16
        res = bench_stream(b_com, pay, 16000, "i16", speed=0.0, samples_per_packet=320)
        com_baud_res[str(baud)] = res
        print(f"  COM7 @ {baud:7d}: board={res['board_bps']:9.1f} B/s  wall={res['wall_bps']:9.1f} B/s  "
              f"pyserial={res['pyserial_bps']:10.1f} B/s  gaps={res['seq_gaps']} crc={res['bad_crc']} uerr={res['uart_errors']}")
    # Reset COM7 back to default 921600
    b_com.set_baud(921600)
    b_com.close()

    print("\n=== 2. Baud sweep on USB CDC port (COM3) ===")
    b_usb = Board(USB_PORT, baud=921600)
    assert b_usb.ping(), "COM3 ping failed"
    first_usb = bench_stream(b_usb, pay_4s_i16, 16000, "i16", speed=0.0, samples_per_packet=320)
    print(f"  COM3 first (warm-up) run: board={first_usb['board_bps']:9.1f} B/s  wall={first_usb['wall_bps']:9.1f} B/s")
    usb_baud_res["warmup_921600"] = first_usb
    for baud in baud_rates:
        b_usb.ser.baudrate = baud  # CDC ignores baud, test host-side baud setting too
        res = bench_stream(b_usb, pay_4s_i16, 16000, "i16", speed=0.0, samples_per_packet=320)
        usb_baud_res[str(baud)] = res
        print(f"  COM3 @ {baud:7d}: board={res['board_bps']:9.1f} B/s  wall={res['wall_bps']:9.1f} B/s  "
              f"pyserial={res['pyserial_bps']:10.1f} B/s  gaps={res['seq_gaps']} crc={res['bad_crc']}")
    b_usb.close()

    results["com_baud"] = com_baud_res
    results["usb_baud"] = usb_baud_res

    # 3. Packet size sweep (samples_per_packet = 8, 64, 320, 1024) on both ports
    pkt_sizes = [8, 64, 320, 1024]
    pkt_res = {"COM_921600": {}, "USB": {}}
    pay_2s_i16 = make_payload(2.0, 16000, "i16")  # 64,000 bytes

    print("\n=== 3. Packet size sweep (samples_per_packet, i16) ===")
    b_com = Board(COM_PORT, baud=921600)
    for spp in pkt_sizes:
        res = bench_stream(b_com, pay_2s_i16, 16000, "i16", speed=0.0, samples_per_packet=spp)
        pkt_res["COM_921600"][str(spp)] = res
        print(f"  COM7 spp={spp:4d} (pl={spp*2:4d}B + 13B): board={res['board_bps']:9.1f} B/s  "
              f"wall={res['wall_bps']:9.1f} B/s  pkts={res['packets_sent']} gaps={res['seq_gaps']} crc={res['bad_crc']}")
    b_com.close()

    b_usb = Board(USB_PORT, baud=921600)
    for spp in pkt_sizes:
        res = bench_stream(b_usb, pay_2s_i16, 16000, "i16", speed=0.0, samples_per_packet=spp)
        pkt_res["USB"][str(spp)] = res
        print(f"  USB  spp={spp:4d} (pl={spp*2:4d}B + 13B): board={res['board_bps']:9.1f} B/s  "
              f"wall={res['wall_bps']:9.1f} B/s  pkts={res['packets_sent']} gaps={res['seq_gaps']} crc={res['bad_crc']}")
    b_usb.close()
    results["packet_sizes"] = pkt_res

    # 4. Real-time feasibility table (speed=1.0, 2 seconds per test)
    rt_configs = [
        (16000, "f32", 320),
        (16000, "i16", 320),
        (16000, "i8",  320),
        (8000,  "i16", 160),
        (8000,  "i8",  160),
    ]
    rt_res = {}
    print("\n=== 4. Real-time table (speed=1.0, 2s clips) ===")
    for port_label, port, baud in [("COM_115200", COM_PORT, 115200),
                                   ("COM_921600", COM_PORT, 921600),
                                   ("USB",        USB_PORT, 921600)]:
        rt_res[port_label] = {}
        b = Board(port, baud=921600 if port == USB_PORT else 921600)
        if port == COM_PORT and baud != 921600:
            b.set_baud(baud)
        for fs, fmt, spp in rt_configs:
            key = f"{fs}_{fmt}"
            pay = make_payload(2.0, fs, fmt)
            res = bench_stream(b, pay, fs, fmt, speed=1.0, samples_per_packet=spp)
            target_bps = fs * {"f32": 4, "i16": 2, "i8": 1}[fmt]
            ok = (res["seq_gaps"] == 0 and res["bad_crc"] == 0 and res["uart_errors"] == 0
                  and res["samples"] == 2 * fs and res["wall_seconds_e2e"] <= 2.3)
            res["target_bps"] = target_bps
            res["realtime_ok"] = ok
            rt_res[port_label][key] = res
            print(f"  {port_label:10s} {key:9s} (need {target_bps:5d} B/s): wall={res['wall_seconds_e2e']:.3f}s "
                  f"board_ms={res['board_ms']} gaps={res['seq_gaps']} crc={res['bad_crc']} "
                  f"uerr={res['uart_errors']} ok={ok}")
        if port == COM_PORT and baud != 921600:
            b.set_baud(921600)
        b.close()
    results["realtime_table"] = rt_res

    with open("mission1_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # 5. Plot Mission 1 figures
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: Speed vs Baud for COM7 vs USB
    bauds = [115200, 921600, 2000000]
    com_bps = [com_baud_res[str(b)]["board_bps"] / 1000.0 for b in bauds]
    usb_bps = [usb_baud_res[str(b)]["board_bps"] / 1000.0 for b in bauds]
    theo_uart = [b / 10.0 / 1000.0 for b in bauds]

    x_idx = np.arange(len(bauds))
    axes[0].plot(x_idx, com_bps, "o-", linewidth=2, label="COM7 (CH343 UART) measured")
    axes[0].plot(x_idx, theo_uart, "--", color="gray", label="UART 8N1 theoretical (baud/10)")
    axes[0].plot(x_idx, usb_bps, "s-", linewidth=2, label="COM3 (Native USB CDC) measured")
    axes[0].set_xticks(x_idx, [f"{b:,}" for b in bauds])
    axes[0].set_xlabel("Configured Baud Rate (bps)")
    axes[0].set_ylabel("Measured Payload Throughput (KB/s)")
    axes[0].set_title("Mission 1: Throughput vs Baud Rate (COM vs USB)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Right: Packet size vs Throughput
    com_pkt = [pkt_res["COM_921600"][str(s)]["board_bps"] / 1000.0 for s in pkt_sizes]
    usb_pkt = [pkt_res["USB"][str(s)]["board_bps"] / 1000.0 for s in pkt_sizes]
    axes[1].plot(pkt_sizes, com_pkt, "o-", linewidth=2, label="COM7 @ 921,600 baud")
    axes[1].plot(pkt_sizes, usb_pkt, "s-", linewidth=2, label="COM3 (Native USB CDC)")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(pkt_sizes, [str(s) for s in pkt_sizes])
    axes[1].set_xlabel("samples_per_packet (int16, 13B header+CRC overhead)")
    axes[1].set_ylabel("Measured Payload Throughput (KB/s)")
    axes[1].set_title("Mission 1: Effect of Packet Size on Throughput")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("mission1_plots.png", dpi=150)
    print("\nSaved mission1_results.json and mission1_plots.png")


if __name__ == "__main__":
    main()
