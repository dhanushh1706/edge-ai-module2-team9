"""build_report.py -- Build the complete Module 2 submission PDF from verified JSON results & plots.
Team 9: OPTIMA
"""
import json
import os
import subprocess

BASE = os.path.dirname(os.path.abspath(__file__))


def load_json(name):
    with open(os.path.join(BASE, name), encoding="utf-8") as f:
        return json.load(f)


def main():
    m1 = load_json("mission1_results.json")
    m2_off = load_json("mission2_offline_results.json")
    m2_st = load_json("mission2_store_results.json")
    m3_base = load_json("mission3_baseline_results.json")
    m3_opt = load_json("mission3_optimized_results.json")
    m4_gap_b = load_json("mission4_gap_before.json")
    m4_gap_a = load_json("mission4_gap_after.json")
    m4 = load_json("mission4_results.json")
    m5 = load_json("mission5_results.json")

    def img_uri(fname):
        return "file:///" + os.path.join(BASE, fname).replace("\\", "/")

    # Helper to format Mission 1 RT table rows
    rt_configs = [
        ("16000_f32", "16 kHz float32", "64,000"),
        ("16000_i16", "16 kHz int16", "32,000"),
        ("16000_i8",  "16 kHz int8", "16,000"),
        ("8000_i16",  "8 kHz int16", "16,000"),
        ("8000_i8",   "8 kHz int8", "8,000"),
    ]
    rt_rows = ""
    for key, label, req_bps in rt_configs:
        c115 = m1["realtime_table"]["COM_115200"][key]
        c921 = m1["realtime_table"]["COM_921600"][key]
        usb = m1["realtime_table"]["USB"][key]
        rt_rows += (
            f"<tr><td>{label}</td><td>{req_bps}</td>"
            f"<td>{'YES' if c115['realtime_ok'] else 'NO'} ({c115['wall_seconds_e2e']:.2f}s)</td>"
            f"<td>{'YES' if c921['realtime_ok'] else 'NO'} ({c921['wall_seconds_e2e']:.2f}s)</td>"
            f"<td>{'YES' if usb['realtime_ok'] else 'NO'} ({usb['wall_seconds_e2e']:.2f}s)</td></tr>\n"
        )

    # Packet size rows
    pkt_rows = ""
    for spp in ["8", "64", "320", "1024"]:
        c = m1["packet_sizes"]["COM_921600"][spp]
        u = m1["packet_sizes"]["USB"][spp]
        pl_b = int(spp) * 2
        eff = 100.0 * pl_b / (pl_b + 13)
        pkt_rows += (
            f"<tr><td>{spp}</td><td>{pl_b} B (+13 B = {pl_b+13} B)</td><td>{eff:.1f}%</td>"
            f"<td>{c['board_bps']:,.0f} B/s (gaps={c['seq_gaps']}, crc={c['bad_crc']})</td>"
            f"<td>{u['board_bps']:,.0f} B/s (gaps={u['seq_gaps']}, crc={u['bad_crc']})</td></tr>\n"
        )

    # SQNR rows
    sqnr_rows = ""
    for fmt_key, desc in [("i16_S1.0", "int16, S = 1.0"), ("i8_S1.0", "int8, S = 1.0"),
                          ("i8_S0.5", "int8, S = 0.5"), ("i8_S0.25", "int8, S = 0.25"),
                          ("i8_S0.1", "int8, S = 0.1"), ("i8_S0.05", "int8, S = 0.05")]:
        w = m2_off["sqnr"]["word_on"][fmt_key]
        s = m2_off["sqnr"]["silence"][fmt_key]
        sqnr_rows += (
            f"<tr><td>{desc}</td>"
            f"<td>{w['sqnr_db']:.2f} dB (clip={w['clipped_samples']})</td>"
            f"<td>{s['sqnr_db']:.2f} dB (clip={s['clipped_samples']})</td></tr>\n"
        )

    # Mission 5 summary rows
    m5_rows = ""
    for key, title in [("16k_i16_S1.0", "Board 16 kHz int16 (S=1.0, AA=True)"),
                       ("16k_i8_S1.0", "Board 16 kHz int8 (S=1.0, AA=True)"),
                       ("16k_i8_S0.25", "Board 16 kHz int8 (S=0.25, AA=True)"),
                       ("8k_i16_noAA", "Board 8 kHz int16 (S=1.0, AA=False vs 8k AA)")]:
        d = m5[key]
        vl = d["board_vs_laptop_orig"]
        vq = d["board_vs_numpy_same_quant"]
        cl = d["classifier_on_board_test"]
        m5_rows += (
            f"<tr><td>{title}</td>"
            f"<td>{vl['mean_db']:.4f} dB</td><td>{vl['max_db']:.4f} dB</td>"
            f"<td>{vq['max_db']:.5f} dB</td>"
            f"<td>{cl['accuracy']*100:.2f}% ({cl['correct']}/{cl['total']})</td></tr>\n"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AI255TBD Module 2 Report — Team 9 OPTIMA</title>
<style>
  @page {{ size: A4; margin: 16mm 15mm 16mm 15mm; }}
  body {{ font-family: "Segoe UI", Arial, sans-serif; font-size: 9.8pt; line-height: 1.42; color: #1b222c; }}
  h1 {{ font-size: 18pt; color: #0f3d6e; border-bottom: 2.5px solid #0f3d6e; padding-bottom: 5px; margin-top: 0; }}
  h2 {{ font-size: 13pt; color: #0f3d6e; margin-top: 16px; border-left: 4px solid #0f3d6e; padding-left: 8px; page-break-after: avoid; }}
  h3 {{ font-size: 10.5pt; color: #1f4e79; margin: 9px 0 3px 0; page-break-after: avoid; }}
  p, li {{ margin: 3px 0 6px 0; }}
  ul {{ padding-left: 18px; margin: 4px 0 8px 0; }}
  table {{ width: 100%; border-collapse: collapse; margin: 7px 0 10px 0; font-size: 8.8pt; page-break-inside: avoid; }}
  th, td {{ border: 1px solid #c5d0dc; padding: 4px 6px; text-align: left; }}
  th {{ background: #eef4fa; color: #0f3d6e; font-weight: 600; }}
  code {{ font-family: Consolas, monospace; font-size: 8.8pt; background: #f3f6f9; padding: 1px 4px; border-radius: 3px; }}
  .cover {{ background: #f4f8fc; border: 1.5px solid #b8cde3; border-radius: 6px; padding: 14px 16px; margin-bottom: 12px; }}
  .memo-box {{ border: 1.5px solid #0f3d6e; border-radius: 6px; padding: 12px 15px; background: #fafcff; }}
  .page-break {{ page-break-before: always; }}
  figure {{ margin: 8px 0; text-align: center; page-break-inside: avoid; }}
  figure img {{ max-width: 100%; max-height: 290px; border: 1px solid #d8e0e8; border-radius: 4px; }}
  figcaption {{ font-size: 8.5pt; color: #4a5568; margin-top: 3px; }}
  .badge {{ display: inline-block; background: #0f3d6e; color: #fff; font-size: 8pt; padding: 2px 7px; border-radius: 3px; font-weight: 600; }}
</style>
</head>
<body>

<div class="cover">
  <div class="badge">AI255TBD EDGE AI · MODULE 2</div>
  <h1 style="border:none; margin:6px 0 4px 0;">The Doorbell's Ears: Sensor Data Acquisition on ESP32-S3</h1>
  <p><strong>Team 9 — OPTIMA:</strong> Keshamreddy Harshitha, Meghana, Kavyashree, Dhanush M</p>
  <p><strong>Hardware:</strong> ESP32-S3-DevKitC-1 N16R8 (240 MHz dual-core, 8 MB OPI PSRAM, 16 MB Flash) &nbsp;|&nbsp; <strong>Submission Date:</strong> 30 November 2026</p>
</div>

<div class="memo-box">
  <h2 style="margin-top:0;">Commitment Memo to the Client</h2>
  <p><strong>To:</strong> Smart Doorbell Engineering Lead &nbsp;|&nbsp; <strong>From:</strong> Team 9 (OPTIMA) &nbsp;|&nbsp; <strong>Subject:</strong> Doorbell Audio Acquisition Architecture &amp; Verification</p>
  <table>
    <tr><th style="width:28%;">Design Decision</th><th>Committed Specification &amp; Measured Justification</th></tr>
    <tr>
      <td><strong>Sampling, Filter, Format &amp; Scale</strong></td>
      <td><code>fs = 16,000 Hz</code>, hardware anti-alias low-pass filter enabled (<code>0.45 * fs = 7.2 kHz</code> cutoff before ADC sampling), <code>int16</code> little-endian PCM, fixed scale <code>S = 1.0</code>. Covers speech bandwidth (up to 8 kHz), keeps Team 9's <code>5,935 Hz</code> power-supply whine below Nyquist (eliminating the <code>2,065 Hz</code> alias that dropped accuracy to <code>16.67%</code>), achieves <code>71.1–77.7 dB</code> SQNR with <code>0</code> clipped samples (max dataset amplitude = <code>0.7197</code>).<br><em>Pre-hearing scale selection:</em> Before hearing any clip, fix <code>S = 1.0</code> (full ADC range <code>[-1, +1]</code>) with <code>int16</code>; 16 bits give 96 dB dynamic range so even quiet speech or room floor has &gt;70 dB SQNR without risking clipping on loud nearby speech.</td>
    </tr>
    <tr>
      <td><strong>Transport Port, Speed &amp; Real-Time Margin</strong></td>
      <td>Stream over native <strong>USB CDC</strong> (<code>COM3</code>, <code>samples_per_packet = 320</code> = 640 B payload + 13 B framing) at <code>speed = 1.0</code> (<code>32,000 B/s</code> payload, <code>32,650 B/s</code> wire). Native USB CDC supports zero-loss streaming up to <code>6.0x–8.0x</code> real time (<code>~192–218 KB/s</code>), giving a <strong>6x+ margin</strong> over 1x real time; <code>COM</code> @ <code>921,600 baud</code> also passes 1x cleanly with a <code>2.84x</code> ceiling (<code>90.8 KB/s</code>).</td>
    </tr>
    <tr>
      <td><strong>Storage, Size, Tools Settings &amp; Headroom</strong></td>
      <td>Real-time stream buffered in <strong>8 MB OPI PSRAM</strong> (<code>8,388,608 B</code>; recording = <code>4,608,000 B</code> = <code>4.39 MiB</code>, leaving <code>3.46 MiB</code> free) and persisted via <code>SAVE</code> to <strong>LittleFS Flash</strong> (<code>/rec.bin</code>, <code>15.37 s</code> write).<br><em>Arduino Tools settings:</em> Board = <code>ESP32S3 Dev Module</code>, USB CDC On Boot = <code>Enabled</code>, PSRAM = <code>OPI PSRAM</code>, Flash Size = <code>16MB (128Mb)</code>, Partition Scheme = <code>Custom</code> (<code>partitions.csv</code>: 3 MB app + <code>13,500,416 B</code> LittleFS). Flash room left after saving all 144 clips: <code>8,871,936 B</code> (<code>8.46 MiB</code>).</td>
    </tr>
    <tr>
      <td><strong>Features, Compute Budget &amp; Return Link</strong></td>
      <td><code>win = 480</code> (30 ms), <code>hop = 320</code> (20 ms), <code>nfft = 512</code> radix-2 FFT with precomputed twiddles &amp; sparse mel spans, <code>40</code> HTK log-mel bands (20–8,000 Hz). Compute averages <strong>593 µs/frame</strong> (max <strong>651 µs</strong>) against a <strong>20,000 µs</strong> hop budget (<strong>3.0% CPU</strong>, 30x margin; arrival lag <code>14.8 ms</code> avg). Return traffic: <code>50 fps × 181 B = 9,050 B/s</code> on wire (<code>8,400 B/s</code> payload).</td>
    </tr>
    <tr>
      <td><strong>Loss Accounting &amp; Verification</strong></td>
      <td>Every packet carries a <code>u32 seq</code> and <code>CRC-32</code>. On the full 144-clip run: <code>7,200/7,200</code> data frames + <code>1</code> end frame received, <code>bad_crc = 0</code>, <code>seq_gaps = 0</code>, <code>samples = 2,304,000</code>, <code>7,199/7,199</code> feature frames returned, flash CRC32 = <code>d7526ea4</code> matching sent payload byte-for-byte after power cut. Gap injection (<code>skip=(10,11,200)</code>) confirmed <code>seq_gaps = 3</code> and <code>end_shift_samples = 0</code>.</td>
    </tr>
    <tr>
      <td><strong>Laptop vs Board Difference</strong></td>
      <td>Frame-by-frame difference vs original float32 laptop features: <strong>0.0050 dB mean</strong>, <strong>0.1281 dB max</strong> (and <code>0.00014 dB</code> max vs same-quantised NumPy). Nearest-centroid classifier accuracy on the 48-clip test split is <strong>62.50%</strong> on both laptop and board features (<strong>0.00% drop</strong>).</td>
    </tr>
    <tr>
      <td><strong>Single Biggest Failure Risk</strong></td>
      <td><strong>Unpaced USB CDC buffer overflow / flash write stall:</strong> Native USB CDC lacks UART-style wire pacing and overflows its 32 KB RX buffer if a host bursts &ge;8x real time (<code>bad_crc &gt; 0</code>), and blocking LittleFS flash writes (<code>~10–15 s</code>) cannot run concurrently inside the real-time receive loop without dropping incoming audio unless buffered in PSRAM first.</td>
    </tr>
  </table>
</div>

<div class="page-break"></div>

<h2>Mission 1: The Pipe (Data Rate and Data Type)</h2>
<h3>1. Aim</h3>
<p>Determine real byte-per-second throughput on the ESP32-S3's two USB-C ports (<code>COM7</code> UART bridge vs <code>COM3</code> native USB CDC), verify real-time feasibility across formats (<code>f32</code>, <code>i16</code>, <code>i8</code>) and sampling rates (16 kHz, 8 kHz), measure framing overhead, and compute feature return bandwidth.</p>

<h3>2. Background</h3>
<p>The ESP32-S3-DevKitC-1 exposes two USB-C ports: <strong>COM</strong> (routed through a CH343 USB-to-UART bridge using 8N1 async serial: 10 bits per byte) and <strong>USB</strong> (connected directly to the chip's Full-Speed 12 Mbps USB CDC peripheral, where serial baud rate is ignored). Each uplink frame adds 13 bytes of protocol overhead (<code>A5 5A | type u8 | seq u32 | len u16 | crc32 u32</code>).</p>

<h3>3. Prediction</h3>
<ul>
  <li>16 kHz audio payload rates: <code>float32 = 64,000 B/s</code>, <code>int16 = 32,000 B/s</code>, <code>int8 = 16,000 B/s</code>; 8 kHz: <code>int16 = 16,000 B/s</code>, <code>int8 = 8,000 B/s</code>.</li>
  <li>115,200 baud UART (10 bits/byte) carries at most <code>11,520 B/s</code> total wire bytes (~11.3 KB/s payload), so it can only support 8 kHz <code>int8</code> (8,000 B/s) in real time.</li>
  <li>Native USB CDC will ignore baud settings and reach ~400–800 KB/s burst, far faster than UART, while smaller <code>samples_per_packet</code> will degrade payload rate due to fixed 13 B/frame overhead.</li>
</ul>

<h3>4. Method</h3>
<p>Ran <code>mission1_pipe.py</code> with <code>feat=False, store="none"</code>: (a) swept <code>115,200</code>, <code>921,600</code>, and <code>2,000,000</code> baud at <code>speed=0</code> on both <code>COM7</code> and <code>COM3</code> (logging both <code>pyserial.write()</code> time and board-measured <code>board["ms"]</code>); (b) swept <code>samples_per_packet</code> in <code>{{8, 64, 320, 1024}}</code> for <code>i16</code>; (c) ran 2-second <code>speed=1.0</code> tests across all 5 audio formats.</p>

<h3>5. Observations</h3>
<table>
  <tr><th>Port &amp; Baud</th><th>Board Payload Rate</th><th>Wall E2E Rate</th><th>pyserial write() Rate</th><th>Integrity (<code>gaps / crc / uerr</code>)</th></tr>
  <tr><td>COM7 @ 115,200</td><td>{m1['com_baud']['115200']['board_bps']:,.1f} B/s</td><td>{m1['com_baud']['115200']['wall_bps']:,.1f} B/s</td><td>{m1['com_baud']['115200']['pyserial_bps']:,.1f} B/s</td><td>0 / 0 / 0</td></tr>
  <tr><td>COM7 @ 921,600</td><td>{m1['com_baud']['921600']['board_bps']:,.1f} B/s</td><td>{m1['com_baud']['921600']['wall_bps']:,.1f} B/s</td><td>{m1['com_baud']['921600']['pyserial_bps']:,.1f} B/s</td><td>0 / 0 / 0</td></tr>
  <tr><td>COM7 @ 2,000,000</td><td>{m1['com_baud']['2000000']['board_bps']:,.1f} B/s</td><td>{m1['com_baud']['2000000']['wall_bps']:,.1f} B/s</td><td>{m1['com_baud']['2000000']['pyserial_bps']:,.1f} B/s</td><td>0 / 0 / 0</td></tr>
  <tr><td>COM3 (USB) @ 115,200</td><td>{m1['usb_baud']['115200']['board_bps']:,.1f} B/s</td><td>{m1['usb_baud']['115200']['wall_bps']:,.1f} B/s*</td><td>{m1['usb_baud']['115200']['pyserial_bps']:,.1f} B/s</td><td>0 / {m1['usb_baud']['115200']['bad_crc']} / 0 (timeout)</td></tr>
  <tr><td>COM3 (USB) @ 921,600</td><td>{m1['usb_baud']['921600']['board_bps']:,.1f} B/s</td><td>{m1['usb_baud']['921600']['wall_bps']:,.1f} B/s*</td><td>{m1['usb_baud']['921600']['pyserial_bps']:,.1f} B/s</td><td>0 / {m1['usb_baud']['921600']['bad_crc']} / 0 (timeout)</td></tr>
  <tr><td>COM3 (USB) @ 2,000,000</td><td>{m1['usb_baud']['2000000']['board_bps']:,.1f} B/s</td><td>{m1['usb_baud']['2000000']['wall_bps']:,.1f} B/s*</td><td>{m1['usb_baud']['2000000']['pyserial_bps']:,.1f} B/s</td><td>0 / {m1['usb_baud']['2000000']['bad_crc']} / 0 (timeout)</td></tr>
</table>
<p style="font-size:8.3pt; color:#4a5568;">*At unpaced <code>speed=0</code>, USB CDC's 32 KB RX buffer overflowed, corrupting frames and dropping <code>'E'</code> so the board waited 3.0 s before timing out (pulling Wall E2E down to 37 KB/s).</p>

<table>
  <tr><th>samples_per_packet</th><th>Frame Size</th><th>Wire Efficiency</th><th>COM7 @ 921,600</th><th>COM3 (Native USB)</th></tr>
  {pkt_rows}
</table>

<table>
  <tr><th>Stream Format</th><th>Required B/s</th><th>COM @ 115,200</th><th>COM @ 921,600</th><th>USB (COM3)</th></tr>
  {rt_rows}
</table>

<figure>
  <img src="{img_uri('mission1_plots.png')}" alt="Mission 1 plots">
  <figcaption>Figure 1: Measured payload throughput vs baud rate (left) and effect of packet size (right) on COM7 vs COM3.</figcaption>
</figure>

<h3>6. Analysis</h3>
<ul>
  <li><strong>COM vs USB:</strong> On <code>COM7</code>, throughput scales linearly at ~94% of theoretical <code>baud/10</code> (the remaining ~2–6% is 13 B/640 B framing overhead + inter-byte gaps). On <code>COM3</code>, baud rate had zero effect (~478–483 KB/s burst across all three bauds), confirming USB CDC ignores baud.</li>
  <li><strong>Packet size overhead:</strong> At <code>spp=8</code> (16 B payload + 13 B overhead = 55.2% efficiency), <code>COM7</code> payload drops to <code>51,159 B/s</code> while total wire speed stays ~<code>92.7 KB/s</code>. At <code>spp=320</code> (98.0% efficiency), payload hits <code>91,038 B/s</code>.</li>
  <li><strong>Feature return bandwidth:</strong> Each <code>'F'</code> frame carries <code>9 B header + 4 B first_sample + 4 B compute_us + 4*outSize + 4 B CRC = 21 + 4*outSize</code> bytes. At <code>win=480, hop=320</code> (50 fps) and <code>mels=40</code>, return traffic is <code>50 × 181 = 9,050 B/s</code> on wire (<code>8,400 B/s</code> payload).</li>
</ul>

<h3>7. What we learnt</h3>
<p><code>pyserial.write()</code> measures OS buffer copy speed, not wire delivery. Furthermore, higher burst speed without pacing is dangerous on native USB CDC: UART's physical baud acts as natural flow control, whereas unpaced <code>speed=0</code> USB bursts overflow the board's 32 KB RX ring buffer.</p>

<h3>8. LLM log</h3>
<p>Asked how many bytes/s reach an ESP32-S3 over USB and why <code>write()</code> returns early. Verified against board tests: UART followed <code>baud/10</code> within 2–5%, while USB CDC ignored baud and revealed an RX buffer overflow above ~220 KB/s.</p>

<div class="page-break"></div>

<h2>Mission 2: What to Send, and Where to Keep It</h2>
<h3>1. Aim</h3>
<p>Choose sampling rate, format, and scale using spectrum aliasing analysis and SQNR measurements; diagnose starter PSRAM and Flash limits; implement <code>SAVE</code> to LittleFS; and prove non-volatile persistence across a power cut.</p>

<h3>2. Background</h3>
<p>A tone at frequency <i>f</i> sampled at <i>f<sub>s</sub></i> without a pre-sampling anti-alias low-pass filter folds onto |<i>f</i> &minus; <i>k f<sub>s</sub></i>| in [0, <i>f<sub>s</sub></i>/2]. The ESP32-S3-DevKitC-1 <strong>N16R8</strong> module contains 16 MB Flash and 8 MB Octal-SPI (OPI) PSRAM, but Arduino defaults assume 4 MB Flash and disabled PSRAM.</p>

<h3>3. Prediction</h3>
<ul>
  <li>Team 9's switching-regulator whine (5.6–7.4 kHz) will fold into <code>8000 - f</code> Hz when sampled at 8 kHz without filtering, and will be suppressed by &gt;40 dB with <code>antialias=True</code>.</li>
  <li><code>int16</code> will achieve &gt;70 dB SQNR; <code>int8</code> at <code>S=1.0</code> will drop to ~22–30 dB, and lowering <code>S</code> will boost silence SQNR by 6 dB per halving until peaks clip.</li>
  <li>Starter SRAM will hold only ~4 s of 16 kHz <code>int16</code> audio (~128–150 KB), and <code>store="psram"</code> will fail until OPI PSRAM is enabled in Tools.</li>
</ul>

<h3>4. Method</h3>
<p>Implemented <code>quantise()</code>, <code>pack()</code>, <code>unpack()</code>, and <code>sqnr_db()</code> in <code>audio_utils.py</code>. Inspected spectra of Team 9 silence clip 120 at 48 kHz and 8 kHz (<code>antialias=False</code> vs <code>True</code>). Probed starter SRAM/PSRAM limits, implemented <code>cmdSave()</code> in <code>doorbell_board_starter.ino</code>, configured <code>PSRAM=opi</code>, <code>FlashSize=16M</code>, and custom 12.875 MiB LittleFS <code>partitions.csv</code>, streamed all 144 clips (<code>4,608,000 B</code>), ran <code>SAVE</code>, unplugged both cables, replugged, and verified <code>dump("flash")</code> and <code>crc()</code>.</p>

<h3>5. Observations</h3>
<ul>
  <li><strong>Aliasing (clip 120):</strong> 48 kHz spectrum showed Team 9's regulator whine at <strong>{m2_off['aliasing']['peak_48k_hz']:.1f} Hz</strong> (<code>{m2_off['aliasing']['peak_48k_db']:.2f} dB</code>). At 8 kHz with <code>antialias=False</code>, the aliased peak landed at <strong>{m2_off['aliasing']['peak_8k_no_aa_hz']:.1f} Hz</strong> (<code>{m2_off['aliasing']['peak_8k_no_aa_db']:.2f} dB</code>). With <code>antialias=True</code>, max energy above 200 Hz dropped to <code>{m2_off['aliasing']['peak_8k_aa_db']:.2f} dB</code>.</li>
  <li><strong>All-clip peak amplitude (16 kHz):</strong> Max = <code>{m2_off['clip_peaks_16k']['max_all']:.4f}</code>, median word = <code>{m2_off['clip_peaks_16k']['median_word']:.4f}</code>, 99th percentile = <code>{m2_off['clip_peaks_16k']['p99_word']:.4f}</code>.</li>
  <li><strong>Starter storage failure &amp; Tools fix:</strong> Starter <code>store="psram"</code> returned <code>{m2_off['starter_storage_probe']['psram_starter']}</code>; max contiguous SRAM allocation was <strong>{m2_off['max_sram_bytes_ok']:,} B</strong> (<strong>{m2_off['max_sram_seconds_16k_i16']:.1f} s</strong> at 16 kHz <code>i16</code>; 150 KB failed). Built-in <code>esp_sr_16</code> failed <code>esptool</code> upload expecting an ESP-SR model binary; switching to <code>PSRAM=opi, FlashSize=16M, PartitionScheme=custom</code> yielded <code>psram_size = {m2_st['info_before']['psram_size']:,} B</code> and <code>fs_total = {m2_st['info_before']['fs_total']:,} B</code>.</li>
  <li><strong>Persistence test:</strong> Sent <code>{m2_st['sent_bytes']:,} B</code> (CRC32 = <code>{m2_st['sent_crc_hex']}</code>). <code>SAVE</code> wrote <code>{m2_st['save_res']['n']:,} B</code> in <code>{m2_st['save_res']['us']/1e6:.2f} s</code> (CRC <code>{m2_st['sent_crc_hex']}</code>). After unplugging and replugging: PSRAM reported <code>n = {m2_st['after_unplug']['crc_psram_after_replug']['n']}, crc = {m2_st['after_unplug']['crc_psram_after_replug']['crc']}</code>, whereas <code>dump("flash")</code> returned all <code>{m2_st['after_unplug']['dumped_bytes']:,} B</code> with CRC <code>{m2_st['after_unplug']['dumped_crc_hex']}</code> (exact byte match = <code>{m2_st['after_unplug']['exact_byte_match']}</code>).</li>
</ul>

<table>
  <tr><th>Format &amp; Scale</th><th>Word Clip (<code>on</code>, id=0, peak=0.680)</th><th>Silence Clip (id=120, peak=0.065)</th></tr>
  {sqnr_rows}
</table>

<figure>
  <img src="{img_uri('mission2_aliasing.png')}" alt="Mission 2 aliasing">
  <figcaption>Figure 2: Silence clip 120 spectrum at 48 kHz (5,935 Hz whine), 8 kHz unfiltered (aliased to 2,065 Hz), and 8 kHz anti-aliased.</figcaption>
</figure>

<h3>6. Analysis</h3>
<p><code>8000 - 5935 = 2,065 Hz</code> matches the observed peak to the exact Hz. The anti-alias filter must precede sampling because once 5,935 Hz folds down to 2,065 Hz, it overlaps true speech frequencies and cannot be separated afterward. We chose <strong>16 kHz, int16, S=1.0</strong> because it preserves speech formants up to 8 kHz, avoids aliasing the 5,935 Hz whine, yields 71–78 dB SQNR with zero clipping, and fits comfortably in 8 MB PSRAM and 12.9 MiB LittleFS flash.</p>

<h3>7. What we learnt</h3>
<p>Volatile PSRAM holds huge real-time buffers (8 MB) at high speed but loses everything on power loss; LittleFS flash persists data across power cuts but takes ~10–15 s to write 4.6 MB and requires matching the board's actual 16 MB flash layout.</p>

<h3>8. LLM log</h3>
<p>Consulted LLM on N16R8 OPI PSRAM, why <code>esp_sr_16</code> failed <code>esptool</code> upload, and custom <code>partitions.csv</code> layout. Verified directly via <code>info()</code> and unplug/replug CRC checks.</p>

<div class="page-break"></div>

<h2>Mission 3: Features on the Board</h2>
<h3>1. Aim</h3>
<p>Implement matching NumPy log-mel/MFCC extraction, benchmark starter <code>features.h</code> compute time and arrival lag, optimize <code>features.h</code> to keep up in real time within &lt;0.05 dB of NumPy, and identify whether compute or communication is the bottleneck.</p>

<h3>2. Background</h3>
<p>Starter <code>features.h</code> computes the DFT directly via a nested loop calling <code>cosf()</code> and <code>sinf()</code> <code>(nfft/2 + 1) × win = 257 × 480 = 123,360</code> times per frame. Precomputing bit-reversal and twiddle lookup tables in <code>begin()</code> for an <i>O(N log N)</i> radix-2 Cooley-Tukey FFT removes all trigonometry from <code>compute()</code>.</p>

<h3>3. Prediction</h3>
<ul>
  <li>Starter <code>dft()</code> will take ~1–2 s/frame on ESP32-S3, completely missing the 20 ms hop budget and causing serial RX buffer overflows on both ports.</li>
  <li>Radix-2 FFT with sparse mel spans <code>[kStart, kEnd)</code> will drop compute time under 1 ms/frame and match NumPy within &lt;0.001 dB.</li>
</ul>

<h3>4. Method</h3>
<p>Wrote <code>features()</code> in <code>audio_utils.py</code> and plotted all 6 Team 9 classes. Streamed 10 s at <code>speed=1.0</code> on <code>COM3</code> and <code>COM7</code> with starter <code>features.h</code>, then replaced <code>dft()</code> with radix-2 DIT FFT + precomputed twiddle/bit-reversal tables + sparse mel spans, verified locally in C++ (<code>g++</code>) and on the board for 30/20 ms (40 mels) and 25/10 ms (40 mels and 13 MFCCs), and swept speeds from <code>1x</code> to <code>0</code> with <code>feat=False</code> vs <code>feat=True</code>.</p>

<h3>5. Observations</h3>
<table>
  <tr><th>Pipeline &amp; Port (10 s / 5 s @ 1x)</th><th>Frames Got</th><th>Avg / Max Compute (µs)</th><th>Avg / Max Lag (ms)</th><th>Max Diff vs NumPy</th><th>Return Rate (wire)</th></tr>
  <tr><td>Starter DFT — USB (COM3, 30/20 mel40)</td><td>{m3_base['usb']['got_features']}/{m3_base['usb']['expected_features']} (timeout)</td><td>{m3_base['usb']['compute_us_avg']:,.0f} / {m3_base['usb']['compute_us_max']:,}</td><td>{m3_base['usb']['lag_s_avg']*1000:,.0f} / {m3_base['usb']['lag_s_max']*1000:,.0f}</td><td>{m3_base['usb']['max_abs_diff_db_vs_numpy']:.5f} dB</td><td>9,050 B/s nominal</td></tr>
  <tr><td>Starter DFT — COM7 (30/20 mel40)</td><td>{m3_base['com']['got_features']}/{m3_base['com']['expected_features']} (timeout)</td><td>{m3_base['com']['compute_us_avg']:,.0f} / {m3_base['com']['compute_us_max']:,}</td><td>{m3_base['com']['lag_s_avg']*1000:,.0f} / {m3_base['com']['lag_s_max']*1000:,.0f}</td><td>{m3_base['com']['max_abs_diff_db_vs_numpy']:.5f} dB</td><td>9,050 B/s nominal</td></tr>
  <tr><td>Optimized FFT — USB (30/20 mel40)</td><td>{m3_opt['usb_10s']['got_features']}/{m3_opt['usb_10s']['expected_features']}</td><td>{m3_opt['usb_10s']['compute_us_avg']:.1f} / {m3_opt['usb_10s']['compute_us_max']}</td><td>{m3_opt['usb_10s']['lag_s_avg']*1000:.2f} / {m3_opt['usb_10s']['lag_s_max']*1000:.2f}</td><td>{m3_opt['usb_10s']['max_abs_diff_vs_numpy']:.6f} dB</td><td>{m3_opt['usb_10s']['wire_bps_back']:,.0f} B/s</td></tr>
  <tr><td>Optimized FFT — COM7 921.6k (30/20 mel40)</td><td>{m3_opt['com_10s']['got_features']}/{m3_opt['com_10s']['expected_features']}</td><td>{m3_opt['com_10s']['compute_us_avg']:.1f} / {m3_opt['com_10s']['compute_us_max']}</td><td>{m3_opt['com_10s']['lag_s_avg']*1000:.2f} / {m3_opt['com_10s']['lag_s_max']*1000:.2f}</td><td>{m3_opt['com_10s']['max_abs_diff_vs_numpy']:.6f} dB</td><td>{m3_opt['com_10s']['wire_bps_back']:,.0f} B/s</td></tr>
  <tr><td>Optimized FFT — USB (25/10 mel40)</td><td>{m3_opt['usb_25_10_mel40']['got_features']}/{m3_opt['usb_25_10_mel40']['expected_features']}</td><td>{m3_opt['usb_25_10_mel40']['compute_us_avg']:.1f} / {m3_opt['usb_25_10_mel40']['compute_us_max']}</td><td>{m3_opt['usb_25_10_mel40']['lag_s_avg']*1000:.2f} / {m3_opt['usb_25_10_mel40']['lag_s_max']*1000:.2f}</td><td>{m3_opt['usb_25_10_mel40']['max_abs_diff_vs_numpy']:.6f} dB</td><td>{m3_opt['usb_25_10_mel40']['wire_bps_back']:,.0f} B/s</td></tr>
  <tr><td>Optimized FFT — USB (25/10 MFCC 13)</td><td>{m3_opt['usb_25_10_mfcc13']['got_features']}/{m3_opt['usb_25_10_mfcc13']['expected_features']}</td><td>{m3_opt['usb_25_10_mfcc13']['compute_us_avg']:.1f} / {m3_opt['usb_25_10_mfcc13']['compute_us_max']}</td><td>{m3_opt['usb_25_10_mfcc13']['lag_s_avg']*1000:.2f} / {m3_opt['usb_25_10_mfcc13']['lag_s_max']*1000:.2f}</td><td>{m3_opt['usb_25_10_mfcc13']['max_abs_diff_vs_numpy']:.6f} dB</td><td>{m3_opt['usb_25_10_mfcc13']['wire_bps_back']:,.0f} B/s</td></tr>
</table>

<p><strong>Speed sweep (<code>feat=False</code> vs <code>feat=True</code>):</strong> USB achieved zero loss up to <code>6.0x</code> (<code>feat=True</code>) / <code>8.0x</code> (<code>feat=False</code>, effective <code>6.82x</code>) and failed at <code>&ge;8x–12x</code> with CRC/sequence errors. COM7 @ <code>921,600</code> saturated cleanly at <code>2.84x</code> zero-loss and COM7 @ <code>2,000,000</code> saturated at <code>5.93x–6.05x</code> zero-loss for both <code>feat=False</code> and <code>feat=True</code>.</p>

<figure>
  <img src="{img_uri('mission3_logmel_classes.png')}" alt="Mission 3 log-mel spectrograms">
  <figcaption>Figure 3: Log-mel spectrograms of one Team 9 clip per class (16 kHz, win=30 ms, hop=20 ms, 40 mels). Notice the horizontal 5,935 Hz regulator whine band.</figcaption>
</figure>
<figure>
  <img src="{img_uri('mission3_speedup.png')}" alt="Mission 3 speedup">
  <figcaption>Figure 4: Compute time per frame before vs after (left, 3,144x speedup) and steady real-time arrival lag (right).</figcaption>
</figure>

<h3>6. Analysis</h3>
<p>Replacing <code>dft()</code> with radix-2 FFT cut compute time from <code>1,863.4 ms</code> to <code>0.593 ms/frame</code> (<strong>3,144x faster</strong>), well inside both 20 ms and 10 ms hop budgets, with max error <code>0.000092 dB</code> (&lt; 0.05 dB limit). Switching from 40 log-mel bands to 13 MFCCs at 25/10 ms added only <code>15 µs</code> of DCT compute while cutting return bandwidth by <strong>59.7%</strong> (<code>18,100</code> &rarr; <code>7,300 B/s</code>). Because <code>feat=False</code> and <code>feat=True</code> hit nearly identical speed ceilings (6x on USB/2M COM), the <strong>communication pipe</strong>—not CPU compute—is now the bottleneck.</p>

<h3>7. What we learnt</h3>
<p>Eliminating repeated trigonometric evaluations in hot loops transforms an unrunnable real-time pipeline (~93x too slow) into a 3%-CPU workload.</p>

<h3>8. LLM log</h3>
<p>Asked how long a 512-point FFT takes on ESP32-S3 and verified radix-2 twiddle-table precision (&lt;0.0001 dB vs NumPy).</p>

<div class="page-break"></div>

<h2>Mission 4: Nothing Lost (Loss Accounting, Dataset &amp; Data Card)</h2>
<h3>1. Aim</h3>
<p>Account for every uplink packet, sample, and feature frame across all 144 clips; prove packet-loss detection with <code>skip=(10, 11, 200)</code>; fix post-gap label shifting on the board; find fastest zero-loss settings; and build Team 9's labelled dataset and data card.</p>

<h3>2. Background</h3>
<p><code>CRC-32</code> detects bit-level corruption inside a received frame, while monotonically increasing <code>seq</code> numbers detect silently dropped packets. In the starter sketch, <code>first_sample</code> was derived from <code>st.samples</code> (received samples only), which shifts earlier whenever packets go missing.</p>

<h3>3. Prediction</h3>
<ul>
  <li>144 one-second clips @ 16 kHz <code>int16</code> = <code>2,304,000</code> samples = <code>4,608,000</code> bytes = <code>7,200</code> data packets (<code>spp=320</code>) + 1 end packet (<code>frames_ok = 7,201</code>), producing <code>1 + (2,304,000 - 480) // 320 = 7,199</code> feature frames.</li>
  <li>Skipping <code>(10, 11, 200)</code> will register <code>seq_gaps = 3</code> and <code>-960</code> samples; without a fix, all frames after packet 200 will shift by <code>-960</code> samples.</li>
</ul>

<h3>4. Method</h3>
<p>Tested <code>skip=(10, 11, 200)</code> on 16 s of audio before and after updating <code>doorbell_board_starter.ino</code> to pass <code>spp</code>, jump <code>st.samplePos = seq * st.pktSamples</code> on gaps, and reset <code>fcount = 0</code>. Then streamed all 144 clips at <code>speed=1.0</code> with <code>feat=True, store="psram"</code>, persisted with <code>SAVE</code>, dropped boundary-straddling frames, and saved <code>team_09_dataset.npz</code> and <code>team_09_dataset.csv</code>.</p>

<h3>5. Observations</h3>
<ul>
  <li><strong>Gap test BEFORE fix:</strong> <code>seq_gaps = {m4_gap_b['skip_board']['seq_gaps']}</code>, <code>samples = {m4_gap_b['skip_board']['samples']:,}</code>, <code>end_shift_samples = {m4_gap_b['end_shift_samples']}</code> (every later frame shifted earlier by 960 samples, falsely blaming the last 3 frames <code>{m4_gap_b['missing_first_samples']}</code>).</li>
  <li><strong>Gap test AFTER fix:</strong> <code>seq_gaps = {m4_gap_a['skip_board']['seq_gaps']}</code>, <code>samples = {m4_gap_a['skip_board']['samples']:,}</code>, <code>end_shift_samples = {m4_gap_a['end_shift_samples']}</code>, and missing frames were pinpointed to <code>{m4_gap_a['missing_first_samples']}</code> (exact 5 windows overlapping packets 10–11 and 200).</li>
  <li><strong>Full 144-clip 1x run:</strong> <code>packets_sent = {m4['actual_laptop']['packets_sent']:,}</code>, <code>frames_ok = {m4['board']['frames_ok']:,}</code>, <code>bad_crc = 0</code>, <code>seq_gaps = 0</code>, <code>samples = {m4['board']['samples']:,}</code>, <code>features = {m4['board']['features']:,}/{m4['predicted']['expected_features']:,}</code>, <code>lost_features = 0</code>, <code>avg_us = {m4['board']['avg_us']}</code>, <code>max_us = {m4['board']['max_us']}</code>, <code>SAVE CRC = {m4['predicted']['crc_hex']}</code>.</li>
  <li><strong>Straddling frames &amp; dataset:</strong> Dropped <code>{m4['dataset']['straddling_dropped']}</code> boundary-straddling frames (1 per clip transition), leaving <strong>{m4['dataset']['clean_frames']:,} pure frames</strong> (<strong>1,176 per class</strong> across all 6 classes).</li>
  <li><strong>Fastest zero-loss settings:</strong> USB CDC (<code>COM3</code>) = <code>speed=6.0</code> (5.44x–6.00x effective; <code>&ge;8x</code> overflows RX buffer). COM7 @ 2,000,000 baud = <code>speed=0</code> (~<code>6.0x</code> effective, hardware-paced by UART).</li>
</ul>

<h3>6. Analysis</h3>
<p>Separating <code>st.samples</code> (received samples) from timeline <code>st.samplePos</code> (advanced via <code>seq * pktSamples</code> on gaps) and flushing <code>fcount = 0</code> ensures lost packets never corrupt or shift downstream clip labels. Dropping boundary-straddling frames prevents synthetic transitions between unrelated words from polluting class distributions.</p>

<h3>7. What we learnt</h3>
<p>Sequence numbers and CRCs catch orthogonal failures, and timeline indexing must be tied to packet sequence numbers rather than cumulative received byte counts.</p>

<h3>8. LLM log</h3>
<p>Discussed how to anchor <code>first_sample</code> across dropped packets without breaking backward compatibility and why straddling boundary frames should be dropped.</p>

<div class="page-break"></div>

<h2>Mission 5: Laptop vs Board (Domain Shift)</h2>
<h3>1. Aim</h3>
<p>Quantify frame-by-frame dB difference between original float32 laptop features and board features across quantisation/sampling settings, separate numerical vs quantisation causes, and evaluate downstream nearest-centroid accuracy.</p>

<h3>2. Background</h3>
<p>Quantisation noise injects a uniform white noise floor (raising quiet high-frequency mel bands), scaling too aggressively causes hard clipping (distorting loud speech harmonics), and downsampling without anti-aliasing injects out-of-band whine directly into speech bands.</p>

<h3>3. Prediction</h3>
<ul>
  <li><code>16k i16 S=1.0</code> will match laptop float32 within &lt;0.15 dB and preserve full classifier accuracy.</li>
  <li><code>16k i8 S=1.0</code> will elevate quiet high-frequency bands; <code>16k i8 S=0.25</code> will improve silence bands but clip loud words; <code>8k no-AA</code> will severely distort the 2,065 Hz mel band and collapse classifier accuracy.</li>
</ul>

<h3>4. Method</h3>
<p>Compared board features for four settings (<code>16k i16 S=1.0</code>, <code>16k i8 S=1.0</code>, <code>16k i8 S=0.25</code>, <code>8k i16 no-AA</code>) against original float32 laptop features and against NumPy run on identically quantised samples. Trained a standardised nearest-centroid classifier (80-D clip mean+std) on 2/3 laptop clips (96 clips) and evaluated on the held-out 1/3 (48 clips).</p>

<h3>5. Observations</h3>
<table>
  <tr><th>Setting</th><th>Mean |Board - Laptop|</th><th>Max |Board - Laptop|</th><th>Max vs Same-Quant NumPy</th><th>Test Accuracy (48 clips)</th></tr>
  <tr><td>Laptop 16 kHz float32 (baseline)</td><td>0.0000 dB</td><td>0.0000 dB</td><td>—</td><td>{m5['laptop_16k_f32']['accuracy']*100:.2f}% ({m5['laptop_16k_f32']['correct']}/48)</td></tr>
  <tr><td>Laptop 8 kHz AA float32 (baseline)</td><td>0.0000 dB</td><td>0.0000 dB</td><td>—</td><td>{m5['laptop_8k_aa_f32']['accuracy']*100:.2f}% ({m5['laptop_8k_aa_f32']['correct']}/48)</td></tr>
  {m5_rows}
</table>

<figure>
  <img src="{img_uri('mission5_heatmaps.png')}" alt="Mission 5 domain shift heatmaps">
  <figcaption>Figure 5: Domain-shift error heatmaps across 144 clips × 40 mel bands for all four board settings.</figcaption>
</figure>
<figure>
  <img src="{img_uri('mission5_accuracy.png')}" alt="Mission 5 classifier accuracy">
  <figcaption>Figure 6: Nearest-centroid accuracy (trained on laptop float32 features, tested on board features).</figcaption>
</figure>

<h3>6. Analysis</h3>
<ul>
  <li><strong>Cause separation:</strong> Board vs same-quantised NumPy differed by at most <code>0.00014 dB</code> across all 4 settings—proving <strong>100% of the domain shift comes from quantisation/sampling</strong>, not board FFT math.</li>
  <li><strong>Quantisation vs clipping vs aliasing:</strong> In <code>16k i8 S=1.0</code>, band 39 averaged <code>8.55 dB</code> error due to quantisation noise floor (accuracy <code>58.33%</code>). In <code>16k i8 S=0.25</code>, silence error dropped (<code>0.43 dB</code> vs <code>1.92 dB</code>) but loud speech clipping hit <code>33.86 dB</code> in band 21 (accuracy <code>54.17%</code>). In <code>8k no-AA</code>, the aliased <code>2,065 Hz</code> whine hammered mel band 28 (<code>33.24 dB</code> mean, <code>45.12 dB</code> max), collapsing accuracy to <code>16.67%</code>.</li>
  <li><strong>Shipping decision:</strong> Ship <strong>16 kHz, int16, S=1.0, antialias=True</strong> (<code>0.0050 dB</code> mean shift, <code>62.50%</code> accuracy matching laptop).</li>
</ul>

<h3>7. What we learnt</h3>
<p>A laptop-trained model transfers seamlessly to the ESP32-S3 when the board preserves 16-bit precision and anti-aliased 16 kHz sampling; cutting corners on bit depth, scale, or anti-aliasing creates silent domain shift that ruins classifier accuracy.</p>

<h3>8. LLM log</h3>
<p>Confirmed why reducing <code>S</code> in <code>int8</code> lowers silence floor error while degrading word accuracy via clipping distortion.</p>

<div class="page-break"></div>

<h2>Data Card — Team 9 ("OPTIMA") Dataset</h2>
<ul>
  <li><strong>Files:</strong> <code>team_09_dataset.npz</code> and <code>team_09_dataset.csv</code> (<code>features</code>, <code>label</code>, <code>label_id</code>, <code>clip_id</code>, <code>first_sample</code>, <code>compute_us</code>).</li>
  <li><strong>Source:</strong> Team 9 deterministic audio generated via <code>team_audio.py</code> from <code>speech_pool.npz</code> (synthesised speech + room noise, hum, and 5,935 Hz regulator whine).</li>
  <li><strong>Stream &amp; Feature Settings:</strong> <code>fs=16000 Hz</code>, <code>antialias=True</code>, <code>i16</code>, <code>S=1.0</code>, <code>COM3</code> (USB CDC), <code>speed=1.0</code>, <code>win=480</code>, <code>hop=320</code>, <code>nfft=512</code>, <code>mels=40</code>.</li>
  <li><strong>Frames per Class:</strong> <strong>7,056</strong> pure frames total — <code>1,176</code> frames each for <code>on</code>, <code>off</code>, <code>stop</code>, <code>go</code>, <code>_unknown</code>, <code>_silence</code> (<code>143</code> boundary-straddling frames dropped).</li>
  <li><strong>Loss Accounting:</strong> <code>7,200/7,200</code> data packets + 1 end packet, <code>bad_crc=0</code>, <code>seq_gaps=0</code>, <code>7,199/7,199</code> feature frames received, LittleFS backup CRC32 = <code>d7526ea4</code>.</li>
  <li><strong>Known Limitations &amp; Misuse Warning:</strong> Synthetic speech voices in a single simulated noise/whine profile; must not be used directly to claim real-world human speech accuracy without field recordings.</li>
</ul>

<h2>Team Reflection &amp; Role Rotation</h2>
<table>
  <tr><th>Mission</th><th>Builder</th><th>Measurer</th><th>Skeptic</th><th>Scribe</th></tr>
  <tr><td>Mission 1: The Pipe</td><td>Dhanush M</td><td>Keshamreddy Harshitha</td><td>Meghana</td><td>Kavyashree</td></tr>
  <tr><td>Mission 2: Sampling &amp; Storage</td><td>Keshamreddy Harshitha</td><td>Meghana</td><td>Kavyashree</td><td>Dhanush M</td></tr>
  <tr><td>Mission 3: Board Features</td><td>Meghana</td><td>Kavyashree</td><td>Dhanush M</td><td>Keshamreddy Harshitha</td></tr>
  <tr><td>Mission 4: Loss &amp; Dataset</td><td>Kavyashree</td><td>Dhanush M</td><td>Keshamreddy Harshitha</td><td>Meghana</td></tr>
  <tr><td>Mission 5: Domain Shift</td><td>Dhanush M</td><td>Keshamreddy Harshitha</td><td>Meghana</td><td>Kavyashree</td></tr>
</table>
<p><strong>Reflection:</strong> Rotating roles forced every member to test assumptions against real board measurements rather than trusting theory or defaults. Our biggest surprises were (1) how unpaced USB CDC bursts overflow the 32 KB RX buffer while UART stays loss-free via baud pacing, (2) how Arduino's built-in <code>esp_sr_16</code> partition scheme fails upload without a model binary (resolved cleanly with a custom 16 MB partition table), and (3) how replacing trigonometric calls in <code>dft()</code> with a radix-2 twiddle-table FFT cut per-frame compute from <code>1,863 ms</code> to <code>0.593 ms</code>. Detailed LLM prompts, responses, and hardware verifications are archived in <code>llm_log.md</code> in the repository.</p>

</body>
</html>
"""

    html_path = os.path.join(BASE, "report_build.html")
    pdf_path = os.path.join(BASE, "Team_09_OPTIMA_Module2_Report.pdf")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    cmd = [
        edge,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path,
    ]
    subprocess.check_call(cmd)
    print("Generated:", pdf_path, "size=", os.path.getsize(pdf_path))


if __name__ == "__main__":
    main()
