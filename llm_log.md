# LLM Log — Module 2: The Doorbell's Ears
**Team 9: OPTIMA** (Keshamreddy Harshitha, Meghana, Kavyashree, Dhanush M)  
**Board:** ESP32-S3-DevKitC-1 N16R8  

Every LLM interaction across Missions 1–5 is logged below together with how the team verified (or corrected) it directly on the board.

---

## Pre-Mission 1
**Prompt:** *"How many bytes per second can you send to an ESP32-S3 over USB?"*  
**LLM Response Summary:**  
- The ESP32-S3-DevKitC-1 exposes two USB-C ports with distinct architectures:
  1. **COM / UART bridge (`COM7`, CH343):** Limited by UART baud rate with 8N1 framing (10 bits/byte): max payload ≈ `11,520 B/s` @ 115,200 baud, `92,160 B/s` @ 921,600 baud, `200,000 B/s` @ 2,000,000 baud.
  2. **Native USB CDC (`COM3`):** Uses ESP32-S3's Full-Speed USB 1.1 controller (12 Mbps raw). Ignores baud rate; practical throughput is ~400–900 KB/s depending on packet size and host/CDC buffering.
**Board Verification:**  
- `COM7` measured `11,392 B/s` @ 115,200, `90,845 B/s` @ 921,600, and `189,630 B/s` @ 2,000,000 baud with 0 CRC errors and 0 sequence gaps.  
- `COM3` (USB CDC) ignored baud rate (`477–483 KB/s` board-side burst across 115,200–2,000,000), **but** blasting at `speed=0` overflowed the 32 KB USB RX buffer (`bad_crc=54–59`, `why=timeout`), whereas paced streaming up to `speed=6.0–8.0` (`~218 KB/s`) achieved zero-loss transfer.

---

## Mission 1
**Prompt:** *"Why does `board_link.py`'s `send_seconds` report ~406 KB/s even when `wall_seconds` or `board_ms` differs, and why does `samples_per_packet` change throughput?"*  
**LLM Response Summary:**  
- `pyserial.write()` returns as soon as bytes are copied into the OS/USB driver TX buffer, before all bytes finish transmitting over the physical UART/USB link. Each protocol frame adds `13` bytes of overhead (`A5 5A`, `type`, `seq`, `len`, `crc32`), so smaller `samples_per_packet` lowers payload efficiency (`16/(16+13) = 55.2%` at `spp=8` vs `99.4%` at `spp=1024`).  
**Board Verification:**  
- Verified on `COM7 @ 921,600`: payload throughput rose from `51,159 B/s` (`spp=8`) -> `84,321 B/s` (`spp=64`) -> `91,038 B/s` (`spp=320`) -> `92,219 B/s` (`spp=1024`), while total wire rate (`payload + 13B`) stayed constant at `~92.8 KB/s`.

---

## Mission 2
**Prompt:** *"Why did `store='psram'` fail with `ERR no psram`, why did `esp_sr_16` fail during `esptool` upload, and how do we get >4.6 MB of LittleFS flash on an ESP32-S3 N16R8?"*  
**LLM Response Summary:**  
- **N16R8** denotes **16 MB Flash** (`N16`) and **8 MB Octal-SPI (OPI) PSRAM** (`R8`). Arduino defaults assume 4 MB flash and disabled PSRAM; selecting **PSRAM: OPI PSRAM** enables the 8 MB PSRAM (`8,388,608` bytes).  
- `esp_sr_16` fails `esptool` upload when no ESP-SR model binary exists for its `model` partition. Using **Flash Size: 16MB (128Mb)** and **Partition Scheme: Custom** with a `partitions.csv` file in the sketch folder (`app0=3MB`, `spiffs=12.875MB` subtype `spiffs` mounted by `LittleFS.begin(true)`) provides `13,500,416` bytes of LittleFS flash without extra model binaries.  
**Board Verification:**  
- After flashing with `PSRAM=opi,FlashSize=16M,PartitionScheme=custom`, `info()` reported `psram_size=8,388,608` and `fs_total=13,500,416`. Streamed `4,608,000` bytes (144 clips @ 16 kHz `i16`), executed `SAVE`, unplugged and replugged the board: PSRAM dropped to `n=0, crc=0`, while `dump("flash")` returned all `4,608,000` bytes with matching CRC32 `d7526ea4`.

---

## Pre-Mission 3
**Prompt:** *"How long does a 512-point FFT take on an ESP32-S3 at 240 MHz?"*  
**LLM Response Summary:**  
- A naive $O(N^2)$ DFT calling `cosf()`/`sinf()` inside the inner loop (`257 × 480 = 123,360` trig pairs) takes roughly **1–2 seconds per frame** on ESP32-S3, far exceeding a 20 ms hop budget.  
- A **radix-2 Cooley-Tukey FFT** with precomputed twiddle and bit-reversal tables reduces work to `256 × 9 = 2,304` butterflies (~150–650 µs total including Hann window, mel filterbank, and `log10f`).  
**Board Verification:**  
- Starter `dft()` measured **`1,863,422 µs` (1.863 s/frame)** on the board (`16/499` frames received before timeout).  
- Optimized radix-2 FFT + sparse mel `[kStart, kEnd)` measured **`592.7 µs/frame`** (`3,144x` speedup, `499/499` frames received with `0` loss, max error `0.000092 dB` vs NumPy).

---

## Mission 3
**Prompt:** *"Is a precomputed twiddle-table radix-2 FFT numerically close enough (< 0.05 dB) to NumPy `np.fft.rfft` in float32, and how does skipping zero mel weights help?"*  
**LLM Response Summary:**  
- Float32 radix-2 FFT matches float32/64 NumPy `rfft` to within ~$10^{-4}$ dB across mel bands (`log10` floor `1e-10`). Restricting the mel dot-product to `[kStart[m], kEnd[m])` eliminates ~95% of multiply-by-zero operations without altering the numerical sum.  
**Board Verification:**  
- Measured max absolute difference vs NumPy on identical quantised samples: `0.000092 dB` (30/20 ms, 40 mels), `0.000053 dB` (25/10 ms, 40 mels), and `0.000061` (25/10 ms, 13 MFCCs). Compute time stayed at `592–624 µs/frame` (< 6.5% of a 10 ms hop budget).

---

## Mission 4
**Prompt:** *"Why does `first_sample` shift after skipped packets in `doorbell_board_starter.ino`, and how should boundary-straddling frames be handled?"*  
**LLM Response Summary:**  
- Starter `pushSamples()` uses `st.samples` (only incremented by actually received samples) to compute `first_sample`. When packets `(10, 11, 200)` are skipped (`960` samples lost), `first_sample` shifts earlier by 640 then 960 samples for every later frame, mislabelling subsequent clips.  
- Tracking `st.samplePos = seq * st.pktSamples` on any sequence gap (`gap > 0`) and resetting `fcount = 0` keeps post-gap frames aligned to their exact timeline sample index and prevents windows from straddling lost audio.  
- Frames straddling two 1-second clips (`first_sample % fs + win > fs`) mix unrelated audio classes and should be dropped from the clean dataset.  
**Board Verification:**  
- Before fix: `skip=(10, 11, 200)` caused `end_shift_samples = -960`.  
- After fix: `skip=(10, 11, 200)` reported `seq_gaps = 3`, `samples = 255,040`, `end_shift_samples = 0`, and dropped only the 5 frames overlapping lost packets (`2880, 3200, 3520, 63680, 64000`). Full 144-clip 1x stream yielded `7,199` frames (`0` lost), `7,056` pure frames (`1,176` per class, `143` straddling frames dropped).

---

## Mission 5
**Prompt:** *"Why does `int8` with `S=0.25` reduce error on `_silence` yet hurt classifier accuracy compared to `S=1.0`?"*  
**LLM Response Summary:**  
- Halving `S` halves the quantisation step (`S / 127`), lowering the quantisation noise floor in quiet high-frequency bands (+6 dB SQNR per halving as long as peaks don't clip). However, Team 9's speech clips peak up to `0.720`, so `S=0.25` hard-clips loud speech waveforms, creating broadband harmonic distortion (`>30 dB` spikes) that shifts word statistics away from the laptop-trained centroids.  
**Board Verification:**  
- Confirmed on board features: `16k i8 S=1.0` had `mean=1.55 dB` (`58.33%` acc), `16k i8 S=0.25` reduced `_silence` error (`0.43 dB` vs `1.92 dB`) but spiked `max=33.86 dB` on clipped speech (`54.17%` acc), while `16k i16 S=1.0` achieved `mean=0.0050 dB` and **`62.50%`** accuracy (matching laptop float32).
