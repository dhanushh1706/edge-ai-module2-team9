# Module 2 — The Doorbell's Ears
## Team 9 · OPTIMA

**AI255TBD Edge AI · Module 2: Sensor Data Acquisition on the Board**

| Member | Role in video |
|---|---|
| Dhanush M | Streaming pipeline & loss accounting |
| Keshamreddy Harshitha | Board firmware & storage |
| Meghana | Feature extraction & accuracy |
| Kavyashree | Dataset building & data card |

---

## Board & Settings

| Item | Value |
|---|---|
| Board | ESP32-S3-DevKitC-1 N16R8 (16 MB Flash, 8 MB OPI PSRAM) |
| COM3 | Native USB CDC (baud ignored, ~480 KB/s) |
| COM7 | CH343 UART bridge (921,600 or 2,000,000 baud) |
| Sampling rate | **16,000 Hz** |
| Format | **int16, scale S = 1.0** |
| Window / Hop | **480 / 320 samples (30 / 20 ms)** |
| FFT size | **512** |
| Mel bands | **40** |
| Storage | PSRAM ring-buffer → LittleFS flash (`/rec.bin`) |
| Compute (avg / max) | **593 µs / 651 µs per frame** |
| Laptop vs board (mean / max) | **0.0050 dB / 0.1281 dB** |

---

## Repo Structure

```
edge_ai_assignment2/
│
├── doorbell_board_starter/          # Arduino sketch (upload to ESP32-S3)
│   ├── doorbell_board_starter.ino   # Main board firmware (cmdSave implemented)
│   ├── features.h                   # Radix-2 FFT + precomputed twiddles + sparse mel
│   └── partitions.csv               # Custom 16 MB partition: 3 MB app + ~12.9 MB LittleFS
│
├── audio_utils.py        # Shared Python helpers (quantise, mel_filterbank, features…)
├── board_link.py         # Serial command interface (info, stream, save, crc, dump…)
├── team_audio.py         # Clip generator for Team 9 from speech_pool.npz
│
├── mission1_pipe.py      # M1: bandwidth vs port/baud/dtype
├── mission2_offline.py   # M2: sampling rate, quantisation, aliasing
├── mission2_store_test.py# M2: PSRAM→flash persistence test
├── mission3_baseline.py  # M3: starter DFT benchmark
├── mission3_optimized.py # M3: radix-2 FFT benchmark + speed sweep
├── mission4_gap_check.py # M4: packet-loss injection + gap-fix verification
├── mission4_dataset.py   # M4: stream all 144 clips → labelled dataset
├── mission5_analysis.py  # M5: laptop vs board feature comparison + classifier
│
├── build_report.py       # Generates Team_09_OPTIMA_Module2_Report.pdf from JSON results
│
├── team_09_dataset.npz   # Labelled feature dataset (7,056 frames × 40 mels, 6 classes)
├── team_09_dataset.csv   # Same dataset as CSV
├── data_card.md          # Data card for the dataset
├── llm_log.md            # LLM usage log (all 5 missions)
│
├── mission1_results.json
├── mission2_offline_results.json
├── mission2_store_results.json
├── mission3_baseline_results.json
├── mission3_optimized_results.json
├── mission4_gap_before.json
├── mission4_gap_after.json
├── mission4_results.json
├── mission5_results.json
│
├── mission1_plots.png
├── mission2_aliasing.png
├── mission3_logmel_classes.png
├── mission3_speedup.png
├── mission5_heatmaps.png
└── mission5_accuracy.png
```

---

## Quick Start

### 1. Install Python dependencies
```bash
pip install pyserial numpy scipy matplotlib scikit-learn
```

### 2. Upload firmware to ESP32-S3

Open `doorbell_board_starter/doorbell_board_starter.ino` in Arduino IDE.

**Board settings (Tools menu):**
| Setting | Value |
|---|---|
| Board | ESP32S3 Dev Module |
| USB CDC On Boot | Enabled |
| PSRAM | OPI PSRAM |
| Flash Size | 16MB (128Mb) |
| Partition Scheme | Custom (uses `partitions.csv` in sketch folder) |
| Upload Speed | 921600 |

Upload on the **CH343 UART port (COM7)**. After upload, switch to Native USB CDC (COM3) for streaming.

### 3. Verify board
```bash
python board_link.py --port COM3 info
```
Expected: `psram_size=8388608, fs_total=13500416`

### 4. Run missions in order
```bash
python mission1_pipe.py          # ~5 min
python mission2_offline.py       # ~1 min (offline)
python mission2_store_test.py    # ~3 min (needs board)
python mission3_baseline.py      # ~1 min (needs board)
python mission3_optimized.py     # ~5 min (needs board)
python mission4_gap_check.py     # ~2 min (needs board)
python mission4_dataset.py       # ~5 min (needs board, streams all 144 clips)
python mission5_analysis.py      # ~1 min (offline)
```

### 5. Generate PDF report
```bash
python build_report.py
# Output: Team_09_OPTIMA_Module2_Report.pdf
```

---

## Key Results Summary

| Mission | Key Finding |
|---|---|
| M1 Pipe | USB CDC: ~480 KB/s; COM7@921.6k: ~91 KB/s; COM7@2M: ~190 KB/s. int8 halves bandwidth. |
| M2 Storage | 16 kHz int16 S=1.0 → SQNR=77.7 dB. SAVE: 15.37 s, flash CRC `d7526ea4` survives unplug. |
| M3 Features | Radix-2 FFT: 593 µs/frame (3,144× faster than starter). Max diff vs NumPy: 0.000092 dB. |
| M4 Loss | 144 clips: 7,199 features, 0 bad CRC, 0 seq gaps. Skip test: 3 gaps detected correctly. |
| M5 Accuracy | Board 16k int16: mean=0.0050 dB, max=0.1281 dB. Accuracy=62.50% (matches laptop). |

---

## Dataset

- **File:** `team_09_dataset.npz` / `team_09_dataset.csv`
- **Shape:** `(7056, 40)` float32 — 7,056 frames × 40 log-mel features
- **Classes (1,176 frames each):** `on`, `off`, `stop`, `go`, `other`, `silence`
- **Source:** 24 clips per class, 1 s each, 16 kHz int16, streamed via USB CDC
- **See:** `data_card.md` for full provenance and collection details

---

## Notes / Troubleshooting

- **`PSRAM=opi`** is required for N16R8. Using `QSPI PSRAM` gives `ERR no psram`.  
- **`esp_sr_16` partition scheme** causes esptool upload failure — use the custom `partitions.csv` instead.
- **Starter `dft()`** is O(N²) with repeated `cosf/sinf` → 1,863 ms/frame, 16/499 frames received.  
  Replacement radix-2 FFT in `features.h` → 593 µs/frame.
- **`&&` is not valid PowerShell** — use `;` or `if ($LASTEXITCODE -eq 0)` chains.
