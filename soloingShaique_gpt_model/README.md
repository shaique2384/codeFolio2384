# `soloing_Shaique_gpt_model`

An end-to-end audio-to-MIDI feature extraction and GPT-style sequence modeling pipeline for expressive solo guitar improvisation.

> **Datasets, Feature JSONs & Trained Weights (Cloudflare R2)**  
> Because frame-level feature JSONs and model checkpoints exceed GitHub's file size limits, processed artifacts are served via Cloudflare R2 (`soloingshaique-files`) through a Cloudflare Worker proxy (`https://soloingshaique-files.shaique2384.workers.dev/<object_name>`) with `Last-Modified` and `ETag` headers stripped and `Content-Disposition: attachment` set on responses.  
> **Privacy Note:** Raw 48 kHz audio stems (`train.wav` and `val.wav`) are **not** hosted on R2 or included in public downloads to protect underlying recordings and royalty rights.

---

## Project Overview

This sub-repository contains the Python scripts and Jupyter notebooks used to extract symbolic and expressive performance features from solo guitar audio and train autoregressive transformer models in two stages:

1. **Audio-to-MIDI Feature Extraction (`solo_stem_to_midi_quantized&unquantized_1...`)**
   - Processes **48 kHz mono** solo stems (isolated via Demucs, centered in the key of **C**, aligned around a **120 BPM** grid, filtered with ~70 Hz high-pass / 15 kHz low-pass, manually cleaned/crossfaded, and limited at a `-3 dB` ceiling).
   - Extracts frame-by-frame fundamental frequency (`freq_hz`, continuous `midi_float`, nearest `midi_note`) via **Wiener–Khinchin autocorrelation** with parabolic peak interpolation, alongside spectral band amplitude (`pitch_db` mapped to `0–127` `amp_128`) at a **10 ms hop** (`40 ms` Hann window).
   - Outputs both **120 BPM grid-quantized** and **unquantized** JSON streams (`train` ~1 hour / `val` ~5 minutes) so metrical structure and expressive micro-timing can be modeled separately.

2. **Stage 1 — Quantized Melody Generator (`train_melody_generator_from_quantized_midi...`)**
   - Trains a GPT-style autoregressive transformer on the 120 BPM grid-quantized pitch/amplitude sequences to learn phrasing, contour, and tonal structure in C.
   - Includes inference/export scripts (`trained_melody_generator_from_quantized_m...`, `export_melody_generator_tokens.py`) to generate and export symbolic token sequences.

3. **Stage 2 — Expressive Unquantization Model (`train_unquantized_from_quantized...`)**
   - Trains a second sequence model (`train_unquantized_from_quantized.py` / `.ipynb`) that maps quantized grid sequences to unquantized timing and dynamic nuances—restoring micro-timing feel, articulation, and expressive velocity contours.
   - Includes inference/export scripts (`trained_unquantized_from_quantized.py`, `export_unquantize_from_quantize_tokens.py`) for generating humanized performance tokens.

---

## Repository Structure

| File | Role |
| :--- | :--- |
| `solo_stem_to_midi_quantized&unquantized_1...` | 48 kHz mono WAV $\rightarrow$ quantized & unquantized MIDI/amplitude JSON feature extractor (`NumPy`, `SciPy`, `SoundFile`) |
| `train_melody_generator_from_quantized_midi.*` | Training script & notebook for Stage 1 (120 BPM grid-quantized melody GPT) |
| `trained_melody_generator_from_quantized_m...` | Inference & generation script using the trained Stage 1 checkpoint |
| `export_melody_generator_tokens.py` | Tokenizes and exports generated Stage 1 quantized sequences |
| `train_unquantized_from_quantized.*` | Training script & notebook for Stage 2 (quantized $\rightarrow$ unquantized expressive timing/dynamics model) |
| `trained_unquantized_from_quantized.py` | Inference script for generating expressive unquantized output from quantized inputs |
| `export_unquantize_from_quantize_tokens.py` | Exports final unquantized performance tokens for downstream playback/synthesis |
| `json_to_midi.py` | Converts JSON note/frame predictions into standard `.mid` files |
| `live_solo_watcher.py` | Live inference watcher for real-time solo response generation |
| `reaper_trading_trigger.py` | REAPER DAW integration trigger for automated call-and-response trading |
| `hello.py` | Environment / quick sanity check script |

---

## Quickstart

1. **Download the checkpoints and datasets** via `curl` (or the direct links below) into your local working directory:
   ```bash
   curl -fsSL "https://soloingshaique-files.shaique2384.workers.dev/solo_bot_c_8m_2buf.pt" -o solo_bot_c_8m_2buf.pt
   curl -fsSL "https://soloingshaique-files.shaique2384.workers.dev/unquantizer_c_8m_2buf.pt" -o unquantizer_c_8m_2buf.pt
   curl -fsSL "https://soloingshaique-files.shaique2384.workers.dev/val.json" -o val.json
   ```

2. **Install dependencies:**
   ```bash
   pip install numpy scipy soundfile torch
   ```

---

## Model Checkpoints, Datasets & Artifacts

### Core Checkpoints
- **Solo Bot Checkpoint (`solo_bot_c_8m_2buf.pt`):** [Download](https://soloingshaique-files.shaique2384.workers.dev/solo_bot_c_8m_2buf.pt)
- **Unquantizer Checkpoint (`unquantizer_c_8m_2buf.pt`):** [Download](https://soloingshaique-files.shaique2384.workers.dev/unquantizer_c_8m_2buf.pt)

### Datasets & Token Files
- **JSON Splits:**
  - `train.json`: [Download](https://soloingshaique-files.shaique2384.workers.dev/train.json)
  - `unquantized_train.json`: [Download](https://soloingshaique-files.shaique2384.workers.dev/unquantized_train.json)
  - `val.json`: [Download](https://soloingshaique-files.shaique2384.workers.dev/val.json)
  - `val_nonsilent.json`: [Download](https://soloingshaique-files.shaique2384.workers.dev/val_nonsilent.json)
  - `unquantized_val.json`: [Download](https://soloingshaique-files.shaique2384.workers.dev/unquantized_val.json)
- **Token Files:**
  - `train_tokens.txt`: [Download](https://soloingshaique-files.shaique2384.workers.dev/train_tokens.txt)
  - `quantized_train_x_token.txt`: [Download](https://soloingshaique-files.shaique2384.workers.dev/quantized_train_x_token.txt)
  - `unquantized_train_token.txt`: [Download](https://soloingshaique-files.shaique2384.workers.dev/unquantized_train_token.txt)
  - `val_tokens.txt`: [Download](https://soloingshaique-files.shaique2384.workers.dev/val_tokens.txt)
  - `quantized_val_x_token.txt`: [Download](https://soloingshaique-files.shaique2384.workers.dev/quantized_val_x_token.txt)
  - `unquantized_val_token.txt`: [Download](https://soloingshaique-files.shaique2384.workers.dev/unquantized_val_token.txt)

### Inference, MIDI Outputs & Logs
- **JSON & Trigger Outputs:**
  - `live_melody_out.json`: [Download](https://soloingshaique-files.shaique2384.workers.dev/live_melody_out.json)
  - `live_melody_quantized.json`: [Download](https://soloingshaique-files.shaique2384.workers.dev/live_melody_quantized.json)
  - `live_unquantized_out.json`: [Download](https://soloingshaique-files.shaique2384.workers.dev/live_unquantized_out.json)
  - `unquantized_val_out.json`: [Download](https://soloingshaique-files.shaique2384.workers.dev/unquantized_val_out.json)
  - `live_trade_trigger.json`: [Download](https://soloingshaique-files.shaique2384.workers.dev/live_trade_trigger.json)
- **MIDI Outputs:**
  - `live_response_out.mid`: [Download](https://soloingshaique-files.shaique2384.workers.dev/live_response_out.mid)
  - `unquantized_val_out.mid`: [Download](https://soloingshaique-files.shaique2384.workers.dev/unquantized_val_out.mid)
- **Training Logs:**
  - `tmux_train_log.txt`: [Download](https://soloingshaique-files.shaique2384.workers.dev/tmux_train_log.txt)
  - `tmux_unquantizer_25k_log.txt`: [Download](https://soloingshaique-files.shaique2384.workers.dev/tmux_unquantizer_25k_log.txt)