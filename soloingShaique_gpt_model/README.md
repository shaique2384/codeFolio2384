# `soloingShaique_gpt_model_UPDATED`

An end-to-end audio-to-MIDI feature extraction, run-length tokenized GPT sequence modeling, and live REAPER DAW call-and-response improvisation pipeline in the key of **C** at **120 BPM**.

> **Model Weights, Feature JSONs & MIDI Artifacts (Google Drive)**  
> Because large feature JSONs (`train.json`, `val.json`) and trained model checkpoints (`solo_bot_c_8m_2buf_v2.pt`, ~364 MB) exceed GitHub's file size limits, all datasets, logs, and weights are hosted in the shared Google Drive folder:  
> **[Download Artifacts from Google Drive](https://drive.google.com/drive/folders/1Bql5U7FHLZCbUVh6wDdh0LZ1XJRRoKCa?usp=sharing)**  
>
> **Privacy Note:** Raw 48 kHz audio stems (`train.wav` and `val.wav`) are **not** hosted publicly to protect underlying recordings and royalty rights.

---

## **Project Overview**

This repository implements a real-time **16-measure trading cycle** (`8m` Human Solo → `6m` Analysis + `2m` Compute Buffer → `8m` Model Playback) at **120 BPM** in **4/4 time**:

1. **Audio-to-MIDI Feature Extraction (`solo_stem_to_midi_quantizedORunquantized_120BPM.py`)**
   - Processes **48 kHz mono** solo guitar stems (isolated via Demucs, centered in **C**, aligned to a **120 BPM** grid, band-limited ~70 Hz–15 kHz, and normalized to `-3 dB`).
   - Extracts fundamental frequency (`freq_hz`, continuous `midi_float`, quantized `midi_note`) via **Wiener–Khinchin autocorrelation** with parabolic peak interpolation alongside spectral amplitude (`0–127` `amp_128`).
   - Produces quantized and unquantized JSON streams (`train.json`, `train_raw.json`, `val.json`, `val_raw.json`) and MIDI references (`train.midi`, `val.midi`).

2. **Melody Transformer (`train_melody_generator_from_quantized_midi.py` — `sdpa_dur_v2`)**
   - **Architecture:** 10-layer, 8-head, 512-dim pre-norm GPT decoder (`block_size=128`, `vocab_size=237`) using fused QKV projections and vectorized `F.scaled_dot_product_attention(..., is_causal=True)` with `bfloat16`/`float16` AMP.
   - **Run-Length Structured Vocabulary:** Encodes consecutive identical `(pitch, velocity)` frames into `PITCH_0..127`, `DUR_1..32`, and `VEL_0..124` (step 4), alongside `REST_1..32` and trading-phase markers (`KEY_C`, `SOLO_8M_*`, `ANALYSIS_6M_*`, `BUF_2M_*`, `PLAYBACK_8M_*`, `BAR_*`).

3. **Live REAPER Call-and-Response Trading (`live_solo_watcher.py` + `reaper_trading_trigger.py`)**
   - **Measures 1–6 (`0..24` beats):** REAPER captures recorded MIDI notes from **Track 1** into `live_solo_seed.json`.
   - **Measure 7.1.00 (`24.0` beats):** `reaper_trading_trigger.py` writes `live_trade_trigger.json`, giving `live_solo_watcher.py` a **2-measure (4.0s) compute buffer** to generate the response and export `live_response_out.mid`.
   - **Measure 9.1.00 (`32.0` beats):** REAPER verifies the `(cycle, trigger_timestamp)` handshake, inserts `live_response_out.mid` onto **Track 2**, clamps length to 8 measures (`16.0s`), and plays back the response.

---

## **Repository Structure**

| File | Role |
| :--- | :--- |
| `README.md` | Project documentation, 16m trading architecture, and Google Drive artifact links |
| `solo_stem_to_midi_quantizedORunquantized_120BPM.py` | 48 kHz mono WAV → quantized & unquantized MIDI/amplitude JSON feature extractor |
| `train_melody_generator_from_quantized_midi.py` | Stage 1 GPT trainer (`sdpa_dur_v2`, Flash SDPA, cosine LR + warmup, atomic checkpoints) |
| `export_melody_generator_tokens.py` | Exports `train.json` / `val.json` frame streams into space-separated `.txt` token files |
| `trained_melody_generator_from_quantized_midi.py` | Resident GPU inference engine (`MelodyGeneratorEngine`) & CLI generator |
| `live_solo_watcher.py` | Background GPU watcher converting `live_trade_trigger.json` → `live_melody_out.json` & `live_response_out.mid` |
| `reaper_trading_trigger.py` | REAPER ReaScript capturing Track 1 MIDI solo notes (bars 1–6) and inserting Track 2 responses (bar 9) |
| `json_to_midi.py` | Converts quantized/unquantized JSON note & frame grids into `.mid` files |
| `val_midi_to_json.py` | Converts validation `.midi` data into JSON format |
| `val_json_to_midi.py` | Converts validation `.json` data back into `.midi` format |
| `train.midi` / `val.midi` | Training and validation MIDI reference files |
| `train_session_100k.txt` | Training loss & throughput log from the 100k-step training session |

---

## **Quickstart**

### 1. Environment & Artifacts
1. Install Python dependencies:
    ```bash
    pip install numpy scipy soundfile torch
    ```
2. Download `solo_bot_c_8m_2buf_v2.pt` (and `train.json` / `val.json` if training or evaluating) from the Google Drive Folder into the local working directory.

## **Training & Token Export**
   - Train from scratch or resume:
      ```bash
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train_melody_generator_from_quantized_midi.py \
        -train_tokens train.json \
        -val_tokens val.json \
        -ckpt solo_bot_c_8m_2buf_v2.pt \
        -batch_size 64 \
        -block_size 128 \
        -max_iters 100000 \
        -max_hours 6.0 \
        -warmup_steps 1000 \
        -eval_every 1000 \
        -save_every 2500
      ```
   - Export `.txt` token streams (optional):
      ```bash
      python export_melody_generator_tokens.py -train_json train.json -val_json val.json
      ```

## **Offline Generation Test**

```bash
python trained_melody_generator_from_quantized_midi.py \
  -ckpt solo_bot_c_8m_2buf_v2.pt \
  -in_json val.json \
  -out_json generated_melody_q.json \
  --scale-vel-127
```

## **Live REAPER Trading Setup**

1. Start the GPU watcher in a terminal (tmux):
```bash
SOLO_BOT_BASE_DIR="/path/to/soloingShaique_gpt_model_UPDATED" \
python live_solo_watcher.py
```
2. In REAPER (set to 120 BPM, 4/4):
	• Track 1: Arm for MIDI recording (I_RECARM enabled) for the human solo input.
	• Track 2: Load a software instrument (e.g., ReaSynth) to receive generated .mid responses.
	• Load and select run and close reaper_trading_trigger.py via Actions → ReaScript.
3. Press Record/Play from Measure 1: solo across Measures 1–6, pause/wrap up through the Measure 7–8 compute buffer, and hear the model answer on Track 2 at Measure 9.

## **Hosted Google Drive Artifacts**

All large files are available in the [Google Drive Archive](https://drive.google.com/drive/folders/1Bql5U7FHLZCbUVh6wDdh0LZ1XJRRoKCa?usp=sharing):
- Model Checkpoint: `solo_bot_c_8m_2buf_v2.pt` (364.3 MB, sdpa_dur_v2 weights)
- Datasets & Reference MIDI: `train.json` (282.1 MB), `train_raw.json` (202.2 MB), `train.midi` (388 KB), `val.json` (29.6 MB), `val_raw.json` (21.2 MB), `val.midi` (45 KB)
- Scripts & Logs:
  ```
  train_session_100k.txt, train_melody_generator_from_quantized_midi.py,
  trained_melody_generator_from_quantized_midi.py,
  export_melody_generator_tokens.py,
  live_solo_watcher.py,
  reaper_trading_trigger.py,
  json_to_midi.py,
  val_midi_to_json.py,
  val_json_to_midi.py,
  solo_stem_to_midi_quantizedORunquantized_120BPM.py
  ```