# `soloing_Shaique_gpt_model`

An end-to-end audio-to-MIDI feature extraction and GPT-style sequence modeling pipeline for expressive solo guitar improvisation.

> **Datasets, Audio Stems & Trained Weights (Google Drive)**  
> Because the 48 kHz audio streams, frame-level feature JSONs, and model checkpoints exceed GitHub's file size limits, all heavy artifacts are hosted externally:  
> **[Access Data, Audio & Trained Models on Google Drive](https://drive.google.com/drive/folders/1jBYMWWExlAmTmbPMgLjSF4PfZ0HIuIA3?usp=drive_link)**

---

## Project Overview

This sub-repository contains the Python scripts and Jupyter notebooks used to extract symbolic and expressive performance features from solo guitar audio and train autoregressive transformer models in two stages:

1. **Audio-to-MIDI Feature Extraction (`solo_stem_to_midi_quantized&unquantized_1...`)**
   * Processes **48 kHz mono** solo stems (isolated via Demucs, centered in the key of **C**, aligned around a **120 BPM** grid, filtered with ~70 Hz high-pass / 15 kHz low-pass, manually cleaned/crossfaded, and limited at a `-3 dB` ceiling).
   * Extracts frame-by-frame fundamental frequency (`freq_hz`, continuous `midi_float`, nearest `midi_note`) via **Wiener–Khinchin autocorrelation** with parabolic peak interpolation, alongside spectral band amplitude (`pitch_db` mapped to `0–127` `amp_128`) at a **10 ms hop** (`40 ms` Hann window).
   * Outputs both **120 BPM grid-quantized** and **unquantized** JSON streams (`train` ~1 hour / `val` ~5 minutes) so metrical structure and expressive micro-timing can be modeled separately.

2. **Stage 1 — Quantized Melody Generator (`train_melody_generator_from_quantized_midi...`)**
   * Trains a GPT-style autoregressive transformer on the 120 BPM grid-quantized pitch/amplitude sequences to learn phrasing, contour, and tonal structure in C.
   * Includes inference/export scripts (`trained_melody_generator_from_quantized_m...`, `export_melody_generator_tokens.py`) to generate and export symbolic token sequences.

3. **Stage 2 — Expressive Unquantization Model (`train_unquantized_from_quantized...`)**
   * Trains a second sequence model (`train_unquantized_from_quantized.py` / `.ipynb`) that maps quantized grid sequences to unquantized timing and dynamic nuances—restoring micro-timing feel, articulation, and expressive velocity contours.
   * Includes inference/export scripts (`trained_unquantized_from_quantized.py`, `export_unquantize_from_quantize_tokens.py`) for generating humanized performance tokens.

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
| `hello.py` | Environment / quick sanity check script |

---

## Quickstart

1. **Download the datasets and checkpoints** from the [Google Drive folder](https://drive.google.com/drive/folders/1jBYMWWExlAmTmbPMgLjSF4PfZ0HIuIA3?usp=drive_link) into your local working directory.
2. **Install dependencies:**
   ```bash
   pip install numpy scipy soundfile torch