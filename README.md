# `codeFolio2384`

> **Updated Snapshot (`codeFolio2384-commit-15th-december`):** View the latest updated repository snapshot and files at [`https://github.com/shaique2384/codeFolio2384-commit-15th-december`](https://github.com/shaique2384/codeFolio2384-commit-15th-december).

Algorithmic composition scripts in Python (`music21`), real-time audio/DSP patches in Pure Data / PlugData, and neural sequence modeling pipelines for solo guitar improvisation by **Mohammad Shaique Ali**.

This portfolio explores how structured musical constraints, formal grammars, real-time signal/data routing, and deep learning generate evolving harmonic, rhythmic, and textural behavior across symbolic, DSP, and neural environments.

## Performance & Recital Playlists
- **[5. MMus Thesis Recital](https://youtube.com/playlist?list=PLv7f22l4IHyn6BO_MauHuffgXyFtQnHYX&si=5f8n-Dd5Axfkk3rF)** *(2026 | Live Performance Video | Guitar & Ensemble)* — Master of Music in Guitar Performance thesis recital at the Los Angeles College of Music (LACM).
- **[6. Performance Playlist - Advanced Ensemble](https://youtube.com/playlist?list=PLv7f22l4IHykepNaEAEscX0UkgZU8gNF1&si=yz1wqL_-0rjitumz)** *(2025 | 4 Videos (YouTube Playlist) | Guitar & Ensemble)* — Live ensemble performances from LACM.

> **Datasets, Feature JSONs & Trained Weights (Cloudflare R2)**  
> Frame-level feature JSONs, token datasets, and PyTorch model checkpoints are hosted on Cloudflare R2 (`soloingshaique-files`) and served via a Cloudflare Worker proxy (`https://soloingshaique-files.shaique2384.workers.dev/<object_name>`) with `Last-Modified` and `ETag` headers stripped and `Content-Disposition: attachment` set on responses. See [`soloingShaique_gpt_model/README.md`](soloingShaique_gpt_model/README.md) for direct download links.  
> **Privacy Note:** Raw 48 kHz audio stems (`train.wav` and `val.wav`) are **not** hosted on R2 or included in public downloads to protect underlying recordings and royalty rights.

## Repository Structure

### `soloingShaique_gpt_model/`
Two-stage 48 kHz mono solo guitar feature extraction, GPT-style sequence generation, and real-time DAW solo trading pipeline (see [`soloingShaique_gpt_model/README.md`](soloingShaique_gpt_model/README.md)):
- **`solo_stem_to_midi_quantized&unquantized_120BPM.py`** & **`.ipynb`** — Wiener–Khinchin autocorrelation pitch estimation (`freq_hz`, `midi_float`, `midi_note`) and RFFT band amplitude (`pitch_db`, `amp_128`) at a 10 ms hop, supporting both unquantized and 120 BPM grid-quantized output.
- **`train_melody_generator_from_quantized_midi.py`**, **`.ipynb`**, **`trained_melody_generator_from_quantized_midi.py`**, & **`export_melody_generator_tokens.py`** — Stage 1 quantized melody GPT training, inference, and token export.
- **`train_unquantized_from_quantized.py`**, **`.ipynb`**, **`trained_unquantized_from_quantized.py`**, & **`export_unquantize_from_quantize_tokens.py`** — Stage 2 expressive timing and dynamics unquantization pipeline.
- **`json_to_midi.py`**, **`live_solo_watcher.py`**, & **`reaper_trading_trigger.py`** — Real-time inference watcher, JSON-to-MIDI converter, and REAPER DAW integration for automated call-and-response solo trading.
- **`hello.py`** — Environment sanity check script.

### `python_projects/`
- **`0.code'Folio.ipynb`** — Notebook documentation and walkthrough of the algorithmic composition studies.
- **`1.soloingCorea.py`** — Jazz-fusion-inspired algorithmic study in `music21` featuring constrained melodic random walks with non-repeating rests, `C2`–`C4` harmonic voicings, and four-bar minor-third (`m3`) modulations.
  - Rendered score: [`1.soloing_corea-time_from_epoch.pdf`](python_projects/1.soloing_corea-time_from_epoch.pdf)
  - Rendered audio: [`1.soloing_corea-time_from_epoch.wav`](python_projects/1.soloing_corea-time_from_epoch.wav)

- **`2.aestheticsOfThrift.py`** — L-system composition study in `music21` drawing on Catherine Dee's *"aesthetic of thrift"* in landscape design. Uses context-free and context-sensitive rewrite rules to pair a `C4`–`C7` melody (with 16th-note chromatic embellishments) against strictly diatonic `C`-major four-note closed chord cells in `C2`–`C4` across eight `4/4` measures.
  - Rendered score: [`2.aesthetics_of_thrift-time_from_epoch.pdf`](python_projects/2.aesthetics_of_thrift-time_from_epoch.pdf)
  - Rendered audio: [`2.aesthetics_of_thrift-time_from_epoch.wav`](python_projects/2.aesthetics_of_thrift-time_from_epoch.wav)

### `pure_data_projects/`
- **`pantheon57.pd`** & [`pantheon57.pdf`](pure_data_projects/pantheon57.pdf) — Pure Data / PlugData composition and synthesis patch examining multi-cycle structure and signal/patch routing.
- **`drumSoloKaspi.pd`** & [`drumSoloKaspi.pdf`](pure_data_projects/drumSoloKaspi.pdf) — Pure Data / PlugData percussion and sequencing patch exploring rhythmic patterning and real-time audio processing, paired with drum stem assets (`kick`, `snare`, `toms`, `CL`/`O` hi-hats).
- **`paperCaeneus.pd`** & [`paperCaeneus.pdf`](pure_data_projects/paperCaeneus.pdf) — Pure Data (`Gem`) patch and documentation linking stereo audio playback, `metro 120` array/delay sampling, and real-time 3D transformations (`colorRGB`, `scaleXYZ`, `rotateXYZ`, `cube`).
- **`melody.pd`** — Pure Data melodic/synthesis patch.

## Tools & Environment
- **Python & ML / Audio:** `music21`, `NumPy`, `SciPy`, `SoundFile`, `PyTorch`, Jupyter Notebook, MuseScore, REAPER ReaScript
- **Audio / DSP:** Pure Data / PlugData, Gem

## License
Released under the [GNU General Public License v3.0](LICENSE).