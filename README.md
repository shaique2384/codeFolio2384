# `codeFolio2384` 
## For The Latest 'Folio' Visit **[codeFolio2384-commit-15th-december](https://github.com/shaique2384/codeFolio2384-commit-15th-december)**
Algorithmic composition scripts in Python (`music21`), sonic-to-spatial parametric architecture and `Gem` audiovisual pipelines (`brickDance-under_a_paper_Sun`, Pure Data / PlugData, Rhino/Grasshopper, Blender, and Practical-RIFE), neural sequence modeling pipelines for solo guitar improvisation (with musicological & ethnomusicological analysis scope), and LACM recital/composition works by **Md Shaique Ali**.

This portfolio explores how structured musical constraints, formal grammars, real-time signal/data routing, parametric geometry, and deep learning generate evolving harmonic, rhythmic, spatial, and textural behavior across symbolic, DSP, CAD/3D, neural, and live ensemble environments.

## Performance & Recital Playlists
- **[MMus Thesis Recital](https://youtube.com/playlist?list=PLv7f22l4IHyn6BO_MauHuffgXyFtQnHYX&si=5f8n-Dd5Axfkk3rF)** *(2026 | Live Performance Video | Guitar & Ensemble)* — Master of Music in Guitar Performance thesis recital at the Los Angeles College of Music (LACM).
- **[Performance Playlist - Advanced Ensemble](https://youtube.com/playlist?list=PLv7f22l4IHykepNaEAEscX0UkgZU8gNF1&si=yz1wqL_-0rjitumz)** *(2025 | 4 Videos (YouTube Playlist) | Guitar & Ensemble)* — Live ensemble performances from LACM.

> **Datasets, Feature JSONs, Trained Weights & Media Archives (Google Drive & Cloudflare R2)**  
> Large `.blend` scenes, rendered videos, feature JSONs, token datasets, PyTorch model checkpoints, and session media—including **>100 MB** Google Drive items such as `solo_bot_c_8m_2buf_v2.pt` (364.3 MB), `train.json` (282.1 MB), `train_raw.json` (202.2 MB), and `reaper_sessions/Media/C Major Pad [hhPX4n8rPIU].wav` (659.2 MB)—are hosted in the shared Google Drive folders:  
> - **`brickDance-under_a_paper_Sun` Archive:** [Google Drive (`brickDance`)](https://drive.google.com/drive/folders/1hiSFdRP_ZRSPaefxMr3zCnd-IpLD869F?usp=drive_link)  
> - **`soloingShaique_gpt_model_UPDATED` Archive:** [Google Drive (`soloingShaique`)](https://drive.google.com/drive/folders/1Bql5U7FHLZCbUVh6wDdh0LZ1XJRRoKCa?usp=sharing)  
>  
> Select feature JSONs, token datasets, and model checkpoints are also mirrored on Cloudflare R2 (`soloingshaique-files`) via `https://soloingshaique-files.shaique2384.workers.dev/<object_name>` (with `Last-Modified` and `ETag` stripped and `Content-Disposition: attachment`). See [`brickDance-under_a_paper_Sun/README.md`](brickDance-under_a_paper_Sun/README.md), [`soloingShaique_gpt_model/README.md`](soloingShaique_gpt_model/README.md), and [`soloingShaique_gpt_model_UPDATED/README.md`](soloingShaique_gpt_model_UPDATED/README.md) for details.  
> **Privacy Note:** Raw 48 kHz audio stems (`train.wav` and `val.wav`) are **not** hosted publicly to protect underlying recordings and royalty rights.

## Repository Structure

### `brickDance-under_a_paper_Sun/` — Sonic-to-Spatial Parametric Architecture Pipeline
See [`brickDance-under_a_paper_Sun/README.md`](brickDance-under_a_paper_Sun/README.md) for full architecture and benchmark details (*"BRICK-DANCE under a PAPER-SUN!"*, paired with a *Pantheon* (2022)-inspired soundtrack and `paperCaeneus.pd` Gem paper-sky visuals) and [Google Drive (`brickDance`)](https://drive.google.com/drive/folders/1hiSFdRP_ZRSPaefxMr3zCnd-IpLD869F?usp=drive_link) for scene binaries and media:
- **`01_pd_stereo_array_sender.pd`** — Pure Data / PlugData stereo-array sender exporting left/right channel buffers via `[tabwrite~]` and `[netsend]` over sockets `9001` and `9003` (128 floats per channel).
- **`02_pd_to_json_bridge.py`** — Python listener and serializer writing left and right 128-float channel JSON state files for frame-synchronous evaluation.
- **`03a_gh_pd_to_py_receiver.py`**, **`03b_gh_json_to_geometry.py`**, **`03c_gh_wine_obj_exporter.py`**, & **`04_brickDance_parametric_wall.gh`** — Rhino 9 / Grasshopper (`#! python 3`) dual-channel (`'L'` and `'R'`) vector motion, contour/frame mapping, mesh assembly, and Linux/Wine-compatible `.obj` frame exporter.
- **`05_blender_frame_updater.py`** & **`brickDance.blender.py`** — Blender `bpy` frame handlers (`frame_change_pre`, `render_init`, `render_pre`) hot-swapping `.obj` geometry onto `wall_frame_0001` while preserving `BrickWall_Mat`, sky/paper visuals, and ground scatter elements for Cycles + NVIDIA OptiX rendering and **Practical-RIFE** (PyTorch/CUDA) frame interpolation.
- **Companion Artifacts:** [`brickDance_gh_architecture.png`](brickDance-under_a_paper_Sun/brickDance_gh_architecture.png), `brickDance.blend`, `brickDance.blend1`, and `brickDance-under_a_paper_Sun.mp4`.

### `soloingShaique_gpt_model/`
Two-stage 48 kHz mono solo guitar feature extraction, GPT-style sequence generation, and real-time DAW solo trading pipeline (see [`soloingShaique_gpt_model/README.md`](soloingShaique_gpt_model/README.md) and [Google Drive (`soloingShaique`)](https://drive.google.com/drive/folders/1Bql5U7FHLZCbUVh6wDdh0LZ1XJRRoKCa?usp=sharing)):
- **`solo_stem_to_midi_quantized&unquantized_120BPM.py`** — Wiener–Khinchin autocorrelation pitch estimation (`freq_hz`, `midi_float`, `midi_note`) and RFFT band amplitude (`pitch_db`, `amp_128`) at a 10 ms hop, supporting both unquantized and 120 BPM grid-quantized output.
- **`train_melody_generator_from_quantized_midi.py`**, **`.ipynb`**, **`trained_melody_generator_from_quantized_midi.py`**, & **`export_melody_generator_tokens.py`** — Stage 1 quantized melody GPT (`sdpa_dur_v2`) training, inference, and token export.
- **`train_unquantized_from_quantized.py`**, **`.ipynb`**, **`trained_unquantized_from_quantized.py`**, & **`export_unquantize_from_quantize_tokens.py`** — Stage 2 expressive timing and dynamics unquantization pipeline.
- **`json_to_midi.py`**, **`val_midi_to_json.py`**, **`val_json_to_midi.py`**, **`live_solo_watcher.py`**, & **`reaper_trading_trigger.py`** — Real-time inference watcher, JSON/MIDI conversion utilities, validation artifacts (`train.midi`, `val.midi`, `val.json`, `val_raw.json`), and REAPER DAW integration for automated call-and-response solo trading.

### `soloingShaique_gpt_model_UPDATED/`
Updated 24-measure live WAV-seeded REAPER trading pipeline, growing-WAV PCM fallback, 5-cycle demo/renders, and musicological/ethnomusicological motif-analysis scope (see [`soloingShaique_gpt_model_UPDATED/README.md`](soloingShaique_gpt_model_UPDATED/README.md)):
- **`solo_stem_to_midi_quantizedORunquantized_120BPM.py`** — 48 kHz mono feature extractor feeding both live WAV seed extraction and unquantized pitch/micro-timing analysis.
- **`live_solo_watcher.py`**, **`reaper_trading_trigger.py`**, & **`build_reaper_project.py`** — Largest-overlap Track 1 WAV resolution, raw PCM fallback for unclosed headers, `val_nonsilent.json` fallback seed, and Track 2 insertion at Measure 17.
- **Session & Verification Artifacts:** `reaper_sessions/solo_bot_live.RPP`, `soloingShaique_gpt_model_UPDATED_demo.mp4` (78.5 MB), and `reaper_sessions/Media/Renders/solo_bot_render_1.wav`–`solo_bot_render_5.wav`.

### `python_projects/`
See [`python_projects/README.md`](python_projects/README.md) for full details:
- **`0.code'Folio.ipynb`** — Notebook documentation and walkthrough of the algorithmic composition studies.
- **`1.soloingCorea.py`** — Jazz-fusion-inspired algorithmic study in `music21` featuring constrained melodic random walks with non-repeating rests, `C2`–`C4` harmonic voicings, and four-bar minor-third (`m3`) modulations.
  - Rendered score & audio: [`1.soloing_corea-time_from_epoch.pdf`](python_projects/1.soloing_corea-time_from_epoch.pdf) | [`1.soloing_corea-time_from_epoch.wav`](python_projects/1.soloing_corea-time_from_epoch.wav)
- **`2.aestheticsOfThrift.py`** — L-system composition study in `music21` drawing on Catherine Dee's *"aesthetic of thrift"* in landscape design. Uses context-free and context-sensitive rewrite rules to pair a `C4`–`C7` melody (with 16th-note chromatic embellishments) against strictly diatonic `C`-major four-note closed chord cells in `C2`–`C4` across eight `4/4` measures. *(Note: Execution of this script outputs the `2.aesthetics_of_thrift-time_from_epoch.pdf/.wav` sequence variants).*
  - Rendered score & audio: [`2.aesthetics_of_thrift-time_from_epoch.pdf`](python_projects/2.aesthetics_of_thrift-time_from_epoch.pdf) | [`2.aesthetics_of_thrift-time_from_epoch.wav`](python_projects/2.aesthetics_of_thrift-time_from_epoch.wav)

### `pure_data_projects/`
See [`pure_data_projects/README.md`](pure_data_projects/README.md) for full details:
- **`pantheon57.pd`**, [`pantheon57.pdf`](pure_data_projects/pantheon57.pdf), [`pantheon57.wav`](pure_data_projects/pantheon57.wav), & [`pantheon57.mp4`](pure_data_projects/pantheon57.mp4) — Pure Data / PlugData generative polymeter (`% 5` / `% 14`) and dual-cycle synthesis patch, documentation, and audio/video realizations.
- **`drumSoloKaspi.pd`**, [`drumSoloKaspi.pdf`](pure_data_projects/drumSoloKaspi.pdf), & [`drumSoloKaspi.mp4`](pure_data_projects/drumSoloKaspi.mp4) — Pure Data / PlugData 16-step modular hybrid sequencer and synthesis/effects patch, paired with 25 drum stem assets (`*_BANDLAB.wav`: `kick`, `snare`, `toms`, `CL`/`O` hi-hats).
- **`paperCaeneus.pd`**, [`paperCaeneus.pdf`](pure_data_projects/paperCaeneus.pdf), & [`paperCaeneus.mp4`](pure_data_projects/paperCaeneus.mp4) — Pure Data (`Gem`) audiovisual patch framed around Ovid's Caeneus, the Gemini twin threshold, and recursive *anima*/*animus* reflection, linking stereo audio playback (`pantheon57.wav`), `metro 120` array/delay sampling, and two phase-shifted `gemhead` geometry chains (`draw line` wireframe vs. solid `cube` with `colorRGB`, `scaleXYZ`, and `rotateXYZ`).
- **`melody.pd`** & [`soloingCorea.mp4`](pure_data_projects/soloingCorea.mp4) — Pure Data melodic/synthesis patch and companion video realization.

### `LACM_projects/`
See [`LACM_projects/README.md`](LACM_projects/README.md) for full details:
- **`MMus Thesis, Md Shaique Ali.pdf`** — Master of Music thesis document.
- **`First_Year_Recital_Charts/`** — Performance charts and rearrangements (*"Litha - Chick Corea.pdf"*, *"Sitting on Top Of The World"*, *"Take Five - Dave Brubeck"*).
- **`Thesis_Recital_Charts/`** — Four jazz-fusion charts currently in the folder (*"1. 500_Miles_High shaique Final.pdf"*, *"2. Birds of Fire Final.pdf"*, *"5. Nardis Final.pdf"*, *"6. Every Body_s Party Final.pdf"*).
- **`heNamaji_Mitch_Forman_on_piano/`** — Rearrangement lead sheet (`He_Namaji_Lead_Sheet.pdf`), WAV mix (`He_Namaji_rearrange.wav`), and performance video (`heNamaji.mp4`) of Kazi Nazrul Islam's *"He Namaji"*, featuring **Mitchell Forman** on piano.
- **`voyager2_maidenVoyage_implementation_project/`** — Original 56-measure quartet composition (*Voyager 2 — Event Horizon*, `voyager2.pdf`, `voyager2.mp3`, `voyager2.mp4`) inspired by Herbie Hancock's *"Maiden Voyage"*.
- **`String_Quartet_in_F_Lydian/`** — Original 16-measure contrapuntal string quartet score (`String_Quartet_in_F_Lydian.pdf`, `String_Quartet_in_F_Lydian.mp3`, `String_Quartet_in_F_Lydian.mp4`).

## Tools & Environment
- **Python & ML / Audio / Video:** `music21`, `mido`, `NumPy`, `SciPy`, `SoundFile`, `PyTorch`, `Practical-RIFE`, `FFmpeg`, Jupyter Notebook, MuseScore, REAPER ReaScript
- **Spatial / CAD / 3D & DSP:** Rhino 9 / Grasshopper (via Wine on Linux), Blender (`bpy`, Cycles, OptiX), Pure Data / PlugData, `Gem`

## License
Released under the [GNU General Public License v3.0](LICENSE).