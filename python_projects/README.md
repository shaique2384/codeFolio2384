# `python_projects`

Algorithmic composition studies and symbolic music generation scripts built in Python using **`music21`** by **Mohammad Shaique Ali**.

## Files & Studies

### `0.code'Folio.ipynb`
- Interactive Jupyter Notebook walkthrough and documentation covering the algorithmic composition studies, formal constraints, generative logic and research scopes for the projects in this directory.

### `1.soloingCorea` — Constrained Melodic Walk & Modulation Study
- **`1.soloingCorea.py`** — Jazz-fusion-inspired algorithmic study in `music21` featuring constrained melodic random walks with non-repeating rests, `C2`–`C4` harmonic voicings, and four-bar minor-third (`m3`) modulations inspired from the A section of Coreas's Litha.
- **`1.soloing_corea-time_from_epoch.pdf`** — Engraved musical score rendered from the generated `music21` stream.
- **`1.soloing_corea-time_from_epoch.wav`** — Rendered audio realization of the study.

### `2.aestheticsOfThrift` — L-System Grammar & Diatonic Harmony Study
- **`2.aestheticsOfThrift.py`** — L-system composition study in `music21` drawing on Catherine Dee's *"aesthetic of thrift"* in landscape design. Uses context-free and context-sensitive rewrite rules to pair a `C4`–`C7` melody (with 16th-note chromatic embellishments) against strictly diatonic `C`-major four-note closed chord cells in `C2`–`C4` across eight `4/4` measures. *(Note: This script acts as the execution source that outputs the `2.aesthetics_of_thrift-time_from_epoch` PDF and WAV outputs).* 
- **`2.aesthetics_of_thrift-time_from_epoch.pdf`** — Engraved musical score rendered from the generated `music21` stream.
- **`2.aesthetics_of_thrift-time_from_epoch.wav`** — Rendered audio realization of the study.

## Environment & Dependencies
- **Python 3** with **`music21`**
- **Jupyter Notebook** (for running `0.code'Folio.ipynb`)
- **MuseScore** / MIDI-to-WAV synthesizer (for score engraving and `.wav` rendering)

## License
Released under the [GNU General Public License v3.0](../LICENSE).