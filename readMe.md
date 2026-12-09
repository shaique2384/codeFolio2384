# codeFolio2384

Algorithmic composition scripts in Python (`music21`) and real-time audio/DSP patches in Pure Data / PlugData by **Mohammad Shaique Ali**.

This portfolio explores how structured musical constraints, formal grammars, and real-time signal/data routing generate evolving harmonic, rhythmic, and textural behavior across symbolic and DSP environments.

## Repository Structure

### `python_projects/`
* **`0.code'Folio.ipynb`** — Notebook documentation and walkthrough of the algorithmic composition studies.
* **`1.soloingCorea.py`** — Jazz-fusion-inspired algorithmic study in `music21` featuring constrained melodic random walks with non-repeating rests, `C2`–`C4` harmonic voicings, and four-bar minor-third (`m3`) modulations.
  * Rendered score: [`1.soloing_corea-time_from_epoch.pdf`](python_projects/1.soloing_corea-time_from_epoch.pdf)
  * Rendered audio: [`1.soloing_corea-time_from_epoch.wav`](python_projects/1.soloing_corea-time_from_epoch.wav)
* **`2.aestheticsOfThrift.py`** — L-system composition study in `music21` drawing on Catherine Dee's *"aesthetic of thrift"* in landscape design. Uses context-free and context-sensitive rewrite rules to pair a `C4`–`C7` melody (with 16th-note chromatic embellishments) against strictly diatonic `C`-major four-note closed chord cells in `C2`–`C4` across eight `4/4` measures.
  * Rendered score: [`2.aesthetics_of_thrift-time_from_epoch.pdf`](python_projects/2.aesthetics_of_thrift-time_from_epoch.pdf)
  * Rendered audio: [`2.aesthetics_of_thrift-time_from_epoch.wav`](python_projects/2.aesthetics_of_thrift-time_from_epoch.wav)

### `pure_data_projects/`
* **`pantheon57.pd`** & [`pantheon57.pdf`](pure_data_projects/pantheon57.pdf) — Pure Data / PlugData composition and synthesis patch examining multi-cycle structure and signal/patch routing.
* **`drumSoloKaspi.pd`** & [`drumSoloKaspi.pdf`](pure_data_projects/drumSoloKaspi.pdf) — Pure Data / PlugData percussion and sequencing patch exploring rhythmic patterning and real-time audio processing, paired with drum stem assets (`kick`, `snare`, `toms`, `CL`/`O` hi-hats).
* **`melody.pd`** — Pure Data melodic/synthesis patch.

## Tools & Environment
* **Python:** `music21`, Jupyter Notebook, MuseScore (for score/audio rendering)
* **Audio / DSP:** Pure Data / PlugData

## License
Released under the [GNU General Public License v3.0](LICENSE)[cite: 8].