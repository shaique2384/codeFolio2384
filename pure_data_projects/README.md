# `pure_data_projects`

Real-time audio synthesis, polymetric sequencing, spatial effects, and audio-reactive `Gem` 3D graphics patches built in **Pure Data** and **PlugData** by **Md Shaique Ali**.

## Patches & Companion Documentation

### `pantheon57` — Generative Polymeter & Dual-Cycle Synthesis
- **`pantheon57.pd`** — Modular Pure Data / PlugData patch built around polymetric counter-cycles (`% 5` and `% 14`), dual-voice `[phasor~]` synthesis (`[* 1.005]` detuning), resonant `[vcf~]` / `[hip~]` / `[lop~]` filtering, and LFO-modulated stereo effects (`[chorus~]`, `[flanger~]`, `[plate.rev.m~]`).
- **`pantheon57.pdf`** — Technical documentation detailing the patch architecture, signal/control bus routing (`meterCycle`, `densityCycle`, `bassCycle`), and compositional scope.
- **`pantheon57.wav`** — Rendered stereo audio realization (also used as the audio source for `paperCaeneus.pd`).
- **`pantheon57.mp4`** — Video realization of the patch and audio output.

### `drumSoloKaspi` — Modular Hybrid Sequencer
- **`drumSoloKaspi.pd`** — Multi-voice generative sequencer and synthesis/effects environment inspired by Roni Kaspi, combining a 16-step modulo master clock (`% 16 + 1`), rhythmic gating/accumulation lanes, multi-meter harmonic/melodic generators (`4/4` bass, `7/8` melody, pads), and a feedback delay/reverb effects matrix.
- **`drumSoloKaspi.pdf`** — Technical documentation covering the patch's four subsystems, feedback attenuation safeguards, and DSP routing guidelines.
- **`drumSoloKaspi.mp4`** — Video realization of the sequencer and audio output.
- **Drum Sample Assets (25 `.wav` stems):**
  - Closed Hi-Hats: `CL_01_hi-hats_BANDLAB.wav` – `CL_05_hi-hats_BANDLAB.wav`
  - Open Hi-Hats: `O_01_hi-hats_BANDLAB.wav` – `O_05_hi-hats_BANDLAB.wav`
  - Kick: `kick_01_BANDLAB.wav` – `kick_05_BANDLAB.wav`
  - Snare: `snare_01_BANDLAB.wav` – `snare_05_BANDLAB.wav`
  - Toms: `toms_01_BANDLAB.wav` – `toms_05_BANDLAB.wav`

### `paperCaeneus` — Audio-Driven 3D Geometry, Gemini Twin Recursion & Spatial Delay (`Gem`)
- **`paperCaeneus.pd`** — Pure Data (`Gem`) audiovisual patch framed around Ovid's Caeneus, the Gemini twin threshold, and recursive *anima*/*animus* reflection. It routes stereo audio playback (`readsf~ 2` loading `pantheon57.wav`), `metro 120` buffer sampling (`tabwrite~` / `snapshot~`), and multi-tap `delay~` lines into two phase-shifted `gemhead` geometry chains (`draw line` wireframe vs. solid `cube` with `colorRGB`, `scaleXYZ`, and `rotateXYZ`) driven by the same music and clock.
- **`paperCaeneus.pdf`** — Technical documentation outlining the mythopoetic framing, audio/visual signal flow, control-rate scaling ranges, and `Gem` lifecycle safeguards.
- **`paperCaeneus.mp4`** — Video realization of the `Gem` audiovisual patch.

### Additional Patches & Media
- **`melody.pd`** — Object/patch used to generate melody for `drumSoloKaspi.pd`.
- **`soloingCorea.mp4`** — Video realization accompanying the `1.soloingCorea.py` algorithmic study. *(Note: This video file is physically located in the `pure_data_projects/` directory as it represents the acoustic output of the `music21` MIDI sequence routed directly through Pure Data).*

## Environment & Dependencies
- **Pure Data** (Vanilla / Purr Data) | **PlugData**
- **`Gem`** external library (required for responsive visual rendering in `paperCaeneus.pd`)

## License
Released under the [GNU General Public License v3.0](../LICENSE).