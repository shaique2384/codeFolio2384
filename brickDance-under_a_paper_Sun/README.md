# `brickDance-under_a_paper_Sun` — Sonic-to-Spatial Parametric Architecture Pipeline

**Author:** Md. Shaique Ali (`shaique2384`)  
**Context:** Computational Design & Audiovisual Systems Portfolio.

> **Blender Scene Binaries, Render Video & Full Pipeline Archive (Google Drive)**  
> Because large `.blend` scene files (`brickDance.blend`, `brickDance.blend1`) and rendered video outputs (`brickDance-under_a_paper_Sun.mp4`, ~80.7 MiB) exceed lightweight Git repository limits, all scripts, diagrams, scene binaries, and media are hosted in the shared Google Drive folder:  
> **[Download Artifacts from Google Drive](https://drive.google.com/drive/folders/1hiSFdRP_ZRSPaefxMr3zCnd-IpLD869F?usp=drive_link)**

---

## Conceptual & Artistic Framing

`brickDance` investigates how temporal musical structure can directly govern tectonic, architectural form. Bridging my background in architectural design (B.Arch., BUET) and jazz-fusion music performance/composition (M.Mus., LACM), the system translates continuous stereo-array acoustic energy from **Pure Data** into frame-accurate structural deformations across a parametric masonry wall in **Rhino/Grasshopper** and **Blender**. Rather than treating visualization as post-hoc accompaniment, `brickDance` establishes a deterministic cross-domain translation pipeline where sonic tension, amplitude envelopes, and polyrhythmic phrasing articulate spatial geometry over time.

## System Architecture

```
Pure Data (Stereo Array DSP)
└── 01_pd_stereo_array_sender.pd
▼
Python Serialization & IPC Bridge
└── 02_pd_to_json_bridge.py
▼
Rhino / Grasshopper Parametric Engine
├─ 03a_gh_pd_to_py_receiver.py   (Stream ingestion & state parsing)
├─ 03b_gh_json_to_geometry.py    (JSON-to-masonry displacement mapping)
├─ 03c_gh_wine_obj_exporter.py   (Cross-platform Linux/Wine .obj frame export)
└─ 04_brickDance_parametric_wall.gh
▼
Blender Cycles / Depsgraph Render Pipeline
├─ 05_blender_frame_updater.py   (Dynamic mesh hot-swapping & material preservation)
└─ brickDance.blender.py         (Companion Blender scene/automation script)
```

## Portfolio Artifacts

| Module | File | Technical & Artistic Role |
| :--- | :--- | :--- |
| **01. Acoustic Signal Source** | `01_pd_stereo_array_sender.pd` | Extracts and routes stereo-array amplitude and spectral control signals in Pure Data as the primary generative driver. |
| **02. Cross-Domain Bridge** | `02_pd_to_json_bridge.py` | Captures real-time Pure Data streams and serializes structured, frame-indexed JSON state payloads for CAD ingestion. |
| **03a. CAD Stream Receiver** | `03a_gh_pd_to_py_receiver.py` | Parses incoming JSON state frames inside Grasshopper’s Python runtime while decoupling audio clock rate from geometry evaluation. |
| **03b. Parametric Mapping** | `03b_gh_json_to_geometry.py` | Translates normalized sonic parameters into structural displacement fields across individual masonry units. |
| **03c. Cross-Platform Exporter** | `03c_gh_wine_obj_exporter.py` | Implements a Linux/Wine-compatible `.obj` sequence exporter (`frame_XXXX.obj`), resolving Windows/POSIX path translation for headless batch geometry generation. |
| **04. Tectonic Definition** | `04_brickDance_parametric_wall.gh` | Encapsulates the parametric brick bond logic, structural constraints, and responsive surface articulation in Grasshopper. |
| **05. Render Pipeline Handler** | `05_blender_frame_updater.py` | Hooks into Blender’s `frame_change_pre`, `render_init`, and `render_pre` callbacks to hot-swap imported `.obj` meshes onto `wall_frame_0001`, preserving Cycles shaders (`BrickWall_Mat`) and purging orphan datablocks across multi-thousand-frame renders. |
| **06. Blender Automation** | `brickDance.blender.py` | Companion Blender Python script supporting scene setup and pipeline integration. |
| **07. Architecture Diagram** | `brickDance_gh_architecture.png` | Visual overview of the Grasshopper definition and pipeline topology. |
| **08. Render Showcase** | `brickDance-under_a_paper_Sun.mp4` | Rendered animation output demonstrating the sonic-to-spatial masonry wall deformation. |

## Engineering Highlights

- **Deterministic Cross-Environment Interoperability:** Connects open-source Linux audio DSP (Pure Data) and Cycles GPU rendering (Blender) with Windows-hosted CAD tooling (Rhino/Grasshopper under Wine) through schema-validated JSON and sequential `.obj` interchange.
- **Memory-Safe Frame Hot-Swapping:** `05_blender_frame_updater.py` tags loaded mesh datablocks (`gh_frame_tag`) and purges unreferenced meshes on each frame transition, preventing memory accumulation across long sequences (7,000+ frames).
- **Material & Look-Dev Decoupling:** Procedural and image-based shader networks (`BrickWall_Mat`) remain preserved independently of incoming geometry updates, allowing lighting and botanical scatter environments to evolve separately from the parametric wall solver.

## Reproducibility & Execution

1. **Signal & Bridge Initialization:** Launch `01_pd_stereo_array_sender.pd` in Pure Data alongside `02_pd_to_json_bridge.py` to generate time-indexed control states.
2. **Geometry Sequence Generation:** Open `04_brickDance_parametric_wall.gh` in Rhino/Grasshopper (`03a`–`03c` embedded) to evaluate tectonic transformations and export sequential `.obj` meshes.
3. **Scene Assembly & Rendering:** Download `brickDance.blend` from the [Google Drive folder](https://drive.google.com/drive/folders/1hiSFdRP_ZRSPaefxMr3zCnd-IpLD869F?usp=drive_link), register `05_blender_frame_updater.py` (`Alt+P` in the Scripting workspace), and scrub the timeline or execute an animation render (`Ctrl+F12`). *(High-volume `.blend` scene binaries and rendered frame sequences are excluded from Git version control via `.gitignore`.)*

---

## Hosted Google Drive Artifacts

All files are available in the **[Google Drive Archive](https://drive.google.com/drive/folders/1hiSFdRP_ZRSPaefxMr3zCnd-IpLD869F?usp=drive_link)**:

- **Blender Scene Files:**
  ```
  brickDance.blend,
  brickDance.blend1
  ```
- **Media & Diagrams:**
  ```
  brickDance-under_a_paper_Sun.mp4,
  brickDance_gh_architecture.png
  ```
- **Pipeline Scripts & Definitions:**
  ```
  01_pd_stereo_array_sender.pd,
  02_pd_to_json_bridge.py,
  03a_gh_pd_to_py_receiver.py,
  03b_gh_json_to_geometry.py,
  03c_gh_wine_obj_exporter.py,
  04_brickDance_parametric_wall.gh,
  05_blender_frame_updater.py,
  brickDance.blender.py
  ```