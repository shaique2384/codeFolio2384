"""
Reconcile manually refined MIDI (`val_cleaned.midi`) back onto a frame-level
JSON timeline (`val.json`) while preserving all non-note metadata and frame
annotations (`val_cleaned.json`).

Why this round-trip exists:
Pitch-tracked frame streams (`val.json`) can be converted to MIDI (`val.midi`)
for visual inspection and manual cleanup in a DAW piano roll (e.g., REAPER),
then projected back onto the original frame grid so downstream models and
music21 analyses receive curated pitch/velocity values alongside intact
timing and structural fields.
"""

import argparse
import bisect
import copy
import json
from music21 import converter, pitch as m21_pitch

EPS = 1e-5


def extract_notes_beats(midi_path):
    """Parse a MIDI file with music21 and return sorted `(start_beat, end_beat, midi_note, vel)`."""
    score = converter.parse(midi_path)
    notes = []

    for elem in score.recurse().notes:
        vel = int(max(1, min(127, getattr(elem.volume, "velocity", None) or 80)))
        start_b = float(elem.offset)
        end_b = start_b + max(0.0, float(elem.quarterLength))

        if elem.isChord:
            for p in elem.pitches:
                notes.append((start_b, end_b, int(p.midi), vel))
        else:
            p_obj = elem.pitch if hasattr(elem, "pitch") else m21_pitch.Pitch(elem.midi)
            notes.append((start_b, end_b, int(p_obj.midi), vel))

    notes.sort(key=lambda item: (item[0], item[1], item[2]))
    return notes


def val_midi_to_json(
    base_json="val.json",
    edited_midi="val_cleaned.midi",
    out_json="val_cleaned.json",
):
    """Map note spans from `edited_midi` onto `base_json` frames and save `out_json`."""
    with open(base_json, "r", encoding="utf-8") as f:
        data = copy.deepcopy(json.load(f))

    notes = extract_notes_beats(edited_midi)
    frames = data.get("frames", [])
    starts = [n[0] for n in notes]

    active_frames = 0
    changed_pitches = 0

    for idx, fr in enumerate(frames):
        beat = float(fr.get("beat_120bpm", idx * 0.125))
        right_idx = bisect.bisect_right(starts, beat + EPS)

        matched = None
        for i in range(right_idx - 1, -1, -1):
            start_b, end_b, pitch, vel = notes[i]
            if (start_b - EPS) <= beat < (end_b - EPS):
                matched = (pitch, vel)
                break

        old_pitch = fr.get("midi_note")
        if matched is not None:
            new_pitch, new_vel = matched
            if old_pitch != new_pitch:
                changed_pitches += 1
            fr["midi_note"] = new_pitch
            fr["amp_128"] = new_vel
            active_frames += 1
        else:
            if old_pitch is not None:
                changed_pitches += 1
            fr["midi_note"] = None
            fr["amp_128"] = 0

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print(
        f"Synced {len(notes)} MIDI notes into {len(frames)} frames "
        f"({active_frames} active, {changed_pitches} pitch updates) -> {out_json}"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Sync manually edited MIDI back into frame-level JSON while keeping metadata intact."
    )
    p.add_argument("--base-json", default="val.json", help="Original frame JSON path")
    p.add_argument("--in-midi", default="val_cleaned.midi", help="Refined MIDI file path")
    p.add_argument("--out-json", default="val_cleaned.json", help="Output JSON file path")
    args = p.parse_args()
    val_midi_to_json(args.base_json, args.in_midi, args.out_json)

# !python val_midi_to_json.py --base-json val.json --in-midi val_cleaned.midi --out-json val_cleaned.json
