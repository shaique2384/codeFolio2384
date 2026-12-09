"""Sync a manually edited or quantized MIDI file back into a frame-level JSON
(such as val.json / val_raw.json) while preserving metadata, enforcing a
clean rest tail, and protecting raw backups.

Uses `mido` directly to parse delta ticks into beats so `music21` cannot
collapse or shift offsets on long MIDI files.
"""

import argparse
import bisect
import copy
import json
import os
import shutil
from mido import MidiFile

EPS = 1e-5
DEFAULT_STEP_BEATS = 0.125       # 32nd-note grid at 120 BPM in 4/4
DEFAULT_TAIL_REST_FRAMES = 32    # Trailing silence frames for clean exporter framing


def extract_notes_beats(midi_path):
    """Parse a MIDI file with mido and return sorted `(start_beat, end_beat, midi_note, vel)`."""
    mid = MidiFile(midi_path)
    tpb = max(1, int(mid.ticks_per_beat))
    notes = []

    for track in mid.tracks:
        cur_tick = 0
        active = {}

        for msg in track:
            cur_tick += int(msg.time)

            if msg.type == "note_on" and msg.velocity > 0:
                active.setdefault(int(msg.note), []).append((cur_tick, int(msg.velocity)))
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                note_num = int(msg.note)
                stack = active.get(note_num)
                if stack:
                    start_tick, vel = stack.pop(0)
                    if not stack:
                        del active[note_num]
                    end_tick = max(start_tick + 1, cur_tick)
                    notes.append((start_tick / tpb, end_tick / tpb, note_num, vel))

        for note_num, stack in active.items():
            for start_tick, vel in stack:
                end_tick = max(start_tick + 1, cur_tick)
                notes.append((start_tick / tpb, end_tick / tpb, note_num, vel))

    notes.sort(key=lambda item: (item[0], item[1], item[2]))
    return notes


def _protect_raw_backup(base_json, out_json, allow_raw_output=False):
    """Prevent overwriting raw JSON inputs and keep an immutable .bak copy."""
    base_abs = os.path.abspath(base_json)
    out_abs = os.path.abspath(out_json)

    if out_json.endswith("_raw.json") and not allow_raw_output:
        raise ValueError(
            f"Refusing to overwrite raw backup '{out_json}'. "
            "Write to a synced file (e.g., val.json) or pass --allow-raw-output."
        )

    if base_json.endswith("_raw.json") and os.path.exists(base_abs):
        bak_path = f"{base_abs}.bak"
        if not os.path.exists(bak_path):
            shutil.copy2(base_abs, bak_path)
            print(f"Created immutable backup -> {bak_path}")

    if out_abs == base_abs and base_json.endswith("_raw.json") and not allow_raw_output:
        raise ValueError(f"Output path '{out_json}' matches raw input '{base_json}'.")


def val_midi_to_json(
    base_json="val.json",
    edited_midi="val_cleaned.midi",
    out_json="val_cleaned.json",
    step_beats=DEFAULT_STEP_BEATS,
    gap_mode="rest",
    tail_rest_frames=DEFAULT_TAIL_REST_FRAMES,
    allow_raw_output=False,
):
    """Map note spans from `edited_midi` onto `base_json` frames and save `out_json`."""
    if step_beats <= 0:
        raise ValueError(f"step_beats must be > 0, got {step_beats}")
    if gap_mode not in {"rest", "preserve", "hold"}:
        raise ValueError(f"Unsupported gap_mode: {gap_mode}")
    if tail_rest_frames < 0:
        raise ValueError(f"tail_rest_frames must be >= 0, got {tail_rest_frames}")

    _protect_raw_backup(base_json, out_json, allow_raw_output=allow_raw_output)

    with open(base_json, "r", encoding="utf-8") as f:
        data = copy.deepcopy(json.load(f))

    notes = extract_notes_beats(edited_midi)
    frames = data.get("frames", [])
    starts = [n[0] for n in notes]

    active_frames = 0
    changed_pitches = 0
    last_matched = None

    for idx, fr in enumerate(frames):
        beat = float(fr.get("beat_120bpm", idx * step_beats))
        right_idx = bisect.bisect_right(starts, beat + EPS)

        matched = None
        for i in range(right_idx - 1, -1, -1):
            start_b, end_b, pitch, vel = notes[i]
            if (start_b - EPS) <= beat < (end_b - EPS):
                matched = (pitch, vel)
                break

        old_pitch = fr.get("midi_note")
        old_amp = int(fr.get("amp_128") or 0)

        if matched is not None:
            new_pitch, new_vel = matched
            last_matched = matched
            if old_pitch != new_pitch or old_amp != new_vel:
                changed_pitches += 1
            fr["midi_note"] = new_pitch
            fr["amp_128"] = new_vel
            active_frames += 1
        elif gap_mode == "hold" and last_matched is not None:
            new_pitch, new_vel = last_matched
            if old_pitch != new_pitch or old_amp != new_vel:
                changed_pitches += 1
            fr["midi_note"] = new_pitch
            fr["amp_128"] = new_vel
            active_frames += 1
        elif gap_mode == "preserve":
            if old_pitch is not None and old_amp > 0:
                active_frames += 1
        else:  # "rest"
            if old_pitch is not None or old_amp != 0:
                changed_pitches += 1
            fr["midi_note"] = None
            fr["amp_128"] = 0

    if tail_rest_frames > 0 and frames:
        tail_start = max(0, len(frames) - tail_rest_frames)
        for idx in range(tail_start, len(frames)):
            fr = frames[idx]
            if fr.get("midi_note") is not None:
                active_frames -= 1
            if fr.get("midi_note") is not None or int(fr.get("amp_128") or 0) != 0:
                changed_pitches += 1
            fr["midi_note"] = None
            fr["amp_128"] = 0

    if frames and (active_frames / len(frames)) < 0.05:
        midi_end = max((n[1] for n in notes), default=0.0)
        json_end = max(
            (float(fr.get("beat_120bpm", i * step_beats)) for i, fr in enumerate(frames)),
            default=0.0,
        )
        print(
            f"WARNING: Low active coverage ({active_frames}/{len(frames)} frames). "
            f"MIDI ends ~{midi_end:.2f} beats vs JSON ~{json_end:.2f} beats."
        )

    out_dir = os.path.dirname(out_json)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print(
        f"Synced {len(notes)} MIDI notes into {len(frames)} frames "
        f"({active_frames} active, {changed_pitches} pitch/amp updates, "
        f"mode={gap_mode}, tail_rest_frames={tail_rest_frames}) -> {out_json}"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Sync manually edited MIDI back into frame-level JSON while keeping metadata intact."
    )
    p.add_argument("--base-json", default="val.json", help="Original frame JSON path")
    p.add_argument("--in-midi", default="val_cleaned.midi", help="Refined MIDI file path")
    p.add_argument("--out-json", default="val_cleaned.json", help="Output JSON file path")
    p.add_argument(
        "--step-beats",
        type=float,
        default=DEFAULT_STEP_BEATS,
        help="Fallback beat step when beat_120bpm is absent (default: 0.125)",
    )
    p.add_argument(
        "--gap-mode",
        choices=["rest", "preserve", "hold"],
        default="rest",
        help="How to handle frames outside MIDI note spans (default: rest)",
    )
    p.add_argument(
        "--tail-rest-frames",
        type=int,
        default=DEFAULT_TAIL_REST_FRAMES,
        help=f"Force the last N frames to rest (default: {DEFAULT_TAIL_REST_FRAMES})",
    )
    p.add_argument(
        "--allow-raw-output",
        action="store_true",
        help="Allow writing to a *_raw.json output path (not recommended)",
    )
    args = p.parse_args()
    val_midi_to_json(
        base_json=args.base_json,
        edited_midi=args.in_midi,
        out_json=args.out_json,
        step_beats=args.step_beats,
        gap_mode=args.gap_mode,
        tail_rest_frames=args.tail_rest_frames,
        allow_raw_output=args.allow_raw_output,
    )

# !python val_midi_to_json.py --base-json val_raw.json --in-midi val.midi --out-json val.json --gap-mode rest
'''
!python -c '
import json
with open("val.json", encoding="utf-8") as f:
    d = json.load(f)
frames = d["frames"]
active = [fr for fr in frames if fr.get("midi_note") is not None]
bad_midi = [fr["midi_note"] for fr in active if not (0 <= fr["midi_note"] <= 127)]
bad_amp = [fr["amp_128"] for fr in active if int(fr.get("amp_128") or 0) <= 0]
tail_null = sum(1 for fr in frames[-32:] if fr.get("midi_note") is None and int(fr.get("amp_128") or 0) == 0)
print(f"frames={len(frames)} active={len(active)} bad_midi={len(bad_midi)} bad_amp={len(bad_amp)} tail32_rest={tail_null}/32")
'
'''
