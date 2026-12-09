"""
Convert quantized frame-level pitch/amplitude JSON (`val.json`) into a MIDI file
(`val.midi`) suitable for visual inspection and human-in-the-loop editing in a
DAW piano roll.

Musical & physical constraints enforced:
1. Diatonic pitch-class filter: snaps pitches to the C major scale.
2. Instrument range: bounds MIDI notes to standard 6-string guitar range
   (MIDI 40 = E2 to MIDI 88 = E6, matching a 24-fret Strandberg Boden NX 6).
3. Stepwise / sub-octave leap guardrail: folds any melodic interval exceeding
   11 semitones by octaves into a C-major pitch within 11 semitones of the
   preceding pitch so octave-tracking glitches cannot introduce large jumps.
4. Articulation merging: joins consecutive occurrences of the same MIDI pitch
   into a single sustained note until a different pitch (or rest) occurs.
"""

import argparse
import json
from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo
from music21 import pitch as m21_pitch, scale as m21_scale

MIN_GUITAR_MIDI = 40      # E2 (low E open string)
MAX_GUITAR_MIDI = 88      # E6 (24th fret on high E string)
MAX_LEAP_SEMITONES = 11   # Strict cap: no melodic leap > 11 semitones
C_MAJOR_SCALE = m21_scale.MajorScale("C")
C_MAJOR_PCS = {p.pitchClass for p in C_MAJOR_SCALE.getPitches("C1", "C8")}


def _snap_to_c_scale_in_range(
    midi_val, min_midi=MIN_GUITAR_MIDI, max_midi=MAX_GUITAR_MIDI
):
    """Snap `midi_val` to the nearest C-major pitch class inside `[min_midi, max_midi]`."""
    clamped = max(min_midi, min(max_midi, int(round(midi_val))))
    if m21_pitch.Pitch(midi=clamped).pitchClass in C_MAJOR_PCS:
        return clamped

    for offset in range(1, 12):
        candidates = []
        up = clamped + offset
        down = clamped - offset
        if up <= max_midi and m21_pitch.Pitch(midi=up).pitchClass in C_MAJOR_PCS:
            candidates.append(up)
        if down >= min_midi and m21_pitch.Pitch(midi=down).pitchClass in C_MAJOR_PCS:
            candidates.append(down)
        if candidates:
            return min(candidates, key=lambda n: (abs(n - clamped), n))

    return clamped


def _fold_into_max_interval(
    target_midi,
    anchor_midi,
    max_semitones=MAX_LEAP_SEMITONES,
    min_midi=MIN_GUITAR_MIDI,
    max_midi=MAX_GUITAR_MIDI,
):
    """Octave-fold `target_midi` so `|val - anchor_midi| <= max_semitones` in C major."""
    folded = int(target_midi)
    while folded - anchor_midi > max_semitones:
        folded -= 12
    while anchor_midi - folded > max_semitones:
        folded += 12

    snapped = _snap_to_c_scale_in_range(folded, min_midi=min_midi, max_midi=max_midi)
    if abs(snapped - anchor_midi) <= max_semitones:
        return snapped

    # Fallback: pick nearest C-major note in range within `max_semitones` of anchor
    lo = max(min_midi, anchor_midi - max_semitones)
    hi = min(max_midi, anchor_midi + max_semitones)
    in_window = [
        n for n in range(lo, hi + 1) if m21_pitch.Pitch(midi=n).pitchClass in C_MAJOR_PCS
    ]
    if in_window:
        return min(in_window, key=lambda n: (abs(n - folded), abs(n - anchor_midi), n))

    return max(lo, min(hi, folded))


def _sanitize_note_sequence(raw_notes):
    """Apply scale, range, <=11-semitone leap cap, and same-pitch merging rules."""
    if not raw_notes:
        return []

    sanitized = []
    prev_pitch = None

    for start_tick, end_tick, raw_pitch, vel in raw_notes:
        if end_tick <= start_tick:
            continue

        p = _snap_to_c_scale_in_range(raw_pitch)

        if prev_pitch is not None and abs(p - prev_pitch) > MAX_LEAP_SEMITONES:
            p = _fold_into_max_interval(
                p, prev_pitch, max_semitones=MAX_LEAP_SEMITONES
            )

        if sanitized and sanitized[-1][2] == p:
            prev_start, prev_end, prev_p, prev_vel = sanitized[-1]
            sanitized[-1] = (
                prev_start,
                max(prev_end, end_tick),
                prev_p,
                max(prev_vel, vel),
            )
        else:
            sanitized.append((start_tick, end_tick, p, vel))

        prev_pitch = p

    return sanitized


def val_json_to_midi(in_json="val.json", out_midi="val.midi", ticks_per_beat=480):
    """Read `in_json` frames and write a sanitized MIDI file to `out_midi`."""
    with open(in_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    bpm = float(data.get("bpm", 120.0) or 120.0)
    frames = data.get("frames", [])

    mid = MidiFile(ticks_per_beat=ticks_per_beat)
    tempo_track = MidiTrack()
    note_track = MidiTrack()
    mid.tracks.extend([tempo_track, note_track])

    tempo_track.append(MetaMessage("set_tempo", tempo=bpm2tempo(bpm), time=0))
    note_track.append(Message("program_change", program=0, time=0))

    raw_notes = []
    active = None  # (pitch, vel, start_tick)
    last_tick = 0

    for idx, fr in enumerate(frames):
        beat = float(fr.get("beat_120bpm", idx * 0.125))
        tick = max(0, int(round(beat * ticks_per_beat)))
        pitch = fr.get("midi_note")
        vel = int(max(1, min(127, fr.get("amp_128") or 80)))

        if pitch is None:
            if active is not None and tick > active[2]:
                raw_notes.append((active[2], tick, active[0], active[1]))
                active = None
        else:
            pitch = int(pitch)
            if active is None:
                active = (pitch, vel, tick)
            elif active[0] != pitch:
                if tick > active[2]:
                    raw_notes.append((active[2], tick, active[0], active[1]))
                active = (pitch, vel, tick)
            else:
                active = (active[0], max(active[1], vel), active[2])

        last_tick = max(last_tick, tick)

    if active is not None:
        end_tick = max(
            active[2] + ticks_per_beat // 8, last_tick + ticks_per_beat // 8
        )
        raw_notes.append((active[2], end_tick, active[0], active[1]))

    notes = _sanitize_note_sequence(raw_notes)

    events = []
    for on_t, off_t, pitch, vel in notes:
        events.append((on_t, 1, "note_on", pitch, vel))
        events.append((off_t, 0, "note_off", pitch, 0))
    events.sort(key=lambda e: (e[0], e[1]))

    cur_tick = 0
    for tick, _, mtype, pitch, vel in events:
        note_track.append(
            Message(mtype, note=pitch, velocity=vel, time=max(0, tick - cur_tick))
        )
        cur_tick = tick

    mid.save(out_midi)
    print(f"Wrote {len(notes)} notes @ {bpm} BPM -> {out_midi}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Convert pitch-tracked JSON frames to a sanitized MIDI file."
    )
    p.add_argument("--in-json", default="val.json", help="Input JSON path")
    p.add_argument("--out-midi", default="val.midi", help="Output MIDI path")
    args = p.parse_args()
    val_json_to_midi(args.in_json, args.out_midi)

# !python val_json_to_midi.py --in-json val.json --out-midi val.midi
