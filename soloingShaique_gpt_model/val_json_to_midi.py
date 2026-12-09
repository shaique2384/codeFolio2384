"""Convert quantized frame-level pitch/amplitude JSON (e.g., val.json / val_raw.json)
into a 32nd-note-quantized MIDI file while collapsing consecutive identical notes
into one note event and consecutive rests into one rest event.

Musical & physical constraints enforced:
1. 32nd-note grid quantization: snaps `beat_120bpm` to 0.125-beat steps
   (8 steps/beat, 32 steps/bar at 120 BPM in 4/4).
2. Event collapsing: checks the previous event so consecutive rests merge into
   one rest event (added duration) and consecutive same-pitch notes merge into
   one sustained note event (added duration).
3. Diatonic pitch-class filter (C major), guitar range (MIDI 40..88), and
   <=11-semitone leap guardrail.
"""

import argparse
import json
from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo
from music21 import pitch as m21_pitch, scale as m21_scale

MIN_GUITAR_MIDI = 40          # E2 (low E open string)
MAX_GUITAR_MIDI = 88          # E6 (24th fret on high E string)
MAX_LEAP_SEMITONES = 11       # Strict cap: no melodic leap > 11 semitones
SUBDIVISIONS_PER_BEAT = 8     # 32nd notes in 4/4 time (0.125 beats/step)
STEP_BEATS = 1.0 / SUBDIVISIONS_PER_BEAT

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

    lo = max(min_midi, anchor_midi - max_semitones)
    hi = min(max_midi, anchor_midi + max_semitones)
    in_window = [
        n for n in range(lo, hi + 1) if m21_pitch.Pitch(midi=n).pitchClass in C_MAJOR_PCS
    ]
    if in_window:
        return min(in_window, key=lambda n: (abs(n - folded), abs(n - anchor_midi), n))

    return max(lo, min(hi, folded))


def _append_or_merge_event(events, ev):
    """Append `ev` or merge it into `events[-1]` if consecutive RESTs or same NOTE."""
    kind = ev[0]
    if not events:
        events.append(list(ev))
        return

    prev = events[-1]
    prev_kind = prev[0]

    if kind == "REST" and prev_kind == "REST":
        # Merge consecutive rests into one rest event with combined span
        prev[1] = min(prev[1], ev[1])
        prev[2] = max(prev[2], ev[2])
        return

    if kind == "NOTE" and prev_kind == "NOTE" and prev[3] == ev[3]:
        # Merge consecutive identical notes into one sustained note event
        prev[1] = min(prev[1], ev[1])
        prev[2] = max(prev[2], ev[2])
        prev[4] = max(prev[4], ev[4])
        return

    events.append(list(ev))


def extract_merged_events(frames, step_ticks):
    """Return collapsed `NOTE` and `REST` events on a 32nd-note tick grid.

    Each event is `[kind, start_tick, end_tick, pitch_or_none, vel]`,
    where `kind` is `"NOTE"` or `"REST"`.
    """
    events = []
    prev_pitch = None
    cursor_tick = 0

    for idx, fr in enumerate(frames):
        beat = float(fr.get("beat_120bpm", idx * STEP_BEATS))
        step_idx = max(0, int(round(beat * SUBDIVISIONS_PER_BEAT)))
        start_tick = step_idx * step_ticks
        end_tick = start_tick + step_ticks

        if start_tick > cursor_tick:
            _append_or_merge_event(events, ("REST", cursor_tick, start_tick, None, 0))

        pitch = fr.get("midi_note")
        amp_val = fr.get("amp_128")
        amp_int = int(amp_val) if amp_val is not None else 80
        is_sounding = pitch is not None and amp_int > 0

        if not is_sounding:
            _append_or_merge_event(events, ("REST", start_tick, end_tick, None, 0))
        else:
            p = _snap_to_c_scale_in_range(int(pitch))
            if prev_pitch is not None and abs(p - prev_pitch) > MAX_LEAP_SEMITONES:
                p = _fold_into_max_interval(p, prev_pitch)
            vel = int(max(1, min(127, amp_int)))
            _append_or_merge_event(events, ("NOTE", start_tick, end_tick, p, vel))
            prev_pitch = p

        cursor_tick = max(cursor_tick, end_tick)

    # Final safety pass in case leap folding unified two adjacent notes
    collapsed = []
    for ev in events:
        _append_or_merge_event(collapsed, ev)
    return [tuple(ev) for ev in collapsed]


def val_json_to_midi(in_json="val.json", out_midi="val.midi", ticks_per_beat=480):
    """Read `in_json` frames, collapse notes/rests, and write MIDI to `out_midi`."""
    if ticks_per_beat % SUBDIVISIONS_PER_BEAT != 0:
        raise ValueError(
            f"ticks_per_beat ({ticks_per_beat}) must be divisible by {SUBDIVISIONS_PER_BEAT}."
        )
    step_ticks = ticks_per_beat // SUBDIVISIONS_PER_BEAT  # 60 ticks at 480 TPB

    with open(in_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    bpm = float(data.get("bpm", 120.0) or 120.0)
    frames = data.get("frames", [])

    events = extract_merged_events(frames, step_ticks=step_ticks)
    note_events = [e for e in events if e[0] == "NOTE"]
    rest_events = [e for e in events if e[0] == "REST"]

    mid = MidiFile(ticks_per_beat=ticks_per_beat)
    tempo_track = MidiTrack()
    note_track = MidiTrack()
    mid.tracks.extend([tempo_track, note_track])

    tempo_track.append(MetaMessage("set_tempo", tempo=bpm2tempo(bpm), time=0))
    note_track.append(Message("program_change", program=0, time=0))

    midi_msgs = []
    for _, on_t, off_t, pitch, vel in note_events:
        if off_t > on_t:
            midi_msgs.append((on_t, 1, "note_on", pitch, vel))
            midi_msgs.append((off_t, 0, "note_off", pitch, 0))
    midi_msgs.sort(key=lambda m: (m[0], m[1]))

    cur_tick = 0
    for tick, _, mtype, pitch, vel in midi_msgs:
        note_track.append(
            Message(mtype, note=pitch, velocity=vel, time=max(0, tick - cur_tick))
        )
        cur_tick = tick

    mid.save(out_midi)
    print(
        f"Wrote {len(note_events)} merged notes & {len(rest_events)} merged rests "
        f"@ {bpm} BPM (32nd grid) -> {out_midi}"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Convert pitch-tracked JSON frames to a 32nd-note MIDI file with merged notes/rests."
    )
    p.add_argument("--in-json", default="val.json", help="Input JSON path")
    p.add_argument("--out-midi", default="val.midi", help="Output MIDI path")
    args = p.parse_args()
    val_json_to_midi(args.in_json, args.out_midi)

# !python val_json_to_midi.py --in-json val_raw.json --out-midi val.midi
