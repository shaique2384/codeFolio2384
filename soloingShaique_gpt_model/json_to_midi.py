import argparse
import json
from music21 import instrument, metadata, midi, note, stream, tempo

def unquantized_json_to_midi(in_json, out_mid, default_frame_beats=0.125):
    with open(in_json, "r", encoding="utf-8") as f:
        payload = json.load(f)

    bpm = float(payload.get("bpm", 120.0))
    frames = payload.get("frames", [])

    part = stream.Part()
    part.insert(0.0, tempo.MetronomeMark(number=bpm))
    part.insert(0.0, instrument.ElectricGuitar())

    active_pitch = None
    active_vel = 80
    active_start = 0.0
    last_end = 0.0

    for idx, fr in enumerate(frames):
        pitch = fr.get("midi_note")
        vel = int(max(1, min(127, fr.get("amp_128") or 80)))
        beat = float(fr.get("humanized_beat_120bpm", fr.get("beat_120bpm", idx * default_frame_beats)))

        if idx + 1 < len(frames):
            next_beat = float(
                frames[idx + 1].get(
                    "humanized_beat_120bpm",
                    frames[idx + 1].get("beat_120bpm", beat + default_frame_beats),
                )
            )
            dur = max(0.03125, next_beat - beat)
        else:
            dur = default_frame_beats

        if pitch is None:
            if active_pitch is not None:
                n = note.Note(active_pitch)
                n.volume.velocity = active_vel
                n.quarterLength = max(0.03125, last_end - active_start)
                part.insert(max(0.0, active_start), n)
                active_pitch = None
        else:
            pitch = int(pitch)
            if active_pitch is None:
                active_pitch = pitch
                active_vel = vel
                active_start = beat
                last_end = beat + dur
            elif pitch == active_pitch:
                last_end = beat + dur
            else:
                n = note.Note(active_pitch)
                n.volume.velocity = active_vel
                n.quarterLength = max(0.03125, last_end - active_start)
                part.insert(max(0.0, active_start), n)
                active_pitch = pitch
                active_vel = vel
                active_start = beat
                last_end = beat + dur

    if active_pitch is not None:
        n = note.Note(active_pitch)
        n.volume.velocity = active_vel
        n.quarterLength = max(0.03125, last_end - active_start)
        part.insert(max(0.0, active_start), n)

    score = stream.Score()
    score.insert(0, metadata.Metadata(title="Unquantized Solo Output"))
    score.insert(0, part)
    mf = midi.translate.streamToMidiFile(score)
    mf.open(out_mid, "wb")
    mf.write()
    mf.close()
    print(f"Wrote MIDI -> {out_mid} ({len(part.notes)} notes @ {bpm} BPM)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-in_json", type=str, default="unquantized_val_out.json")
    parser.add_argument("-out_mid", type=str, default="unquantized_val_out.mid")
    args = parser.parse_args()
    unquantized_json_to_midi(args.in_json, args.out_mid)
