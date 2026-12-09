"""Export frame JSON files (train.json / val.json) to space-separated .txt tokens matching sdpa_dur_v2."""

import argparse
import json
import os
import sys


def frames_to_token_list(frames, key_per_cycle=True):
    """Converts frame dicts into structured tokens matching sdpa_dur_v2."""
    toks = []
    prev_measure = None
    prev_phase = None
    in_bar = False
    rest_count = 0
    active_note = None  # (midi_note, vel_bucket, dur_count)
    emitted_key = False

    def flush_rests():
        nonlocal rest_count
        while rest_count > 0:
            chunk = min(rest_count, 32)
            toks.append(f"REST_{chunk}")
            rest_count -= chunk

    def flush_note():
        nonlocal active_note
        if active_note is not None:
            pitch, vel, dur = active_note
            while dur > 0:
                chunk = min(dur, 32)
                toks.extend([f"PITCH_{pitch}", f"DUR_{chunk}", f"VEL_{vel}"])
                dur -= chunk
            active_note = None

    for fr in frames:
        m_idx = fr.get("measure_idx")
        phase = fr.get("trade_phase")

        if m_idx != prev_measure:
            flush_rests()
            flush_note()
            if in_bar:
                toks.append("BAR_END")
                in_bar = False

            if phase != prev_phase:
                if prev_phase == "HUMAN_SOLO_8M_COMPUTE_2M":
                    toks.extend(["BUF_2M_END", "SOLO_8M_END"])
                elif prev_phase == "MODEL_PLAYBACK_8M":
                    toks.append("PLAYBACK_8M_END")

                if phase == "HUMAN_SOLO_8M_ANALYZE_6M":
                    if key_per_cycle or not emitted_key:
                        toks.append("KEY_C")
                        emitted_key = True
                    toks.extend(["SOLO_8M_START", "ANALYSIS_6M_START"])
                elif phase == "HUMAN_SOLO_8M_COMPUTE_2M":
                    toks.extend(["ANALYSIS_6M_END", "BUF_2M_START"])
                elif phase == "MODEL_PLAYBACK_8M":
                    toks.append("PLAYBACK_8M_START")

            if not emitted_key and m_idx is not None:
                toks.append("KEY_C")
                emitted_key = True

            if m_idx is not None:
                toks.append("BAR_START")
                in_bar = True

        prev_measure = m_idx
        prev_phase = phase

        midi_note = fr.get("midi_note")
        amp_128 = int(fr.get("amp_128", 0) or 0)
        if midi_note is not None and amp_128 > 0:
            flush_rests()
            pitch = int(midi_note)
            vel_bucket = min(124, max(0, (amp_128 // 4) * 4))
            if active_note is not None and active_note[0] == pitch and active_note[1] == vel_bucket:
                active_note = (pitch, vel_bucket, active_note[2] + 1)
            else:
                flush_note()
                active_note = (pitch, vel_bucket, 1)
        else:
            flush_note()
            rest_count += 1

    flush_rests()
    flush_note()
    if in_bar:
        toks.append("BAR_END")
    return toks


def export_json_to_txt(json_path, txt_path, key_per_cycle=True):
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    frames = payload["frames"] if isinstance(payload, dict) else payload
    if not isinstance(frames, list):
        raise ValueError(f"Expected a list of frame dicts in '{json_path}'.")

    toks = frames_to_token_list(frames, key_per_cycle=key_per_cycle)
    out_dir = os.path.dirname(txt_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_path = f"{txt_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as out:
        out.write(" ".join(toks) + "\n")
    os.replace(tmp_path, txt_path)
    print(f"Exported {len(frames):,} frames -> {txt_path} ({len(toks):,} tokens)")


def main():
    parser = argparse.ArgumentParser(description="Export frame JSON files to space-separated .txt tokens")
    parser.add_argument("-train_json", type=str, default="train.json")
    parser.add_argument("-val_json", type=str, default="val.json")
    parser.add_argument("-train_out", type=str, default="train_tokens.txt")
    parser.add_argument("-val_out", type=str, default="val_tokens.txt")
    parser.add_argument("--no-key-per-cycle", action="store_true", help="Emit KEY_C only once at the start")
    args, _ = parser.parse_known_args()

    key_per_cycle = not args.no_key_per_cycle
    exported_any = False

    for json_path, out_path in [(args.train_json, args.train_out), (args.val_json, args.val_out)]:
        if not json_path:
            continue
        if os.path.exists(json_path):
            export_json_to_txt(json_path, out_path, key_per_cycle=key_per_cycle)
            exported_any = True
        else:
            print(f"Warning: '{json_path}' not found; skipped.")

    if not exported_any:
        print("Error: No input JSON files were found to export.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

# !python export_melody_generator_tokens.py -train_json train.json -val_json val.json
