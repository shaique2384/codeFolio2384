import argparse
import json
import os


def frames_to_token_list(frames):
    toks = ["KEY_C"]
    prev_measure = None
    prev_phase = None
    in_bar = False

    for fr in frames:
        m_idx = fr.get("measure_idx")
        phase = fr.get("trade_phase")

        if m_idx != prev_measure:
            if in_bar:
                toks.append("BAR_END")
                in_bar = False

            if phase != prev_phase:
                if prev_phase == "HUMAN_SOLO_8M_COMPUTE_2M":
                    toks.extend(["BUF_2M_END", "SOLO_8M_END"])
                elif prev_phase == "MODEL_PLAYBACK_8M":
                    toks.append("PLAYBACK_8M_END")

                if phase == "HUMAN_SOLO_8M_ANALYZE_6M":
                    toks.extend(["SOLO_8M_START", "ANALYSIS_6M_START"])
                elif phase == "HUMAN_SOLO_8M_COMPUTE_2M":
                    toks.extend(["ANALYSIS_6M_END", "BUF_2M_START"])
                elif phase == "MODEL_PLAYBACK_8M":
                    toks.append("PLAYBACK_8M_START")

            if m_idx is not None:
                toks.append("BAR_START")
                in_bar = True

        prev_measure = m_idx
        prev_phase = phase

        midi_note = fr.get("midi_note")
        amp_128 = int(fr.get("amp_128", 0) or 0)
        if midi_note is not None and amp_128 > 0:
            vel_bucket = min(124, max(0, (amp_128 // 4) * 4))
            toks.extend([f"PITCH_{int(midi_note)}", f"VEL_{vel_bucket}"])
        else:
            toks.append("REST_1")

    if in_bar:
        toks.append("BAR_END")
    return toks


def export_json_to_txt(json_path, txt_path):
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    frames = payload["frames"] if isinstance(payload, dict) else payload
    toks = frames_to_token_list(frames)
    out_dir = os.path.dirname(txt_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(txt_path, "w", encoding="utf-8") as out:
        out.write(" ".join(toks) + "\n")
    print(f"Exported {len(frames)} frames -> {txt_path} ({len(toks)} tokens)")


def main():
    parser = argparse.ArgumentParser(description="Export frame JSON files to space-separated .txt tokens")
    parser.add_argument("-train_json", type=str, default="train.json")
    parser.add_argument("-val_json", type=str, default="val.json")
    parser.add_argument("-train_out", type=str, default="train_tokens.txt")
    parser.add_argument("-val_out", type=str, default="val_tokens.txt")
    args, _ = parser.parse_known_args()

    export_json_to_txt(args.train_json, args.train_out)
    export_json_to_txt(args.val_json, args.val_out)


if __name__ == "__main__":
    main()