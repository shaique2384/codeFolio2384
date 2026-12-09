import argparse
import json
import os

BPM = 120.0
BEATS_PER_MEASURE = 4
SOLO_MEASURES = 8
ANALYSIS_MEASURES = 6
BUFFER_MEASURES = 2
PLAYBACK_MEASURES = 8
FULL_TRADE_CYCLE_MEASURES = SOLO_MEASURES + ANALYSIS_MEASURES + PLAYBACK_MEASURES


def _vel_bucket_token(amp_128):
    v = int(max(0, min(124, (int(amp_128 or 0) // 4) * 4)))
    return f"VEL_{v}"


def _offset_bucket_token(q_beat, raw_beat, subdivisions=8):
    step_beats = 1.0 / max(1, int(subdivisions))
    rel_steps = int(round((float(raw_beat or 0.0) - float(q_beat or 0.0)) / step_beats))
    clamped = max(-16, min(16, rel_steps)) + 16
    return f"OFF_{clamped}"


def _structural_marker_for_frame(i, q_beat, prev_measure_idx):
    measure_idx = int(max(0.0, q_beat) // BEATS_PER_MEASURE)
    beat_in_bar = float(max(0.0, q_beat) % BEATS_PER_MEASURE)
    bar_in_cycle = measure_idx % FULL_TRADE_CYCLE_MEASURES

    if i == 0:
        return "KEY_C"
    if measure_idx != prev_measure_idx:
        if bar_in_cycle == 0 and beat_in_bar < 0.05:
            return "SOLO_8M_START"
        if bar_in_cycle == SOLO_MEASURES and beat_in_bar < 0.05:
            return "ANALYSIS_6M_START"
        if bar_in_cycle == (SOLO_MEASURES + ANALYSIS_MEASURES - BUFFER_MEASURES) and beat_in_bar < 0.05:
            return "BUF_2M_START"
        if bar_in_cycle == (SOLO_MEASURES + ANALYSIS_MEASURES) and beat_in_bar < 0.05:
            return "PLAYBACK_8M_START"
        return "BAR_START"
    return None


def frames_to_paired_token_lists(q_frames, unq_frames, subdivisions=8):
    n_pairs = min(len(q_frames), len(unq_frames))
    x_toks = []
    y_toks = []
    prev_measure_idx = -1

    for i in range(n_pairs):
        qf = q_frames[i]
        uf = unq_frames[i]

        q_beat = float(qf.get("beat_120bpm", 0.0))
        u_raw_beat = float(uf.get("raw_beat_120bpm", uf.get("beat_120bpm", q_beat)))
        measure_idx = int(max(0.0, q_beat) // BEATS_PER_MEASURE)

        marker = _structural_marker_for_frame(i, q_beat, prev_measure_idx)
        prev_measure_idx = measure_idx
        if marker is not None:
            x_toks.append(marker)
            y_toks.append(marker)

        q_note = qf.get("midi_note")
        q_pitch_tok = f"PITCH_{int(q_note)}" if q_note is not None else "PITCH_SILENCE"
        q_vel_tok = _vel_bucket_token(qf.get("amp_128", 0))

        u_note = uf.get("midi_note")
        u_pitch_tok = f"PITCH_{int(u_note)}" if u_note is not None else "PITCH_SILENCE"
        u_vel_tok = _vel_bucket_token(uf.get("amp_128", 0))
        u_off_tok = _offset_bucket_token(q_beat, u_raw_beat, subdivisions=subdivisions)

        x_toks.extend([q_pitch_tok, q_vel_tok, "<PAD>"])
        y_toks.extend([u_pitch_tok, u_vel_tok, u_off_tok])

    return x_toks, y_toks


def _write_tokens(out_path, toks):
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(" ".join(toks) + "\n")


def export_split(q_json_path, unq_json_path, x_out_path, y_out_path):
    with open(q_json_path, "r", encoding="utf-8") as fq:
        q_payload = json.load(fq)
    with open(unq_json_path, "r", encoding="utf-8") as fu:
        u_payload = json.load(fu)

    q_frames = q_payload["frames"] if isinstance(q_payload, dict) else q_payload
    u_frames = u_payload["frames"] if isinstance(u_payload, dict) else u_payload
    subdiv = (q_payload.get("quantize_subdivisions") if isinstance(q_payload, dict) else None) or 8

    x_toks, y_toks = frames_to_paired_token_lists(q_frames, u_frames, subdivisions=subdiv)
    _write_tokens(x_out_path, x_toks)
    _write_tokens(y_out_path, y_toks)
    print(
        f"Exported {min(len(q_frames), len(u_frames))} paired frames -> "
        f"{y_out_path} ({len(y_toks)} tokens) & {x_out_path} ({len(x_toks)} tokens)"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Export paired quantized X and unquantized Y token .txt files"
    )
    parser.add_argument("-train_q_json", type=str, default="train.json")
    parser.add_argument("-val_q_json", type=str, default="val.json")
    parser.add_argument("-train_unq_json", type=str, default="unquantized_train.json")
    parser.add_argument("-val_unq_json", type=str, default="unquantized_val.json")
    parser.add_argument("-train_unq_out", type=str, default="unquantized_train_token.txt")
    parser.add_argument("-val_unq_out", type=str, default="unquantized_val_token.txt")
    parser.add_argument("-train_q_out", type=str, default="quantized_train_x_token.txt")
    parser.add_argument("-val_q_out", type=str, default="quantized_val_x_token.txt")
    args, _ = parser.parse_known_args()

    export_split(args.train_q_json, args.train_unq_json, args.train_q_out, args.train_unq_out)
    export_split(args.val_q_json, args.val_unq_json, args.val_q_out, args.val_unq_out)


if __name__ == "__main__":
    main()