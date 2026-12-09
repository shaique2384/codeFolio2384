"""Watcher loop that turns Reaper trade triggers into v2 melody tokens and MIDI."""

import json
import os
import select
import signal
import sys
import termios
import time
import tty

from json_to_midi import unquantized_json_to_midi
from trained_melody_generator_from_quantized_midi import (
    BPM,
    PLAYBACK_QUARTERS,
    MelodyGeneratorEngine,
)

DEFAULT_BASE_DIR = (
    "/mnt/music/PHD_Prep/github_repo_copy_gdrive/"
    "codeFolio2384-commit-15th-december/soloingShaique_gpt_model_UPDATED"
)
BASE_DIR = os.environ.get("SOLO_BOT_BASE_DIR", DEFAULT_BASE_DIR)
TRIGGER_PATH = os.path.join(BASE_DIR, "live_trade_trigger.json")
MELODY_CKPT = os.path.join(BASE_DIR, "solo_bot_c_8m_2buf_v2.pt")
SEED_JSON = os.path.join(BASE_DIR, "val_nonsilent.json")
DEFAULT_OUT_MELODY_JSON = os.path.join(BASE_DIR, "live_melody_out.json")
DEFAULT_OUT_MID = os.path.join(BASE_DIR, "live_response_out.mid")

CYCLE_MEASURES = 16
GEN_WINDOW_MEASURES = 8
MAX_GEN_BEATS = float(PLAYBACK_QUARTERS)  # 32.0 beats (8 measures in 4/4)
MAX_NEW_TOKENS = 512
MAX_TRIGGER_AGE_SEC = 12.0  # Skip triggers older than the 2m buffer + playback window


class StopFlag:
    def __init__(self):
        self.stopped = False

    def request_stop(self, _signum=None, _frame=None):
        self.stopped = True


def _atomic_write_json(path, payload):
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    os.replace(tmp_path, path)


def tokens_to_events_with_fallback(tokens, subdivisions=8, bpm=BPM, scale_vel_127=True):
    """Parse generated melody tokens into note events, defaulting missing DUR_* to 1 step."""
    step_beats = 1.0 / max(1, int(subdivisions))
    sec_per_beat = 60.0 / float(bpm or BPM)
    cur_beat = 0.0
    cur_bar = 0
    pending_pitch = None
    pending_dur_steps = 0
    pending_vel = 64
    events = []

    def format_vel(vel_bucket):
        if not scale_vel_127:
            return vel_bucket
        return max(1, min(127, vel_bucket + 2))

    def flush_pending(default_steps_if_pitched=0):
        nonlocal cur_beat, pending_pitch, pending_dur_steps, pending_vel
        if pending_pitch is not None:
            dur_steps = pending_dur_steps if pending_dur_steps > 0 else default_steps_if_pitched
            if dur_steps > 0:
                dur_beats = dur_steps * step_beats
                events.append({
                    "bar": cur_bar,
                    "beat_120bpm": round(cur_beat, 6),
                    "time_sec": round(cur_beat * sec_per_beat, 6),
                    "midi_note": pending_pitch,
                    "dur_steps": dur_steps,
                    "dur_beats": round(dur_beats, 6),
                    "dur_sec": round(dur_beats * sec_per_beat, 6),
                    "amp_128": format_vel(pending_vel),
                })
                cur_beat += dur_beats
        pending_pitch = None
        pending_dur_steps = 0

    for tok in tokens:
        if tok == "PLAYBACK_8M_END":
            break
        if tok == "BAR_START":
            flush_pending(default_steps_if_pitched=1)
            cur_bar += 1
        elif tok.startswith("REST_"):
            flush_pending(default_steps_if_pitched=1)
            try:
                steps = int(tok.split("_", 1)[1])
                cur_beat += max(0, steps) * step_beats
            except ValueError:
                pass
        elif tok.startswith("PITCH_"):
            flush_pending(default_steps_if_pitched=1)
            try:
                pending_pitch = int(tok.split("_", 1)[1])
                pending_dur_steps = 0
            except ValueError:
                pending_pitch = None
        elif tok.startswith("DUR_"):
            try:
                pending_dur_steps += max(0, int(tok.split("_", 1)[1]))
            except ValueError:
                pass
        elif tok.startswith("VEL_"):
            try:
                pending_vel = int(tok.split("_", 1)[1])
            except ValueError:
                pass

    flush_pending(default_steps_if_pitched=1)
    return events


def join_same_pitch_events(events, subdivisions=8, bpm=BPM, max_beats=MAX_GEN_BEATS):
    """Merge consecutive events of the same pitch and clamp total span to 8 measures."""
    if not events:
        return []

    step_beats = 1.0 / max(1, int(subdivisions))
    sec_per_beat = 60.0 / float(bpm or BPM)
    tol = step_beats * 0.5
    merged = []

    for ev in events:
        start = float(ev.get("beat_120bpm", 0.0))
        if start >= max_beats - 1e-6:
            break

        pitch = int(ev["midi_note"])
        dur = max(step_beats, float(ev.get("dur_beats", step_beats)))
        if start + dur > max_beats:
            dur = max(step_beats, round(max_beats - start, 6))
        vel = int(max(1, min(127, ev.get("amp_128") or 80)))

        if merged:
            prev = merged[-1]
            prev_end = float(prev["beat_120bpm"]) + float(prev["dur_beats"])
            if int(prev["midi_note"]) == pitch and abs(start - prev_end) <= tol:
                new_end = min(max_beats, start + dur)
                new_dur = round(new_end - float(prev["beat_120bpm"]), 6)
                prev["dur_beats"] = new_dur
                prev["dur_sec"] = round(new_dur * sec_per_beat, 6)
                prev["dur_steps"] = max(1, int(round(new_dur / step_beats)))
                prev["amp_128"] = max(int(prev.get("amp_128") or vel), vel)
                continue

        merged.append({
            "bar": ev.get("bar", 0),
            "beat_120bpm": round(start, 6),
            "time_sec": round(start * sec_per_beat, 6),
            "midi_note": pitch,
            "dur_steps": max(1, int(round(dur / step_beats))),
            "dur_beats": round(dur, 6),
            "dur_sec": round(dur * sec_per_beat, 6),
            "amp_128": vel,
        })

    return merged


def events_to_frames(events, subdivisions=8, max_beats=MAX_GEN_BEATS):
    """Build dense quantized frame grid up to max_beats for json_to_midi.unquantized_json_to_midi."""
    joined = join_same_pitch_events(events, subdivisions=subdivisions, max_beats=max_beats)
    subdiv = max(1, int(subdivisions))
    step_beats = 1.0 / subdiv
    total_steps = int(round(max_beats * subdiv))

    grid = [(None, 0)] * total_steps
    for ev in joined:
        start_step = max(0, int(round(float(ev.get("beat_120bpm", 0.0)) * subdiv)))
        dur_steps = max(1, int(round(float(ev.get("dur_beats", step_beats)) * subdiv)))
        pitch = int(ev["midi_note"])
        vel = int(max(1, min(127, ev.get("amp_128") or 80)))
        for s in range(start_step, min(total_steps, start_step + dur_steps)):
            grid[s] = (pitch, vel)

    frames = []
    for s, (pitch, vel) in enumerate(grid):
        frames.append({
            "beat_120bpm": round(s * step_beats, 6),
            "midi_note": pitch,
            "amp_128": vel,
        })
    return frames


def _check_stop_key(stop_flag):
    """Non-blocking check for Ctrl+Q (0x11) or Ctrl+C (0x03) on an interactive TTY."""
    if not sys.stdin.isatty():
        return
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        rlist, _, _ = select.select([fd], [], [], 0.0)
        if rlist:
            ch = sys.stdin.read(1)
            if ch in ("\x11", "\x03"):
                stop_flag.request_stop()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def _load_seed_payload(trig, default_seed_payload):
    override_path = trig.get("seed_json")
    if override_path and os.path.exists(override_path):
        with open(override_path, "r", encoding="utf-8") as f:
            return json.load(f), os.path.basename(override_path)
    return default_seed_payload, os.path.basename(SEED_JSON)


def run_cycle(trig, melody_engine, default_seed_payload):
    t0 = time.perf_counter()
    trig_ts = float(trig.get("timestamp") or 0.0)
    age_sec = time.time() - trig_ts
    if trig_ts > 0.0 and age_sec > MAX_TRIGGER_AGE_SEC:
        print(
            f"[Cycle {trig.get('cycle')}] Skipped stale trigger (age={age_sec:.1f}s > {MAX_TRIGGER_AGE_SEC:.1f}s)"
        )
        return

    seed_payload, seed_label = _load_seed_payload(trig, default_seed_payload)
    out_melody_json = trig.get("out_melody_json") or DEFAULT_OUT_MELODY_JSON
    out_mid = trig.get("out_mid") or DEFAULT_OUT_MID
    bpm = float(trig.get("bpm") or (seed_payload.get("bpm") if isinstance(seed_payload, dict) else None) or BPM)

    melody_out = melody_engine.generate_from_frames_json(
        seed_payload,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=0.85,
        top_k=40,
        top_p=0.92,
        rep_penalty=1.05,
        rep_window=16,
        stop_on_playback_end=True,
        scale_vel_127=True,
    )
    subdiv = int(melody_out.get("quantize_subdivisions") or 8)
    gen_toks = melody_out.get("generated_tokens") or []
    events = melody_out.get("events") or []
    if not events:
        events = tokens_to_events_with_fallback(
            gen_toks, subdivisions=subdiv, bpm=bpm, scale_vel_127=True
        )

    events = join_same_pitch_events(events, subdivisions=subdiv, bpm=bpm, max_beats=MAX_GEN_BEATS)
    melody_out["bpm"] = bpm
    melody_out["cycle"] = trig.get("cycle")
    melody_out["trigger_timestamp"] = trig_ts
    melody_out["events"] = events
    melody_out["frames"] = events_to_frames(events, subdivisions=subdiv, max_beats=MAX_GEN_BEATS)
    melody_out["cycle_measures"] = CYCLE_MEASURES
    melody_out["gen_window_measures"] = GEN_WINDOW_MEASURES
    melody_out["target_insert_beat"] = trig.get("insert_beat")

    _atomic_write_json(out_melody_json, melody_out)
    mid_dir = os.path.dirname(out_mid)
    if mid_dir:
        os.makedirs(mid_dir, exist_ok=True)
    tmp_mid = f"{out_mid}.tmp.{os.getpid()}"
    unquantized_json_to_midi(out_melody_json, tmp_mid)
    os.replace(tmp_mid, out_mid)
    elapsed = time.perf_counter() - t0

    print(
        f"[Cycle {trig.get('cycle')}] Seed: {seed_label} | Tokens: {len(gen_toks)} | "
        f"Events: {len(events)} | Melody+MIDI: {elapsed:.2f}s -> {out_mid}"
    )


def main():
    stop_flag = StopFlag()
    signal.signal(signal.SIGINT, stop_flag.request_stop)
    signal.signal(signal.SIGTERM, stop_flag.request_stop)

    ckpt_name = os.path.basename(MELODY_CKPT)
    print(f"Loading MelodyGeneratorEngine ({ckpt_name}) onto GPU...")
    melody_engine = MelodyGeneratorEngine(MELODY_CKPT, use_amp=True)

    with open(SEED_JSON, "r", encoding="utf-8") as f:
        default_seed_payload = json.load(f)

    print(
        "Melody generator ready on GPU (16m cycle / 8m gen window). "
        "Waiting for live_trade_trigger.json (Ctrl+C or Ctrl+Q to quit)..."
    )

    last_seen_key = None
    last_processed_ts = 0.0
    while not stop_flag.stopped:
        try:
            _check_stop_key(stop_flag)
            if stop_flag.stopped:
                break

            if os.path.exists(TRIGGER_PATH):
                with open(TRIGGER_PATH, "r", encoding="utf-8") as f:
                    raw = f.read().strip()
                if raw:
                    trig = json.loads(raw)
                    ts = float(trig.get("timestamp", 0.0))
                    cycle = trig.get("cycle")
                    trig_key = (ts, cycle)
                    if ts > 0.0 and ts >= (last_processed_ts - 1e-6) and trig_key != last_seen_key:
                        last_seen_key = trig_key
                        last_processed_ts = ts
                        run_cycle(trig, melody_engine, default_seed_payload)
        except json.JSONDecodeError:
            time.sleep(0.03)
            continue
        except Exception as exc:
            print(f"Watcher error: {exc}")

        time.sleep(0.05)

    print("\nStopping live_solo_watcher.py cleanly.")


if __name__ == "__main__":
    main()

'''
SOLO_BOT_BASE_DIR="/mnt/music/PHD_Prep/github_repo_copy_gdrive/codeFolio2384-commit-15th-december/soloingShaique_gpt_model_UPDATED" \
python live_solo_watcher.py

'''
