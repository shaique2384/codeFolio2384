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
    SECONDS_PER_BEAT,
    MelodyGeneratorEngine,
)

BASE_DIR = (
    "/mnt/music/PHD_Prep/github/cogWALLs2384/Python_Testing/"
    "soloing_Shaique/model-area"
)
TRIGGER_PATH = os.path.join(BASE_DIR, "live_trade_trigger.json")
MELODY_CKPT = os.path.join(BASE_DIR, "solo_bot_c_8m_2buf.pt")
SEED_JSON = os.path.join(BASE_DIR, "val_nonsilent.json")
OUT_MELODY_JSON = os.path.join(BASE_DIR, "live_melody_out.json")
OUT_MID = os.path.join(BASE_DIR, "live_response_out.mid")

CYCLE_MEASURES = 16
GEN_WINDOW_MEASURES = 8
MAX_NEW_TOKENS = 512


class StopFlag:
    def __init__(self):
        self.stopped = False

    def request_stop(self, _signum=None, _frame=None):
        self.stopped = True


def tokens_to_events_with_fallback(tokens, subdivisions=8, bpm=BPM):
    """Parse generated melody tokens into note events, defaulting missing DUR_* to 1 step."""
    step_beats = 1.0 / max(1, int(subdivisions))
    sec_per_beat = 60.0 / float(bpm or BPM)
    cur_beat = 0.0
    cur_bar = 0
    pending_pitch = None
    pending_dur_steps = 0
    pending_vel = 64
    events = []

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
                    "dur_sec": round(dur_beats * SECONDS_PER_BEAT, 6),
                    "amp_128": pending_vel,
                })
                cur_beat += dur_beats
        pending_pitch = None
        pending_dur_steps = 0

    for tok in tokens:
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


def join_same_pitch_events(events, subdivisions=8, bpm=BPM):
    """Merge consecutive events of the same pitch into a single sustained note."""
    if not events:
        return []

    step_beats = 1.0 / max(1, int(subdivisions))
    sec_per_beat = 60.0 / float(bpm or BPM)
    tol = step_beats * 0.5
    merged = []

    for ev in events:
        pitch = int(ev["midi_note"])
        start = float(ev.get("beat_120bpm", 0.0))
        dur = max(step_beats, float(ev.get("dur_beats", step_beats)))
        vel = int(max(1, min(127, ev.get("amp_128") or 80)))

        if merged:
            prev = merged[-1]
            prev_end = float(prev["beat_120bpm"]) + float(prev["dur_beats"])
            if int(prev["midi_note"]) == pitch and abs(start - prev_end) <= tol:
                new_dur = round((start + dur) - float(prev["beat_120bpm"]), 6)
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


def events_to_frames(events, subdivisions=8):
    """Build frame grid for json_to_midi.unquantized_json_to_midi with same-pitch notes joined."""
    joined = join_same_pitch_events(events, subdivisions=subdivisions)
    if not joined:
        return []

    step_beats = 1.0 / max(1, int(subdivisions))
    frames = []
    cur_beat = 0.0

    for ev in joined:
        start_beat = float(ev.get("beat_120bpm", cur_beat))
        dur_beats = max(step_beats, float(ev.get("dur_beats", step_beats)))
        pitch = int(ev["midi_note"])
        vel = int(max(1, min(127, ev.get("amp_128") or 80)))

        if start_beat > cur_beat + 1e-6:
            frames.append({
                "beat_120bpm": round(cur_beat, 6),
                "midi_note": None,
                "amp_128": 0,
            })

        frames.append({
            "beat_120bpm": round(start_beat, 6),
            "midi_note": pitch,
            "amp_128": vel,
        })
        cur_beat = start_beat + dur_beats

    frames.append({
        "beat_120bpm": round(cur_beat, 6),
        "midi_note": None,
        "amp_128": 0,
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


def run_cycle(trig, melody_engine, seed_payload):
    t0 = time.perf_counter()

    melody_out = melody_engine.generate_from_frames_json(
        seed_payload,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=0.85,
        top_k=40,
    )
    subdiv = int(melody_out.get("quantize_subdivisions") or 8)
    bpm = float(melody_out.get("bpm") or BPM)
    events = melody_out.get("events") or []
    if not events:
        gen_toks = melody_out.get("generated_tokens") or []
        events = tokens_to_events_with_fallback(gen_toks, subdivisions=subdiv, bpm=bpm)

    events = join_same_pitch_events(events, subdivisions=subdiv, bpm=bpm)
    melody_out["events"] = events
    melody_out["frames"] = events_to_frames(events, subdivisions=subdiv)
    melody_out["cycle_measures"] = CYCLE_MEASURES
    melody_out["gen_window_measures"] = GEN_WINDOW_MEASURES
    melody_out["target_insert_beat"] = trig.get("insert_beat")

    with open(OUT_MELODY_JSON, "w", encoding="utf-8") as f:
        json.dump(melody_out, f, indent=2)

    unquantized_json_to_midi(OUT_MELODY_JSON, OUT_MID)
    elapsed = time.perf_counter() - t0

    print(
        f"[Cycle {trig.get('cycle')}] Events: {len(events)} | "
        f"Melody+MIDI: {elapsed:.2f}s -> {OUT_MID}"
    )


def main():
    stop_flag = StopFlag()
    signal.signal(signal.SIGINT, stop_flag.request_stop)
    signal.signal(signal.SIGTERM, stop_flag.request_stop)

    print("Loading MelodyGeneratorEngine (solo_bot_c_8m_2buf.pt) onto GPU...")
    melody_engine = MelodyGeneratorEngine(MELODY_CKPT, use_amp=True)

    with open(SEED_JSON, "r", encoding="utf-8") as f:
        seed_payload = json.load(f)

    print(
        "Melody generator ready on GPU (16m cycle / 8m gen window). "
        "Waiting for live_trade_trigger.json (Ctrl+C or Ctrl+Q to quit)..."
    )

    last_seen_ts = 0.0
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
                    if ts > last_seen_ts:
                        last_seen_ts = ts
                        run_cycle(trig, melody_engine, seed_payload)
        except json.JSONDecodeError:
            time.sleep(0.05)
            continue
        except Exception as exc:
            print(f"Watcher error: {exc}")

        time.sleep(0.15)

    print("\nStopping live_solo_watcher.py cleanly.")


if __name__ == "__main__":
    main()