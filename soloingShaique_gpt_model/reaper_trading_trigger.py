import json
import os
import time

if "RPR_GetTrack" not in globals():
    def RPR_GetTrack(proj, idx):
        return None

    def RPR_GetMediaTrackInfo_Value(tr, param):
        return 0.0

    def RPR_SetOnlyTrackSelected(tr):
        pass

    def RPR_GetPlayState():
        return 0

    def RPR_GetPlayPosition2():
        return 0.0

    def RPR_GetCursorPosition():
        return 0.0

    def RPR_SetEditCurPos(pos, moveview, seekplay):
        pass

    def RPR_InsertMedia(file, mode):
        return 0

    def RPR_GetTrackNumMediaItems(tr):
        return 0

    def RPR_GetTrackMediaItem(tr, idx):
        return None

    def RPR_GetMediaItemInfo_Value(item, param):
        return 0.0

    def RPR_SetMediaItemInfo_Value(item, param, val):
        return False

    def RPR_GetActiveTake(item):
        return None

    def RPR_MIDI_CountEvts(take, notecnt, ccevtcnt, textsyxevtcnt):
        return (0, take, 0, 0, 0)

    def RPR_MIDI_GetNote(take, noteidx, selected, muted, startppqpos, endppqpos, chan, pitch, vel):
        return (False, take, False, False, 0.0, 0.0, 0, 0, 0)

    def RPR_MIDI_GetProjQNFromPPQPos(take, ppqpos):
        return 0.0

    def RPR_UpdateArrange():
        pass

    def RPR_defer(expr):
        pass


DEFAULT_BASE_DIR = (
    "/mnt/music/PHD_Prep/github_repo_copy_gdrive/"
    "codeFolio2384-commit-15th-december/soloingShaique_gpt_model_UPDATED"
)
BASE_DIR = os.environ.get("SOLO_BOT_BASE_DIR", DEFAULT_BASE_DIR)
TRIGGER_PATH = os.path.join(BASE_DIR, "live_trade_trigger.json")
LIVE_SEED_PATH = os.path.join(BASE_DIR, "live_solo_seed.json")
OUT_MELODY_JSON = os.path.join(BASE_DIR, "live_melody_out.json")
OUT_MID = os.path.join(BASE_DIR, "live_response_out.mid")

BPM = 120.0
BEATS_PER_SEC = BPM / 60.0
BEATS_PER_MEASURE = 4
SUBDIVISIONS = 8
ANALYSIS_MEASURES = 6
SOLO_MEASURES = 8
TRIGGER_BEAT_IN_CYCLE = 24.0      # Measure 7.1.00 (start of 2m compute buffer)
INSERT_BEAT_IN_CYCLE = 32.0       # Measure 9.1.00 (start of 8m model playback)
PLAYBACK_BEATS = 32.0             # 8 measures of model playback
CYCLE_BEATS = 64.0                # 16 measures per full trade cycle

last_triggered_cycle = -1
last_trigger_ts = 0.0
last_inserted_cycle = -1
last_inserted_mtime = 0.0
last_inserted_trigger_ts = 0.0


def _atomic_write_json(path, payload):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    os.replace(tmp_path, path)


def _remove_if_exists(path):
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def is_track1_rec_armed():
    tr = RPR_GetTrack(0, 0)
    if not tr:
        return False
    return int(RPR_GetMediaTrackInfo_Value(tr, "I_RECARM")) != 0


def _get_track_items(track):
    items = []
    count = int(RPR_GetTrackNumMediaItems(track))
    for i in range(count):
        it = RPR_GetTrackMediaItem(track, i)
        if it:
            items.append(it)
    return items


def _unpack_midi_note(note_res):
    """Safely unpack RPR_MIDI_GetNote result; returns (start_ppq, end_ppq, pitch, vel) or None."""
    if not isinstance(note_res, (tuple, list)) or len(note_res) < 9:
        return None
    ok, _, _, muted, start_ppq, end_ppq, _, pitch, vel = note_res[:9]
    if not ok or muted:
        return None
    pitch_i = int(pitch)
    vel_i = int(vel)
    if not (0 <= pitch_i <= 127) or vel_i <= 0:
        return None
    return float(start_ppq), float(end_ppq), pitch_i, min(127, vel_i)


def export_track1_solo_seed(cycle_idx):
    """Capture Track 1 MIDI notes from Measures 1..6 of cycle_idx into live_solo_seed.json."""
    track1 = RPR_GetTrack(0, 0)
    if not track1:
        _remove_if_exists(LIVE_SEED_PATH)
        return ""

    cycle_start_beat = cycle_idx * CYCLE_BEATS
    window_beats = ANALYSIS_MEASURES * BEATS_PER_MEASURE  # 24.0 beats (Measures 1..6)
    window_end_beat = cycle_start_beat + window_beats
    step_beats = 1.0 / SUBDIVISIONS
    total_steps = int(round(window_beats * SUBDIVISIONS))  # 192 steps

    # Store (pitch, vel, onset_step) so later-onset notes win cleanly without wiping active melody
    grid = [(None, 0, -1)] * total_steps
    note_count = 0

    for item in _get_track_items(track1):
        item_pos_sec = float(RPR_GetMediaItemInfo_Value(item, "D_POSITION"))
        item_len_sec = float(RPR_GetMediaItemInfo_Value(item, "D_LENGTH"))
        item_start_beat = item_pos_sec * BEATS_PER_SEC
        item_end_beat = (item_pos_sec + item_len_sec) * BEATS_PER_SEC
        if item_end_beat < cycle_start_beat or item_start_beat > window_end_beat:
            continue

        take = RPR_GetActiveTake(item)
        if not take:
            continue

        cnt_res = RPR_MIDI_CountEvts(take, 0, 0, 0)
        num_notes = int(cnt_res[2]) if isinstance(cnt_res, (tuple, list)) and len(cnt_res) >= 3 else 0
        for n_idx in range(num_notes):
            note_res = RPR_MIDI_GetNote(take, n_idx, False, False, 0.0, 0.0, 0, 0, 0)
            unpacked = _unpack_midi_note(note_res)
            if unpacked is None:
                continue
            start_ppq, end_ppq, p_val, v_val = unpacked

            n_start_beat = float(RPR_MIDI_GetProjQNFromPPQPos(take, start_ppq))
            n_end_beat = float(RPR_MIDI_GetProjQNFromPPQPos(take, end_ppq))
            if n_end_beat <= cycle_start_beat or n_start_beat >= window_end_beat:
                continue

            rel_start = max(0.0, n_start_beat - cycle_start_beat)
            rel_end = min(window_beats, max(rel_start + step_beats, n_end_beat - cycle_start_beat))
            s_idx = max(0, min(total_steps - 1, int(round(rel_start * SUBDIVISIONS))))
            e_idx = max(s_idx + 1, min(total_steps, int(round(rel_end * SUBDIVISIONS))))

            for s in range(s_idx, e_idx):
                cur_pitch, cur_vel, cur_onset = grid[s]
                if cur_pitch is None or s_idx >= cur_onset:
                    grid[s] = (p_val, max(cur_vel, v_val) if s == cur_onset else v_val, s_idx)
            note_count += 1

    if note_count == 0:
        _remove_if_exists(LIVE_SEED_PATH)
        return ""

    frames = []
    for s, (pitch, vel, _) in enumerate(grid):
        beat_rel = s * step_beats
        m_idx = int(beat_rel // BEATS_PER_MEASURE)
        frames.append({
            "measure_idx": m_idx,
            "trade_phase": "HUMAN_SOLO_8M_ANALYZE_6M",
            "beat_120bpm": round(beat_rel, 6),
            "midi_note": pitch,
            "amp_128": vel,
        })

    seed_payload = {
        "bpm": BPM,
        "quantized": True,
        "quantize_subdivisions": SUBDIVISIONS,
        "cycle": cycle_idx,
        "frames": frames,
    }
    _atomic_write_json(LIVE_SEED_PATH, seed_payload)
    return LIVE_SEED_PATH


def _read_ready_meta():
    """Return (cycle_int_or_None, trigger_timestamp_float_or_None) for the latest output JSON."""
    if not os.path.exists(OUT_MELODY_JSON):
        return None, None
    try:
        with open(OUT_MELODY_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        raw_cycle = data.get("cycle")
        cycle_val = int(raw_cycle) if raw_cycle is not None else None
        raw_ts = data.get("trigger_timestamp")
        ts_val = float(raw_ts) if raw_ts is not None else None
        return cycle_val, ts_val
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None, None


def insert_mid_into_track2(insert_beat, cycle_idx):
    global last_inserted_mtime, last_inserted_cycle, last_inserted_trigger_ts
    if not os.path.exists(OUT_MID):
        return False
    try:
        size = os.path.getsize(OUT_MID)
        mtime = os.path.getmtime(OUT_MID)
    except OSError:
        return False

    if size == 0:
        return False

    ready_cycle, ready_ts = _read_ready_meta()
    if ready_cycle is None or ready_cycle != int(cycle_idx):
        return False

    if last_trigger_ts > 0.0:
        if ready_ts is None or ready_ts < (last_trigger_ts - 1e-6):
            return False
        if (mtime + 0.05) < last_trigger_ts:
            return False

    if (
        cycle_idx == last_inserted_cycle
        and mtime <= last_inserted_mtime
        and (ready_ts is None or abs(ready_ts - last_inserted_trigger_ts) <= 1e-6)
    ):
        return False

    track1 = RPR_GetTrack(0, 0)
    track2 = RPR_GetTrack(0, 1)  # 0-based index 1 = Track 2 ("ReaSynth")
    if not track2:
        return False

    insert_sec = float(insert_beat / BEATS_PER_SEC)
    max_len_sec = float(PLAYBACK_BEATS / BEATS_PER_SEC)
    prev_cursor_sec = float(RPR_GetCursorPosition())

    before_items = set(_get_track_items(track2))

    RPR_SetOnlyTrackSelected(track2)
    RPR_SetEditCurPos(insert_sec, False, False)
    RPR_InsertMedia(OUT_MID, 0)

    after_items = _get_track_items(track2)
    new_items = [it for it in after_items if it not in before_items]
    target_item = new_items[-1] if new_items else (after_items[-1] if after_items else None)
    if target_item:
        RPR_SetMediaItemInfo_Value(target_item, "D_POSITION", insert_sec)
        RPR_SetMediaItemInfo_Value(target_item, "D_LENGTH", max_len_sec)

    RPR_SetEditCurPos(prev_cursor_sec, False, False)
    if track1:
        RPR_SetOnlyTrackSelected(track1)
    RPR_UpdateArrange()

    last_inserted_mtime = mtime
    last_inserted_cycle = cycle_idx
    last_inserted_trigger_ts = ready_ts if ready_ts is not None else last_trigger_ts
    return True


def poll_loop():
    global last_triggered_cycle, last_trigger_ts, last_inserted_cycle
    play_state = int(RPR_GetPlayState())
    is_playing = (play_state & 1) != 0

    if not is_playing:
        last_triggered_cycle = -1
        last_inserted_cycle = -1
        RPR_defer("poll_loop()")
        return

    if is_track1_rec_armed():
        pos_beats = float(RPR_GetPlayPosition2())
        cycle_idx = int(pos_beats // CYCLE_BEATS)
        beat_in_cycle = pos_beats % CYCLE_BEATS

        if cycle_idx < last_triggered_cycle:
            last_triggered_cycle = -1
            last_inserted_cycle = -1

        target_insert_beat = (cycle_idx * CYCLE_BEATS) + INSERT_BEAT_IN_CYCLE

        if beat_in_cycle >= TRIGGER_BEAT_IN_CYCLE and cycle_idx != last_triggered_cycle:
            now_ts = time.time()
            live_seed_file = export_track1_solo_seed(cycle_idx)
            payload = {
                "timestamp": now_ts,
                "cycle": cycle_idx,
                "beat_pos": round(pos_beats, 4),
                "bpm": BPM,
                "insert_beat": target_insert_beat,
                "seed_json": live_seed_file,
                "out_melody_json": OUT_MELODY_JSON,
                "out_mid": OUT_MID,
            }
            _atomic_write_json(TRIGGER_PATH, payload)
            last_triggered_cycle = cycle_idx
            last_trigger_ts = now_ts

        if cycle_idx == last_triggered_cycle and cycle_idx != last_inserted_cycle:
            insert_mid_into_track2(target_insert_beat, cycle_idx)

    RPR_defer("poll_loop()")


poll_loop()
