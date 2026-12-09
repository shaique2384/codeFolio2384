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

    def RPR_SetMediaItemInfo_Value(item, param, val):
        return False

    def RPR_UpdateArrange():
        pass

    def RPR_defer(expr):
        pass


BASE_DIR = (
    "/mnt/music/PHD_Prep/github/cogWALLs2384/Python_Testing/"
    "soloing_Shaique/model-area"
)
TRIGGER_PATH = os.path.join(BASE_DIR, "live_trade_trigger.json")
OUT_MID = os.path.join(BASE_DIR, "live_response_out.mid")

BPM = 120.0
BEATS_PER_SEC = BPM / 60.0
TRIGGER_BEAT_IN_CYCLE = 32.0      # Measure 9.1.00
INSERT_BEAT_IN_CYCLE = 64.0       # Measure 17.1.00
CYCLE_BEATS = 64.0                # 16 measures per cycle

last_triggered_cycle = -1
last_inserted_cycle = -1
last_inserted_mtime = 0.0


def is_track1_rec_armed():
    tr = RPR_GetTrack(0, 0)
    if not tr:
        return False
    return int(RPR_GetMediaTrackInfo_Value(tr, "I_RECARM")) != 0


def insert_mid_into_track2(insert_beat, cycle_idx):
    global last_inserted_mtime, last_inserted_cycle
    if not os.path.exists(OUT_MID) or os.path.getsize(OUT_MID) == 0:
        return False

    mtime = os.path.getmtime(OUT_MID)
    if mtime <= last_inserted_mtime:
        return False

    track2 = RPR_GetTrack(0, 1)  # 0-based index 1 = Track 2 ("ReaSynth")
    if not track2:
        return False

    insert_sec = float(insert_beat / BEATS_PER_SEC)
    prev_cursor_sec = float(RPR_GetCursorPosition())

    RPR_SetOnlyTrackSelected(track2)
    RPR_SetEditCurPos(insert_sec, False, False)
    RPR_InsertMedia(OUT_MID, 0)

    item_count = int(RPR_GetTrackNumMediaItems(track2))
    if item_count > 0:
        item = RPR_GetTrackMediaItem(track2, item_count - 1)
        if item:
            RPR_SetMediaItemInfo_Value(item, "D_POSITION", insert_sec)

    RPR_SetEditCurPos(prev_cursor_sec, False, False)
    RPR_UpdateArrange()
    last_inserted_mtime = mtime
    last_inserted_cycle = cycle_idx
    return True


def poll_loop():
    global last_triggered_cycle
    play_state = int(RPR_GetPlayState())
    is_playing = (play_state & 1) != 0

    if is_playing and is_track1_rec_armed():
        pos_beats = float(RPR_GetPlayPosition2())
        cycle_idx = int(pos_beats // CYCLE_BEATS)
        beat_in_cycle = pos_beats % CYCLE_BEATS
        target_insert_beat = (cycle_idx + 1) * CYCLE_BEATS

        if beat_in_cycle >= TRIGGER_BEAT_IN_CYCLE and cycle_idx != last_triggered_cycle:
            last_triggered_cycle = cycle_idx
            payload = {
                "timestamp": time.time(),
                "cycle": cycle_idx,
                "beat_pos": round(pos_beats, 4),
                "bpm": BPM,
                "insert_beat": target_insert_beat,
            }
            os.makedirs(os.path.dirname(TRIGGER_PATH), exist_ok=True)
            with open(TRIGGER_PATH, "w", encoding="utf-8") as f:
                json.dump(payload, f)

        if cycle_idx == last_triggered_cycle and cycle_idx != last_inserted_cycle:
            insert_mid_into_track2(target_insert_beat, cycle_idx)

    RPR_defer("poll_loop()")


poll_loop()