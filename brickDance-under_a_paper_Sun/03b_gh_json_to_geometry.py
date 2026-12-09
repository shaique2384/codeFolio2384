#! python 3
import json
import os
import threading
import scriptcontext as sc
import Rhino
import System

FRAME_LEN = 128
DEFAULT_WINE_DIR = r"H:\gh_anim"

def _to_wine_path(p):
    p = str(p or "").strip()
    if not p:
        return DEFAULT_WINE_DIR
    if len(p) >= 2 and p[1] == ":":
        return p.replace("/", "\\")
    if p.startswith("/"):
        return "Z:" + p.replace("/", "\\")
    return p

def _resolve_channel():
    if "channel" in globals() and channel is not None:
        ch = str(channel).strip().upper()
        if ch in ("R", "RIGHT", "2", "ARRAY2", "9003"):
            return "R"
        if ch in ("L", "LEFT", "1", "ARRAY1", "9001"):
            return "L"
    return "L"

def _resolve_json_path(ch):
    raw = json_path if "json_path" in globals() and json_path is not None else ""
    win_path = _to_wine_path(raw)
    fname = "R_array_128.json" if ch == "R" else "L_array_128.json"
    if os.path.isdir(win_path):
        return os.path.join(win_path, fname)
    if win_path.lower().endswith(".json"):
        return win_path
    return os.path.join(DEFAULT_WINE_DIR, fname)

def _normalize_128(row):
    if not isinstance(row, (list, tuple)):
        return [0.0] * FRAME_LEN
    out = []
    for x in row[:FRAME_LEN]:
        try:
            out.append(float(x))
        except (ValueError, TypeError):
            out.append(0.0)
    if len(out) < FRAME_LEN:
        out.extend([0.0] * (FRAME_LEN - len(out)))
    return out

ch = _resolve_channel()
target_file = _resolve_json_path(ch)
inst_id = str(ghenv.Component.InstanceGuid)
cache_key = f"pd_json_frames_{ch}_{inst_id}"
idx_key = f"pd_json_idx_{ch}_{inst_id}"
run_key = f"pd_json_run_{ch}_{inst_id}"

is_enabled = bool(enable) if "enable" in globals() and enable is not None else False

def _advance_next_frame(comps):
    threading.Event().wait(0.02)
    def _expire_all():
        for c in comps:
            if c is not None:
                c.ExpireSolution(False)
        Rhino.RhinoDoc.ActiveDoc.Views.Redraw()
        ghenv.Component.OnPingDocument().NewSolution(False)
    Rhino.RhinoApp.InvokeOnUiThread(System.Action(_expire_all))

if not is_enabled:
    sc.sticky[run_key] = False
    sc.sticky[idx_key] = 0
    if ch == "L":
        sc.sticky["gh_current_frame"] = -1
        sc.sticky.pop("gh_master_comp", None)
    else:
        sc.sticky.pop("gh_slave_comp", None)
    val = [0.0] * FRAME_LEN
else:
    if ch == "L":
        sc.sticky["gh_master_comp"] = ghenv.Component
    else:
        sc.sticky["gh_slave_comp"] = ghenv.Component

    if not sc.sticky.get(run_key, False):
        sc.sticky[run_key] = True
        sc.sticky[idx_key] = 0
        if os.path.isfile(target_file):
            with open(target_file, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            sc.sticky[cache_key] = loaded if isinstance(loaded, list) else []
            print(f"[{ch}] Loaded {len(sc.sticky[cache_key])} frames.")
        else:
            sc.sticky[cache_key] = []
            print(f"[{ch}] JSON not found: {target_file}")

    frames = sc.sticky.get(cache_key, [])
    if not frames:
        val = [0.0] * FRAME_LEN
    elif ch == "L":
        pos = sc.sticky.get(idx_key, 0)
        if pos >= len(frames):
            sc.sticky[run_key] = False
            sc.sticky["gh_current_frame"] = -1
            val = _normalize_128(frames[-1])
            print(f"DONE! Exported all {len(frames)} frames.")
        else:
            sc.sticky["gh_current_frame"] = pos
            sc.sticky[idx_key] = pos + 1
            val = _normalize_128(frames[pos])
            if pos + 1 < len(frames):
                targets = [sc.sticky.get("gh_master_comp"), sc.sticky.get("gh_slave_comp")]
                t = threading.Thread(target=_advance_next_frame, args=(targets,), daemon=True)
                t.start()
    else:
        # R channel strictly follows L's exact frame index
        master_pos = sc.sticky.get("gh_current_frame", 0)
        if master_pos < 0:
            val = _normalize_128(frames[-1])
        else:
            val = _normalize_128(frames[min(master_pos, len(frames) - 1)])
