import json
import os
import socket
import threading

OUT_DIR = "/mnt/software/gh_Anim"
L_PATH = os.path.join(OUT_DIR, "L_array_128.json")
R_PATH = os.path.join(OUT_DIR, "R_array_128.json")
FRAME_LEN = 128

lock = threading.Lock()
l_frames = []
r_frames = []
l_text_carry = ""
r_text_carry = ""
l_num_buf = []
r_num_buf = []


def _parse_tokens_into_frames(new_text, carry_str, num_buf, frames_out):
  combined = carry_str + new_text
  if not combined:
    return ""

  # If the string does not end with whitespace, the last token may be incomplete
  ends_with_ws = combined[-1].isspace()
  parts = combined.split()
  if not ends_with_ws and parts:
    next_carry = parts.pop()
  else:
    next_carry = ""

  for tok in parts:
    try:
      num_buf.append(float(tok))
    except ValueError:
      # Ignore non-numeric messages/symbols if any appear on the stream
      continue

    if len(num_buf) == FRAME_LEN:
      frames_out.append(list(num_buf))
      num_buf.clear()

  return next_carry


def handle_client(conn, is_left):
  global l_text_carry, r_text_carry
  with conn:
    while True:
      data = conn.recv(65536)
      if not data:
        break
      chunk = data.decode("utf-8", errors="ignore")
      with lock:
        if is_left:
          l_text_carry = _parse_tokens_into_frames(
              chunk, l_text_carry, l_num_buf, l_frames
          )
        else:
          r_text_carry = _parse_tokens_into_frames(
              chunk, r_text_carry, r_num_buf, r_frames
          )


def serve_port(port, is_left):
  srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
  srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
  srv.bind(("127.0.0.1", port))
  srv.listen(4)
  srv.settimeout(1.0)
  while not stop_event.is_set():
    try:
      conn, _ = srv.accept()
    except socket.timeout:
      continue
    threading.Thread(
        target=handle_client, args=(conn, is_left), daemon=True
    ).start()
  srv.close()


stop_event = threading.Event()
t_l = threading.Thread(target=serve_port, args=(9001, True), daemon=True)
t_r = threading.Thread(target=serve_port, args=(9003, False), daemon=True)
t_l.start()
t_r.start()

print(
    "Listening on 127.0.0.1:9001 (L) and 127.0.0.1:9003 (R). Press Ctrl+C to"
    " save."
)
try:
  while True:
    stop_event.wait(1.0)
    with lock:
      print(
          f"\rFrames -> L: {len(l_frames)} (buf {len(l_num_buf)}) | R:"
          f" {len(r_frames)} (buf {len(r_num_buf)})",
          end="",
          flush=True,
      )
except KeyboardInterrupt:
  pass
finally:
  stop_event.set()
  os.makedirs(OUT_DIR, exist_ok=True)
  with lock:
    # Flush any final complete token if stream ended without trailing whitespace
    if l_text_carry.strip():
      try:
        l_num_buf.append(float(l_text_carry.strip()))
        if len(l_num_buf) == FRAME_LEN:
          l_frames.append(list(l_num_buf))
      except ValueError:
        pass
    if r_text_carry.strip():
      try:
        r_num_buf.append(float(r_text_carry.strip()))
        if len(r_num_buf) == FRAME_LEN:
          r_frames.append(list(r_num_buf))
      except ValueError:
        pass

    paired_count = min(len(l_frames), len(r_frames))
    with open(L_PATH, "w", encoding="utf-8") as f:
      json.dump(l_frames[:paired_count], f)
    with open(R_PATH, "w", encoding="utf-8") as f:
      json.dump(r_frames[:paired_count], f)
  print(
      f"\nSaved {paired_count} paired 128-float frames to {L_PATH} and"
      f" {R_PATH} (raw L={len(l_frames)}, R={len(r_frames)})."
  )