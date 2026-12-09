#! python 3
import socket
import threading
import scriptcontext as sc
import Rhino
import System

SOCK_KEY = f"pd_sock_{int(PORT)}"
DATA_KEY = f"pd_data_{int(PORT)}"
RUN_KEY  = f"pd_run_{int(PORT)}"

def tcp_worker(port):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.settimeout(1.0)
    try:
        srv.bind(("127.0.0.1", int(port)))
        srv.listen(1)
        sc.sticky[SOCK_KEY] = srv
        while sc.sticky.get(RUN_KEY, False):
            try:
                conn, addr = srv.accept()
                conn.settimeout(1.0)
                while sc.sticky.get(RUN_KEY, False):
                    try:
                        data = conn.recv(1024)
                        if not data:
                            break
                        clean = data.decode("utf-8", errors="ignore").strip().rstrip(";")
                        if clean:
                            latest = clean.splitlines()[-1].rstrip(";").strip()
                            parsed = [float(x) for x in latest.split()]
                            if parsed:
                                sc.sticky[DATA_KEY] = parsed
                                Rhino.RhinoApp.InvokeOnUiThread(
                                    System.Action(lambda: ghenv.Component.ExpireSolution(True))
                                )
                    except (socket.timeout, ValueError):
                        continue
                conn.close()
            except socket.timeout:
                continue
    except Exception as e:
        print(f"Socket error: {e}")
    finally:
        srv.close()
        sc.sticky.pop(SOCK_KEY, None)

if enable:
    if not sc.sticky.get(RUN_KEY, False):
        sc.sticky[RUN_KEY] = True
        t = threading.Thread(target=tcp_worker, args=(PORT,), daemon=True)
        t.start()
    raw = sc.sticky.get(DATA_KEY, [0.0])
    if isinstance(raw, list):
        val = [float(x) for x in raw]
    else:
        try:
            val = [float(raw)]
        except (ValueError, TypeError):
            sc.sticky[DATA_KEY] = [0.0]
            val = [0.0]
else:
    sc.sticky[RUN_KEY] = False
    old_srv = sc.sticky.pop(SOCK_KEY, None)
    if old_srv:
        try:
            old_srv.close()
        except:
            pass
    sc.sticky[DATA_KEY] = [0.0]
    val = [0.0]
