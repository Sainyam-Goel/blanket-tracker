#!/usr/bin/env python3
"""Checks live_counter.py on this computer (Mac, Windows or Linux), about 3 minutes.

  python test_live_counter.py

1. Replays a taping clip through all three counters and compares the counts with
   those from the Mac it was built on. Only CH27's counts mean anything: the clip
   just shows that the other two run and give the same answer.
2. Serves the clip as a live stream, cuts the stream, stops the counter and starts
   it again: it must reconnect, save its last events and carry on the day's total.
3. Serves a camera that hangs, first before any video and then in the middle of it:
   the counter must give up on it, close the old connection and connect again.
"""
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from live_counter import kill

HERE = Path(__file__).resolve().parent
CLIP = HERE / "taping" / "gt_clips" / "gt_clip16_dark1514.mp4"
URL, FROZEN_PORT = "http://127.0.0.1:8099/cam", 8098
MAC = {"ch19": {}, "ch21": {"rejected": 3}, "ch27": {"left": 31, "right": 38}}
WINDOWS = os.name == "nt"


def start(folder, log, url=URL):
    """the counter on the stream, saving into `folder` instead of live/"""
    code = (f"import sys, pathlib; sys.path.insert(0, {str(HERE)!r}); import live_counter as l; "
            f"l.OUT_DIR = pathlib.Path({str(folder)!r}); sys.argv = ['live_counter.py', 'ch27']; l.main()")
    flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS else {}
    return subprocess.Popen([sys.executable, "-u", "-c", code], stdout=log, stderr=log,
                            env={**os.environ, "CH27_SOURCE": url}, **flags)


def camera_on(seconds):
    """stand-in camera: a busy part of the clip as a live stream, for one viewer at a time"""
    over, current = threading.Event(), []

    def serve():
        while not over.is_set():
            current[:] = [subprocess.Popen(
                ["ffmpeg", "-nostdin", "-v", "quiet", "-re", "-ss", "40", "-i", str(CLIP), "-c", "copy",
                 "-f", "mpegts", "-listen", "1", URL])]
            current[0].wait()

    thread = threading.Thread(target=serve)
    thread.start()
    time.sleep(seconds)
    over.set()
    kill(current[0])
    thread.join()


def saved(folder):
    return [json.loads(x) for f in sorted(folder.glob("*.jsonl")) for x in f.read_text().splitlines()]


def run(folder, log, times):
    """one counter while the camera comes on `times` times, then stop it"""
    counter = start(folder, log)
    for _ in range(times):
        camera_on(35)
    return stop(counter)


def stop(counter):
    began = time.time()
    counter.send_signal(signal.CTRL_BREAK_EVENT if WINDOWS else signal.SIGTERM)
    code = counter.wait(timeout=30)
    print(f"stopped in {time.time() - began:.1f} s, exit code {code}")
    return code


def check_counts():
    began, ok = time.time(), True
    replays = {c: subprocess.Popen([sys.executable, str(HERE / "live_counter.py"), c, str(CLIP)],
                                   stdout=subprocess.PIPE, text=True) for c in MAC}
    for camera, replay in replays.items():
        events = [json.loads(x) for x in replay.communicate()[0].splitlines()]
        counts = Counter(e.get("result") or e.get("table") or "cut" for e in events)
        same = all(abs(counts[k] - MAC[camera].get(k, 0)) <= 1 for k in {*counts, *MAC[camera]})
        ok &= replay.returncode == 0 and same
        print(f"{camera}: {dict(counts)}, on the Mac {MAC[camera]}", flush=True)
    print(f"5 minutes of video for 3 cameras took {time.time() - began:.0f} s", flush=True)
    return ok


def check_stream():

    with tempfile.TemporaryDirectory() as tmp:
        folder, log_path = Path(tmp) / "live", Path(tmp) / "log.txt"
        with log_path.open("w") as log:
            ok = run(folder, log, 2) == 0
            first = len(saved(folder))
            status = json.loads((folder / "ch27.json").read_text())   # what the dashboard shows
            ok &= not status["connected"] and sum(status["totals"].values()) == first
            ok &= run(folder, log, 1) == 0
        text, total = log_path.read_text(), len(saved(folder))
        print(text)
        print(f"saved {first} events, {total} after the restart")
        ok &= 0 < first < total and "reconnecting" in text and text.count("stopped") == 2
        last = [x for x in text.splitlines() if "| today" in x][-1]
        ok &= sum(json.loads(last.split("| today ")[1].replace("'", '"')).values()) == total
    return ok


def check_frozen():
    video = subprocess.run(["ffmpeg", "-nostdin", "-v", "quiet", "-ss", "40", "-i", str(CLIP), "-t", "15",
                            "-c", "copy", "-f", "mpegts", "-"], stdout=subprocess.PIPE, check=True).stdout
    viewers = []

    def hang_after(viewer, data):          # then wait for the counter to close the connection
        try:
            viewer.recv(4096)
            viewer.sendall(data)
            while viewer.recv(4096):
                pass
        except OSError:
            pass
        viewer.close()

    with tempfile.TemporaryDirectory() as tmp, socket.create_server(("127.0.0.1", FROZEN_PORT)) as server:
        folder, log_path = Path(tmp) / "live", Path(tmp) / "log.txt"
        server.settimeout(60)
        with log_path.open("w") as log:
            counter = start(folder, log, f"http://127.0.0.1:{FROZEN_PORT}/cam")
            try:
                for i in range(4):         # hung size check, size check, video that freezes, reconnection
                    viewer = server.accept()[0]
                    data = b"HTTP/1.0 200 OK\r\n\r\n" + video if i else b""
                    viewers.append(threading.Thread(target=hang_after, args=(viewer, data), daemon=True))
                    viewers[-1].start()
            except socket.timeout:
                print("the counter did not connect again")
            viewers[-1].join(5)            # the last viewer is still connected, the others must be gone
            closed = [not v.is_alive() for v in viewers]
            code = stop(counter)
        text = log_path.read_text()
        print(text, f"\nfrozen camera: old connections closed {closed[:-1]}, {len(saved(folder))} events saved")
        return code == 0 and closed[:-1] == [True] * 3 and "no video for" in text and len(saved(folder)) > 0


def main():
    ok = check_counts()
    with ThreadPoolExecutor() as pool:     # mostly waiting, so side by side
        ok &= all([c.result() for c in [pool.submit(check_stream), pool.submit(check_frozen)]])
    print("ALL OK" if ok else "FAILED")
    raise SystemExit(not ok)


if __name__ == "__main__":
    main()
