#!/usr/bin/env python3
"""Checks live_counter.py on this computer (Mac, Windows or Linux), about 3 minutes.

  python test_live_counter.py

1. Replays a taping clip through all three counters and compares the counts with
   those from the Mac it was built on. Only CH27's counts mean anything: the clip
   just shows that the other two run and give the same answer.
2. Serves the clip as a live stream, cuts the stream, stops the counter and starts
   it again: it must reconnect, save its last events and carry on the day's total.
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLIP = HERE / "taping" / "gt_clips" / "gt_clip16_dark1514.mp4"
URL = "http://127.0.0.1:8099/cam"
MAC = {"ch19": {}, "ch21": {"rejected": 3}, "ch27": {"left": 31, "right": 38}}
WINDOWS = os.name == "nt"


def start(folder, log):
    """the counter on the stream, saving into `folder` instead of live/"""
    code = (f"import sys, pathlib; sys.path.insert(0, {str(HERE)!r}); import live_counter as l; "
            f"l.OUT_DIR = pathlib.Path({str(folder)!r}); sys.argv = ['live_counter.py', 'ch27']; l.main()")
    flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS else {}
    return subprocess.Popen([sys.executable, "-u", "-c", code], stdout=log, stderr=log,
                            env={**os.environ, "CH27_SOURCE": URL}, **flags)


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
    current[0].kill()
    thread.join()


def saved(folder):
    return [json.loads(x) for f in sorted(folder.glob("*.jsonl")) for x in f.read_text().splitlines()]


def run(folder, log, times):
    """one counter while the camera comes on `times` times, then stop it"""
    counter = start(folder, log)
    for _ in range(times):
        camera_on(35)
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
            ok &= run(folder, log, 1) == 0
        text, total = log_path.read_text(), len(saved(folder))
        print(text)
        print(f"saved {first} events, {total} after the restart")
        ok &= 0 < first < total and "reconnecting" in text and text.count("stopped") == 2
        last = [x for x in text.splitlines() if "| today" in x][-1]
        ok &= sum(json.loads(last.split("| today ")[1].replace("'", '"')).values()) == total
    return ok


def main():
    ok = check_counts()
    ok &= check_stream()
    print("ALL OK" if ok else "FAILED")
    raise SystemExit(not ok)


if __name__ == "__main__":
    main()
