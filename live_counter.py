#!/usr/bin/env python3
"""Live counting for the three grid counters (CH19 cutting, CH21 passing, CH27 taping).

  export CH21_SOURCE='rtsp://...'        # the camera's main stream (1920x1080)
  python3 live_counter.py ch21           # one process per camera; Ctrl-C to stop
  python3 live_counter.py ch21 FILE.mp4  # replay a recording as fast as possible (prints only)

Every few seconds the last WINDOW_SEC of video goes through the same feature code
and models as the full-day counters. An event is counted once the footage after it
has arrived, about 10-15 s after it happens. If the stream drops or stalls, the
counter finishes what it has and reconnects; anything that happens while the
stream is down is not counted.

Counts from a stream are appended to live/<camera>_<date>.jsonl, and the day's
totals carry on after a restart. live/<camera>.json holds the current totals for the
dashboard. Camera passwords are never printed or saved.
"""
import json
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, deque
from datetime import datetime
from os import environ, name as os_name, replace
from pathlib import Path

import cv2
import numpy as np
import xgboost as xgb

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "live"
WINDOW_SEC, STEP_SEC, STALL_SEC, RETRY_SEC = 40, 4, 20, 5
FUTURE_FRAMES = 45                         # footage the features and smoothing need after a moment


class Camera:
    """What differs between the three counters."""

    def __init__(self, name):
        folder, module = {"ch19": ("cutting", "slide_grid"), "ch21": ("passing", "throw_grid"),
                          "ch27": ("taping", "motion_grid")}[name]
        sys.path.insert(0, str(HERE / folder))
        self.name, self.mod = name, __import__(module)
        m = self.mod
        self.models = [xgb.XGBClassifier() for _ in m.MODELS]
        for model, path in zip(self.models, m.MODELS):
            model.load_model(str(path))
        if name == "ch27":
            boxes = m.AREAS.values()
            self.x, self.y = min(b[0] for b in boxes), min(b[1] for b in boxes)
            w, h = max(b[2] for b in boxes) - self.x, max(b[3] for b in boxes) - self.y
            self.shape, self.pixels = (h, w, 3), "bgr24"
            self.filter = f"crop={w}:{h}:{self.x}:{self.y}"
        else:
            self.shape, self.pixels = (m.H, m.W), "gray"
            self.filter = f"crop={m.AREA},scale={m.W}:{m.H}:flags=area"
        self.settle = FUTURE_FRAMES + int(m.MIN_GAP_SEC * m.FPS)

    def shrink(self, frame):
        """the small picture(s) kept in memory for one frame"""
        if self.name != "ch27":
            return frame
        out = []
        for table, (x1, y1, x2, y2) in self.mod.AREAS.items():
            s = cv2.resize(frame[y1 - self.y:y2 - self.y, x1 - self.x:x2 - self.x], (80, 68),
                           interpolation=cv2.INTER_AREA)
            out.append((s[:, ::-1] if table == "right" else s).astype(np.float32).mean(2)[:63])
        return np.stack(out)

    def detect(self, frames):
        if self.name == "ch27":
            feats = {t: self.mod._grid(frames[:, i]) for i, t in enumerate(self.mod.AREAS)}
        elif self.name == "ch21":
            feats = self.mod.grid_features(frames)
        else:
            feats = self.mod.throw_grid.grid_features(frames)
        return self.mod.detect(self.models, feats)


def label(event):
    return event.get("result") or event.get("table") or "cut"


class Counting:
    """Rolling window over one unbroken stretch of video."""

    def __init__(self, cam, emit, report):
        self.cam, self.emit, self.report = cam, emit, report
        self.frames = deque(maxlen=int(WINDOW_SEC * cam.mod.FPS))
        self.stamps = deque(maxlen=self.frames.maxlen)
        self.seen, self.done = 0, 0        # frames received; frames already searched for events
        self.step = int(STEP_SEC * cam.mod.FPS)

    def add(self, frame, stamp):
        self.frames.append(self.cam.shrink(frame))
        self.stamps.append(stamp)
        self.seen += 1
        if self.seen % self.step == 0:
            self.search(self.seen - self.cam.settle)
            self.report(True)

    def search(self, end):
        """report events in frames done..end-1, each frame searched exactly once"""
        if end <= self.done or len(self.frames) < 2:
            return
        m, first = self.cam.mod, self.seen - len(self.frames)
        for e in self.cam.detect(np.stack(self.frames)):
            i = round((e["time_sec"] + m.LABEL_LEAD_SEC) * m.FPS)
            if self.done <= first + i < end:
                e["time_sec"] = round((first + i) / m.FPS - m.LABEL_LEAD_SEC, 2)
                self.emit(e, self.stamps[i] - m.LABEL_LEAD_SEC)
        self.done = end

    def finish(self):
        self.search(self.seen)
        if self.seen:                      # a failed reconnection keeps the time the video stopped
            self.report(False)


def hide(text):
    return re.sub(r"//[^/\s]*@", "//***@", text)


def rtsp_options(source):
    return ["-rtsp_transport", "tcp"] if source.startswith("rtsp") else []


def kill(proc):
    """on Windows `ffmpeg` can be a launcher, so its child has to be killed as well"""
    if os_name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()


def frame_size(source):
    """"1920x1080", or "" if the source cannot be opened"""
    proc = subprocess.Popen(
        ["ffprobe", "-v", "error", *rtsp_options(source), "-select_streams", "v:0", "-show_entries",
         "stream=width,height", "-of", "csv=p=0:s=x", source],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        return proc.communicate(timeout=STALL_SEC)[0].split("\n")[0].strip("x \r")
    except subprocess.TimeoutExpired:
        return ""
    finally:
        if proc.poll() is None:
            kill(proc)


def read_frames(cam, source, stream, out, stop):
    """ffmpeg -> queue of (frame, arrival time); a None marks the end"""
    size = int(np.prod(cam.shape))
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(
            ["ffmpeg", "-nostdin", "-v", "error", "-hwaccel", "auto", *rtsp_options(source), "-i", source, "-an",
             "-vf", f"fps={cam.mod.FPS},{cam.filter}", "-pix_fmt", cam.pixels, "-f", "rawvideo", "-"],
            stdout=subprocess.PIPE, stderr=log)
        stop.append(proc)
        while True:
            raw = proc.stdout.read(size)
            if len(raw) < size:
                break
            out.put((np.frombuffer(raw, np.uint8).reshape(cam.shape), time.time()))
        proc.wait()
        log.seek(0)
        lines = log.read().decode(errors="replace").strip().splitlines()
        if stream and lines:
            print("ffmpeg:", hide(lines[-1]), file=sys.stderr, flush=True)
    out.put(None)


def session(cam, source, stream, emit, report):
    """count until the video ends, drops or stalls"""
    frames, stop = queue.Queue(maxsize=600), []
    threading.Thread(target=read_frames, args=(cam, source, stream, frames, stop), daemon=True).start()
    counting = Counting(cam, emit, report)
    try:
        while True:
            item = frames.get(timeout=STALL_SEC)
            if item is None:
                break
            counting.add(*item)
    except queue.Empty:
        print(f"no video for {STALL_SEC} s", file=sys.stderr, flush=True)
    finally:
        for proc in stop:
            kill(proc)
        counting.finish()
    return counting.seen


def main():
    if len(sys.argv) not in (2, 3) or sys.argv[1] not in ("ch19", "ch21", "ch27"):
        raise SystemExit(__doc__)
    name = sys.argv[1]
    source = sys.argv[2] if len(sys.argv) == 3 else environ.get(f"{name.upper()}_SOURCE")
    if not source:
        raise SystemExit(f"set {name.upper()}_SOURCE to the camera's stream address")
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        raise SystemExit("ffmpeg and ffprobe were not found: install ffmpeg, then open a new terminal")
    cam, stream, totals = Camera(name), "://" in source, {}

    def day_file(day):
        return OUT_DIR / f"{name}_{day}.jsonl"

    def day_totals(day):
        if day not in totals:              # first use since the start or since midnight
            old = day_file(day).read_text().splitlines() if day_file(day).exists() else []
            totals.clear()
            totals[day] = Counter(label(json.loads(x)) for x in old)
        return totals[day]

    def report(connected):
        """tell the dashboard whether video is arriving, and today's totals"""
        if not stream:
            return
        now = datetime.now()
        OUT_DIR.mkdir(exist_ok=True)
        new = OUT_DIR / f"{name}.json.new"
        new.write_text(json.dumps({"connected": connected, "updated": now.timestamp(),
                                   "day": now.date().isoformat(), "totals": day_totals(now.date().isoformat())}))
        try:
            replace(new, OUT_DIR / f"{name}.json")
        except PermissionError:            # Windows, while the page is being served; the next one will do
            pass

    def emit(event, stamp):
        if not stream:
            print(json.dumps(event), flush=True)
            return
        when = datetime.fromtimestamp(stamp)
        day = when.date().isoformat()
        today = day_totals(day)
        today[label(event)] += 1
        record = {"time": when.isoformat(timespec="milliseconds"), **event}
        del record["time_sec"]
        OUT_DIR.mkdir(exist_ok=True)
        with day_file(day).open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(when.strftime("%H:%M:%S"), label(event), "| today", dict(today), flush=True)

    for sig in ("SIGTERM", "SIGBREAK"):  # stop like Ctrl-C; SIGBREAK is Ctrl-Break on Windows
        if hasattr(signal, sig):
            signal.signal(getattr(signal, sig), signal.default_int_handler)
    size = ""
    try:
        while True:
            size = size or frame_size(source)
            if size and size != "1920x1080":
                raise SystemExit(f"this stream is {size}; the counter needs the 1920x1080 main stream")
            if not size:
                if not stream:
                    raise SystemExit("cannot open the video")
                print(f"cannot reach the camera, trying again in {RETRY_SEC} s", file=sys.stderr, flush=True)
                time.sleep(RETRY_SEC)
                continue
            seen = session(cam, source, stream, emit, report)
            if not stream:
                break
            print(f"{datetime.now():%H:%M:%S} stream ended after {seen / cam.mod.FPS:.0f} s of video, "
                  f"reconnecting in {RETRY_SEC} s", file=sys.stderr, flush=True)
            time.sleep(RETRY_SEC)
    except KeyboardInterrupt:
        print("stopped", file=sys.stderr)


if __name__ == "__main__":
    main()
