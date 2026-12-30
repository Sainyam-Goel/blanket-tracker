#!/usr/bin/env python3
"""CH19 cutting counter, slide-grid design (candidate replacement for v5/v6).

Counts cut pieces sliding forward over the front edge of the white table. The
table, its front edge and the floor pile are watched as one 10x8 grid at 8.33 fps
(same features as passing/throw_grid.py). XGBoost models, averaged, answer "is a
piece going over the edge now?". Training adds copies of the marks with weaker
contrast, so that dark blankets are found too.

  python3 cutting/slide_grid.py train          # fit on all marks, save the models
  python3 cutting/slide_grid.py test           # score with each hour held out in turn
  python3 cutting/slide_grid.py count VIDEO    # print slides as JSON
  python3 cutting/slide_grid.py day            # count the full day

Trains on ai_marks_ch19.json, which Claude marked from video frames (it includes
the two human-labelled windows of the first hour). Needs ffmpeg.
"""
import json
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import xgboost as xgb
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "passing"))
import throw_grid  # noqa: E402

VIDEOS = HERE / "Cutting Full Vid 9hr"
MARKS = HERE / "ai_marks_ch19.json"
DAY_JSON = HERE / "cutting_fullday_slide_grid.json"
MODELS = [HERE / f"slide_grid_{i}.json" for i in range(2)]
AREA, W, H = "800:640:520:160", 120, 96    # area: width:height:x:y
throw_grid.W, throw_grid.H, throw_grid.ROWS, throw_grid.COLS = W, H, 8, 10
FPS = 25.011 / 3                           # every 3rd frame
CUTOFF, MIN_GAP_SEC, LABEL_LEAD_SEC = 0.3, 1.6, 0.4
CONTRAST_COLS = 16 * 80                    # motion and brightness columns; the rest is direction


def features(video):
    """one feature row per sampled frame"""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-hwaccel", "auto", "-i", str(video), "-vf",
         f"select='not(mod(n,3))',crop={AREA},scale={W}:{H}:flags=area",
         "-fps_mode", "passthrough", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE, check=True).stdout
    return throw_grid.grid_features(np.frombuffer(raw, np.uint8).reshape(-1, H, W))


def stretches():
    return json.loads(MARKS.read_text())["stretches"]


def examples(feats):
    """[(hour, features, target)]; target -1 = leave out"""
    out = []
    for s in stretches():
        i, j = int(s["start"] * FPS), int(s["end"] * FPS)
        now, y, near = np.arange(i, j) / FPS, np.zeros(j - i, int), np.full(j - i, 99.0)
        for t in s["slides"]:
            near = np.minimum(near, np.abs(now - t - LABEL_LEAD_SEC))
        y[near < 0.6] = -1
        y[near < 0.2] = 1
        for a, b in s["unclear"]:
            y[(now > a) & (now < b)] = -1
        out.append((s["hour"], feats[s["hour"]][i:j].astype(np.float32), y))
    return out


def fit(data):
    X, y = np.concatenate([d[1] for d in data]), np.concatenate([d[2] for d in data])
    X, y = X[y >= 0], y[y >= 0]
    rng, copies = np.random.RandomState(0), [X]
    for _ in range(2):
        weak = X.copy()
        weak[:, :CONTRAST_COLS] *= np.exp(rng.uniform(np.log(0.25), 0, (len(X), 1))).astype(np.float32)
        copies.append(weak)
    X, y = np.concatenate(copies), np.tile(y, 3)
    models = []
    for seed in range(len(MODELS)):
        keep = (y > 0) | (np.random.RandomState(seed).rand(len(y)) < 0.4)
        models.append(xgb.XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.07, subsample=0.7, colsample_bytree=0.2,
            min_child_weight=3, max_bin=64, tree_method="hist", random_state=seed).fit(X[keep], y[keep]))
    return models


def detect(models, feats):
    p = np.mean([m.predict_proba(feats.astype(np.float32))[:, 1] for m in models], 0)
    p = gaussian_filter1d(p, 1.0)
    peaks, _ = find_peaks(np.r_[0, p, 0], height=CUTOFF, distance=int(MIN_GAP_SEC * FPS))
    return [{"time_sec": round(float(i / FPS - LABEL_LEAD_SEC), 2), "prob": round(float(p[i]), 3)}
            for i in peaks - 1]


def score(events, s, tol=1.5):
    """[right, false, missed] inside one marked stretch"""
    def usable(t):
        return s["start"] + 1 < t < s["end"] - 1 and not any(a <= t <= b for a, b in s["unclear"])

    real = [t for t in s["slides"] if usable(t)]
    found = [e["time_sec"] for e in events if usable(e["time_sec"])]
    used_r, used_f = set(), set()
    for d, i, j in sorted((abs(r - f), i, j) for i, r in enumerate(real) for j, f in enumerate(found)):
        if d <= tol and i not in used_r and j not in used_f:
            used_r.add(i)
            used_f.add(j)
    return [len(used_r), len(found) - len(used_f), len(real) - len(used_r)]


def count_video(video):
    models = [xgb.XGBClassifier() for _ in MODELS]
    for m, path in zip(models, MODELS):
        m.load_model(str(path))
    return detect(models, features(video))


def count_day():
    videos = sorted(VIDEOS.glob("NVR_ch19_main_*.mp4"))
    with Pool(3) as pool:
        found = pool.map(count_video, videos, chunksize=1)
    segments, events, offset = [], [], 0.0
    for i, (video, ev) in enumerate(zip(videos, found)):
        cap = cv2.VideoCapture(str(video))
        seconds = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
        segments.append({"file": video.name, "offset_sec": round(offset, 2),
                         "duration_sec": round(seconds, 2), "count": len(ev)})
        events += [{**e, "segment": i, "time_in_segment_sec": e["time_sec"],
                    "time_sec": round(e["time_sec"] + offset, 2)} for e in ev]
        offset += seconds
    DAY_JSON.write_text(json.dumps({"design": "slide grid", "date": "2026-02-27", "total_count": len(events),
                                    "segments": segments, "events": events}, indent=0))
    print(len(events), "cuts saved to", DAY_JSON)


def hour_features(hour):
    videos = VIDEOS.glob(f"NVR_ch19_main_20260227{hour}*.mp4")
    return hour, features(next(v for v in videos if v.stat().st_size > 1e8))


def run(cmd, feats):
    data = examples(feats)
    if cmd == "train":
        for m, path in zip(fit(data), MODELS):
            m.save_model(str(path))
        print(f"saved {len(MODELS)} models")
        return
    total = np.zeros(3, int)
    for hour in sorted(feats):
        events = detect(fit([d for d in data if d[0] != hour]), feats[hour])
        for s in stretches():
            if s["hour"] == hour:
                got = score(events, s)
                total += got
                print(hour, int(s["start"]), "right/false/missed", got, flush=True)
    right, false, missed = total
    print(f"right {right}, false {false}, missed {missed}, F1 {2 * right / (2 * right + false + missed):.3f}")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "count" and len(sys.argv) == 3:
        print(json.dumps(count_video(sys.argv[2]), indent=1))
    elif cmd == "day":
        count_day()
    elif cmd in ("train", "test"):
        with Pool(3) as pool:
            feats = dict(pool.imap_unordered(hour_features, sorted({s["hour"] for s in stretches()})))
        run(cmd, feats)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
