#!/usr/bin/env python3
"""CH21 passing counter, throw-grid design (candidate replacement for v5).

Watches the table, both landing sides and the floor beside the table as one
14x9 grid at 8.33 fps: how much each cell moves, in which direction, and how its
brightness changes. XGBoost models, averaged, answer "is a blanket leaving the
table now, and how?": thrown left (accepted), thrown right (rejected) or dropped
unfolded beside the table (rejected). It does not use the scale.

  python3 passing/throw_grid.py train          # fit on all marks, save the models
  python3 passing/throw_grid.py test           # score with each hour held out in turn
  python3 passing/throw_grid.py count VIDEO    # print throws as JSON
  python3 passing/throw_grid.py day            # count the full day

Trains on the three human-labelled clips (only read) and on ai_marks_ch21.json,
which Claude marked from video frames. Needs ffmpeg.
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
VIDEOS = HERE / "Passing Full Vid 9hr"
DAY_JSON = HERE / "passing_fullday_throw_grid.json"
MODELS = [HERE / f"throw_grid_{i}.json" for i in range(2)]
AREA, W, H, ROWS, COLS = "1400:900:526:180", 140, 90, 9, 14   # area: width:height:x:y
FPS = 25.011 / 3                           # every 3rd frame
KINDS = ["none", "left", "right", "dropped"]
CUTOFF, MIN_GAP_SEC, LABEL_LEAD_SEC = 0.4, 3.0, 0.4
# Start of each human-labelled clip inside the 11:00 video, found by matching frames.
CLIPS = {"1105_1110": 299.99, "1115_1120": 900.08, "1130_1135": 1798.25}


def hour_video(hour):
    return next(v for v in VIDEOS.glob(f"NVR_ch21_main_20260227{hour}*.mp4") if v.stat().st_size > 1e8)


def features(video):
    """one feature row per sampled frame"""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-hwaccel", "auto", "-i", str(video), "-vf",
         f"select='not(mod(n,3))',crop={AREA},scale={W}:{H}:flags=area",
         "-fps_mode", "passthrough", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE, check=True).stdout
    return grid_features(np.frombuffer(raw, np.uint8).reshape(-1, H, W))


def grid_features(gray):
    cv2.setNumThreads(1)
    n, cells = len(gray), ROWS * COLS

    def grid(a):
        return a.reshape(len(a), ROWS, H // ROWS, COLS, W // COLS).mean((2, 4)).reshape(len(a), -1)

    motion, bright, flow = (np.zeros((n, cells) + s, np.float32) for s in ((), (), (2,)))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    dis.setFinestScale(0)
    for i in range(0, n, 2000):
        block = gray[max(0, i - 1):i + 2000].astype(np.float32)
        bright[i:i + 2000] = grid(block[min(i, 1):])
        motion[max(i, 1):i + 2000] = grid(np.abs(np.diff(block, axis=0)))
    for i in range(1, n):
        flow[i] = dis.calc(gray[i - 1], gray[i], None).reshape(
            ROWS, H // ROWS, COLS, W // COLS, 2).mean((1, 3)).reshape(-1, 2)

    def avg(a, lo, hi):                    # mean over sampled frames t+lo .. t+hi-1
        total = np.concatenate([np.zeros((1, cells)), np.cumsum(a, 0, dtype=np.float64)])
        i, j = np.clip(np.arange(n) + lo, 0, n - 1), np.clip(np.arange(n) + hi, 1, n)
        return ((total[j] - total[i]) / np.maximum(1, j - i)[:, None]).astype(np.float16)

    return np.concatenate(
        [avg(motion, k, k + 2) for k in (-10, -7, -4, -2, 0, 2, 4, 6)]
        + [avg(motion, *w) for w in ((-25, -15), (-15, -8), (8, 16), (16, 25))]
        + [avg(bright, *a) - avg(bright, *b) for a, b in
           (((3, 9), (-9, -3)), ((8, 14), (-4, 0)), ((16, 25), (-25, -16)), ((25, 40), (-16, -8)))]
        + [avg(flow[..., a], k, k + 2) for a in (0, 1) for k in (-4, -2, 0, 2, 4)], 1)


def stretches():
    """[(hour, start, end, [(time, kind)], [unclear times])], in seconds of that hour's video"""
    out = []
    for clip, start in CLIPS.items():
        labels = json.loads((HERE / "clips" / f"{clip}.labels.json").read_text())["labels"]
        throws = []
        for name, kind in (("left_throw", 1), ("right_throw", 2)):
            marks = sorted(l["time_sec"] for l in labels if l["type"] == name)
            for i, m in enumerate(marks):
                if i == 0 or m - marks[i - 1] > 1:
                    # this "right_throw" is a drop beside the table (seen on video)
                    drop = clip == "1105_1110" and 45 < m < 47
                    throws.append((m + start, 3 if drop else kind))
        out.append((11, start, start + 300, sorted(throws), []))
    for s in json.loads((HERE / "ai_marks_ch21.json").read_text())["stretches"]:
        out.append((s["hour"], s["start"], s["end"],
                    [(t["time_sec"], KINDS.index(t["kind"])) for t in s["throws"]], s["unclear"]))
    return out


def examples(feats):
    """[(hour, features, target)]; target -1 = leave out"""
    out = []
    for hour, a, b, throws, unclear in stretches():
        i, j = int(a * FPS), int(b * FPS)
        now, y, near = np.arange(i, j) / FPS, np.zeros(j - i, int), np.full(j - i, 99.0)
        for t, kind in throws:
            d = np.abs(now - t - LABEL_LEAD_SEC)
            y[d < near] = kind
            near = np.minimum(near, d)
        y[near >= 0.3] = -1
        y[near >= 0.8] = 0
        for t, kind in throws:
            if kind == 3:                  # a drop takes longer than a throw
                d = np.abs(now - t - LABEL_LEAD_SEC)
                y[(d < 1.4) & (y == 0)] = -1
                y[d < 0.6] = 3
        for t in unclear:
            y[np.abs(now - t) < 3] = -1
        out.append((hour, feats[hour][i:j], y))
    for m in json.loads((HERE / "ai_marks_ch21.json").read_text())["single_moments"]:
        i, j = int((m["time_sec"] - 2) * FPS), int((m["time_sec"] + 2.8) * FPS)
        d = np.abs(np.arange(i, j) / FPS - m["time_sec"] - LABEL_LEAD_SEC)
        y = np.where(d < 0.6, 3, -1) if m["kind"] == "dropped" else np.zeros(j - i, int)
        out.append((m["hour"], feats[m["hour"]][i:j], y))
    return out


def fit(data):
    X, y = np.concatenate([d[1] for d in data]).astype(np.float32), np.concatenate([d[2] for d in data])
    models = []
    for seed in range(len(MODELS)):
        keep = (y > 0) | ((y == 0) & (np.random.RandomState(seed).rand(len(y)) < 0.2))
        models.append(xgb.XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.07, subsample=0.7, colsample_bytree=0.2,
            min_child_weight=3, max_bin=64, tree_method="hist", random_state=seed).fit(X[keep], y[keep]))
    return models


def detect(models, feats):
    p = gaussian_filter1d(np.mean([m.predict_proba(feats.astype(np.float32)) for m in models], 0), 1.0, axis=0)
    any_throw = p[:, 1:].sum(1)
    peaks, _ = find_peaks(np.r_[0, any_throw, 0], height=CUTOFF, distance=int(MIN_GAP_SEC * FPS))
    out = []
    for i in peaks - 1:
        kind = KINDS[p[max(0, i - 2):i + 3, 1:].mean(0).argmax() + 1]
        out.append({"time_sec": round(float(i / FPS - LABEL_LEAD_SEC), 2), "kind": kind,
                    "result": "accepted" if kind == "left" else "rejected", "prob": round(float(any_throw[i]), 3)})
    return out


def score(events, stretch, tol=2.5):
    """{result: [right, false, missed]} inside one marked stretch"""
    _, a, b, throws, unclear = stretch
    out = {}
    for result in ("accepted", "rejected"):
        real = [t for t, k in throws if (k == 1) == (result == "accepted") and a + 1 < t < b - 1.5]
        found = [e["time_sec"] for e in events if e["result"] == result and a + 1 < e["time_sec"] < b - 1.5
                 and not any(abs(e["time_sec"] - u) < 3 for u in unclear)]
        used_r, used_f = set(), set()
        for d, i, j in sorted((abs(r - f), i, j) for i, r in enumerate(real) for j, f in enumerate(found)):
            if d <= tol and i not in used_r and j not in used_f:
                used_r.add(i)
                used_f.add(j)
        out[result] = [len(used_r), len(found) - len(used_f), len(real) - len(used_r)]
    return out


def load():
    models = [xgb.XGBClassifier() for _ in MODELS]
    for m, path in zip(models, MODELS):
        m.load_model(str(path))
    return models


def count_video(video):
    events = detect(load(), features(video))
    print(f"[{Path(video).name}] {len(events)} throws", flush=True)
    return events


def count_day():
    videos = sorted(VIDEOS.glob("NVR_ch21_main_*.mp4"))
    with Pool(3) as pool:
        found = pool.map(count_video, videos, chunksize=1)
    segments, events, offset = [], [], 0.0
    for i, (video, ev) in enumerate(zip(videos, found)):
        cap = cv2.VideoCapture(str(video))
        seconds = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
        segments.append({"file": video.name, "offset_sec": round(offset, 2), "duration_sec": round(seconds, 2),
                         **{r: sum(e["result"] == r for e in ev) for r in ("accepted", "rejected")}})
        events += [{**e, "segment": i, "time_in_segment_sec": e["time_sec"],
                    "time_sec": round(e["time_sec"] + offset, 2)} for e in ev]
        offset += seconds
    summary = {r: sum(e["result"] == r for e in events) for r in ("accepted", "rejected")}
    summary["dropped_beside_table"] = sum(e["kind"] == "dropped" for e in events)
    DAY_JSON.write_text(json.dumps({"design": "throw grid", "date": "2026-02-27", "summary": summary,
                                    "segments": segments, "events": events}, indent=0))
    print(summary, "saved to", DAY_JSON)


def hour_features(hour):
    return hour, features(hour_video(hour))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "count" and len(sys.argv) == 3:
        print(json.dumps(detect(load(), features(sys.argv[2])), indent=1))
        return
    if cmd == "day":
        count_day()
        return
    if cmd not in ("train", "test"):
        raise SystemExit(__doc__)
    marks = json.loads((HERE / "ai_marks_ch21.json").read_text())
    hours = sorted({s[0] for s in stretches()} | {m["hour"] for m in marks["single_moments"]})
    with Pool(3) as pool:
        feats = dict(pool.imap_unordered(hour_features, hours))
    run(cmd, feats)


def run(cmd, feats):
    data = examples(feats)
    if cmd == "train":
        for m, path in zip(fit(data), MODELS):
            m.save_model(str(path))
        print(f"saved {len(MODELS)} models")
        return
    total = {r: np.zeros(3, int) for r in ("accepted", "rejected")}
    for hour in sorted({s[0] for s in stretches()}):
        events = detect(fit([d for d in data if d[0] != hour]), feats[hour])
        for s in stretches():
            if s[0] == hour:
                got = score(events, s)
                print(hour, int(s[1]), got, flush=True)
                for r in total:
                    total[r] += got[r]
    for r, (right, false, missed) in total.items():
        print(f"{r}: right {right}, false {false}, missed {missed}, F1 {2 * right / (2 * right + false + missed):.3f}")


if __name__ == "__main__":
    main()
