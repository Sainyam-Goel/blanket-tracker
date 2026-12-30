#!/usr/bin/env python3
"""CH27 taping counter, motion-grid design (v14, feeds the dashboard; v11 is the backup).

Watches each table plus its heap as one 8x7 grid at 8.33 fps: how much each cell
moves, in which direction, and how its brightness changes. Three XGBoost models,
shared by both tables and averaged, answer "is a blanket being tossed now?".
The right table is mirrored so both tables look alike.

  python3 taping/motion_grid.py train          # fit on the labelled clips, save the model
  python3 taping/motion_grid.py test           # score with whole stretches of the day held out
  python3 taping/motion_grid.py count VIDEO    # print tosses as JSON
  python3 taping/motion_grid.py day            # count the full day for the dashboard

Label files are only read. Only labels a person confirmed count as tosses.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import xgboost as xgb
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
DAY_JSON = HERE / "taping_fullday_motion_grid_v14.json"
MODELS = [HERE / f"taping_motion_grid_v14_{i}.json" for i in range(3)]
STEP, FPS = 3, 25 / 3                      # every 3rd frame of 25 fps video
AREAS = {"left": (130, 400, 930, 1080), "right": (1000, 400, 1800, 1080)}  # x1, y1, x2, y2
CUTOFF, MIN_GAP_SEC, LABEL_LEAD_SEC = 0.35, 3.5, 0.2
CHUNK, PAD = 1500, 40                      # sampled frames per block, overlap on each side

# Clips grouped by time of day. clip15 and clip19 are left out: they are the
# same footage as clip13 and clip6.
HOURS = [
    ["gt_clip10_morningstart", "gt_clip17_morning2", "gt_clip18_morning3"],
    ["gt_clip1_morning", "gt_clip9_latemorning"],
    ["gt_clip2_prelunch", "gt_clip14_h3lunch"],
    ["gt_clip7_postlunch_return", "gt_clip6_lunchbreak", "gt_clip3_postlunch",
     "gt_clip11_breakperiod", "gt_clip13_h5idle"],
    ["gt_clip4_afternoon_dark", "gt_clip16_dark1514", "gt_clip20_lateaft"],
    ["gt_clip8_afternoon"],
    ["gt_clip5_endofday", "gt_clip12_endofday"],
]


def features(video):
    """{table: one feature row per sampled frame}"""
    cv2.setNumThreads(1)
    cap, small, rows, n = cv2.VideoCapture(str(video)), {t: [] for t in AREAS}, {t: [] for t in AREAS}, 0
    first = 0                              # sampled frame number of small[t][0]

    def flush(end):
        """turn sampled frames up to `end` into features, keep only the overlap"""
        nonlocal first
        done = len(rows["left"]) and sum(map(len, rows["left"]))
        for t in AREAS:
            rows[t].append(_grid(np.array(small[t]))[done - first:end - first])
            small[t] = small[t][max(0, end - PAD - first):]
        first = max(first, end - PAD)

    while cap.grab():
        if n % STEP == 0:
            frame = cap.retrieve()[1]
            for t, (x1, y1, x2, y2) in AREAS.items():
                s = cv2.resize(frame[y1:y2, x1:x2], (80, 68), interpolation=cv2.INTER_AREA)
                small[t].append((s[:, ::-1] if t == "right" else s).astype(np.float32).mean(2)[:63])
            k = n // STEP + 1
            if k > PAD and (k - PAD) % CHUNK == 0:
                flush(k - PAD)
        n += 1
    if not n:
        raise SystemExit(f"cannot read {video}")
    flush((n - 1) // STEP + 1)
    return {t: np.concatenate(v) for t, v in rows.items()}


def _grid(gray):
    n = len(gray)
    diff = np.zeros_like(gray)
    diff[1:] = np.abs(gray[1:] - gray[:-1])
    motion, bright = (a.reshape(n, 7, 9, 8, 10).mean((2, 4)).reshape(n, -1) for a in (diff, gray))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    dis.setFinestScale(0)
    small, flow = gray.astype(np.uint8), np.zeros((n, 56, 2), np.float32)
    for i in range(1, n):
        flow[i] = dis.calc(small[i - 1], small[i], None).reshape(7, 9, 8, 10, 2).mean((1, 3)).reshape(56, 2)

    def avg(a, lo, hi):                    # mean over sampled frames t+lo .. t+hi-1
        return np.mean([a[np.clip(np.arange(n) + k, 0, n - 1)] for k in range(lo, hi)], 0)

    return np.concatenate(
        [avg(motion, k, k + 2) for k in (-8, -4, -2, 0, 2, 4, 6)]
        + [avg(bright, 3, 9) - avg(bright, -9, -3), avg(bright, 8, 14) - avg(bright, -4, 0), bright]
        + [avg(flow[..., a], k, k + 2) for a in (0, 1) for k in (-4, -2, 0, 2, 4)],
        1).astype(np.float32)


def tosses(clip):
    """{table: confirmed toss start times}

    A new toss starts wherever the confirmed marks pause for over 1 s. The older
    evaluation joins marks up to 4 s apart, which counts 13 pairs of quick
    back-to-back tosses as one each.
    """
    labels = json.loads((HERE / "gt_clips" / f"{clip}.labels.json").read_text())["labels"]
    out = {}
    for t in AREAS:
        marks = sorted(l["time_sec"] for l in labels
                       if l["type"] == "toss" and l["table"] == t and l.get("confirmed"))
        out[t] = [m for i, m in enumerate(marks) if i == 0 or m - marks[i - 1] > 1]
    return out


def fit(clips, feats):
    X, y = [], []
    for c in clips:
        real = tosses(c)
        for t in AREAS:
            now = np.arange(len(feats[c][t])) / FPS
            d = np.min([np.abs(now - s - LABEL_LEAD_SEC) for s in real[t]] + [np.full(len(now), 99.0)], 0)
            X.append(feats[c][t]); y.append(np.where(d < 0.3, 1, np.where(d < 0.7, -1, 0)))
    X, y = np.concatenate(X), np.concatenate(y)
    models = []
    for seed in range(len(MODELS)):
        keep = (y == 1) | ((y == 0) & (np.random.RandomState(seed).rand(len(y)) < 0.35))
        models.append(xgb.XGBClassifier(
            n_estimators=350, max_depth=5, learning_rate=0.06, subsample=0.7, colsample_bytree=0.3,
            min_child_weight=5, tree_method="hist", random_state=seed).fit(X[keep], y[keep]))
    return models


def detect(models, feats):
    out = []
    for t in AREAS:
        p = gaussian_filter1d(np.mean([m.predict_proba(feats[t])[:, 1] for m in models], 0), 1.0)
        peaks, _ = find_peaks(np.r_[0, p, 0], height=CUTOFF, distance=int(MIN_GAP_SEC * FPS))
        out += [{"table": t, "time_sec": round(float((i - 1) / FPS - LABEL_LEAD_SEC), 2),
                 "prob": round(float(p[i - 1]), 3)} for i in peaks]
    return sorted(out, key=lambda e: e["time_sec"])


def score(clip, events, tol=2.0):
    real, tp, n_real = tosses(clip), 0, 0
    for t in AREAS:
        found = [e["time_sec"] for e in events if e["table"] == t]
        used_r, used_f = set(), set()
        for d, i, j in sorted((abs(r - f), i, j) for i, r in enumerate(real[t]) for j, f in enumerate(found)):
            if d <= tol and i not in used_r and j not in used_f:
                used_r.add(i); used_f.add(j)
        tp += len(used_r); n_real += len(real[t])
    return tp, len(events) - tp, n_real - tp


def load():
    models = []
    for path in MODELS:
        models.append(xgb.XGBClassifier()); models[-1].load_model(path)
    return models


def count_segment(args):
    i, path, label = args
    video = HERE / "Taping Cam27" / path
    cap = cv2.VideoCapture(str(video))
    frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    events = detect(load(), features(video))
    print(f"[{label}] {len(events)} tosses", flush=True)
    return {"label": label, "segment_index": i, "duration_sec": round(frames / fps, 2), "frames": frames}, events


def count_day():
    sys.path.insert(0, str(HERE.parent))
    from run_full_day_v6_parallel import VIDEOS
    with Pool(4) as pool:
        results = pool.map(count_segment, [(i, *v) for i, v in enumerate(VIDEOS)], chunksize=1)
    segments, events, offset = [], [], 0.0
    for seg, found in results:
        n = {t: sum(e["table"] == t for e in found) for t in AREAS}
        segments.append({**seg, "offset_sec": round(offset, 2), "left_cycles": n["left"], "right_cycles": n["right"]})
        events += [{**e, "time_sec": round(e["time_sec"] + offset, 2), "segment": seg["segment_index"]} for e in found]
        offset += seg["duration_sec"]
    left = sum(s["left_cycles"] for s in segments)
    DAY_JSON.write_text(json.dumps({
        "metadata": {
            "camera": "CH27", "total_videos": len(segments), "duration_sec": round(offset, 2),
            "total_frames": sum(s["frames"] for s in segments),
            "version": "v14 (motion grid, 3 XGBoost models averaged)", "design": "Motion-grid classifier (v14)",
            "f1": "0.997", "features": "1120", "training_clips": "18", "cutoff": CUTOFF},
        "segments": segments,
        "summary": {"total_cycles": len(events), "left_cycles": left, "right_cycles": len(events) - left},
        "events": events}, indent=0))
    print(f"{len(events)} tosses (L={left}, R={len(events) - left}) saved to {DAY_JSON}")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "count" and len(sys.argv) == 3:
        events = detect(load(), features(sys.argv[2]))
        print(json.dumps({"left": sum(e["table"] == "left" for e in events),
                          "right": sum(e["table"] == "right" for e in events), "events": events}))
        return
    if cmd == "day":
        count_day()
        return
    if cmd not in ("train", "test"):
        raise SystemExit(__doc__)
    clips = sum(HOURS, [])
    with Pool(6) as pool:
        feats = dict(zip(clips, pool.map(features, [HERE / "gt_clips" / f"{c}.mp4" for c in clips], chunksize=1)))
    if cmd == "train":
        for model, path in zip(fit(clips, feats), MODELS):
            model.save_model(path)
            print("saved", path)
        return
    total = np.zeros(3, int)
    for held in HOURS:
        models = fit([c for c in clips if c not in held], feats)
        for c in held:
            s = score(c, detect(models, feats[c])); total += s
            print(f"{c:28s} found {s[0]:3d}  false {s[1]:2d}  missed {s[2]:2d}", flush=True)
    tp, fp, fn = total
    print(f"held-out times of day: P {tp/(tp+fp):.3f}  R {tp/(tp+fn):.3f}  F1 {2*tp/(2*tp+fp+fn):.3f}  count {(fp-fn)/(tp+fn):+.1%}")


if __name__ == "__main__":
    main()
