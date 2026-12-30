# Blanket Production Tracker

Computer vision system for counting blankets on a factory production floor using OpenCV + XGBoost. Tracks all three stations from NVR security camera feeds and publishes one self-contained dashboard.

**Live dashboard**: [sainyam-goel.github.io/blanket-tracker](https://sainyam-goel.github.io/blanket-tracker/)

Built for a blanket factory in Panipat, Haryana. Processes 1920×1080 @ 25 fps NVR recordings.

## Three-Camera Pipeline

| Camera | Station | What It Counts | Method |
|--------|---------|----------------|--------|
| **CH19** | Cutting Table | Blanket cuts (pieces sliding off table) | Slide-grid motion classifier (`cutting/slide_grid.py`, on the dashboard); backup: multi-scale brightness derivative (`cutting/cutting_counter.py`, v5-robust, v6-permissive optional) |
| **CH21** | Passing Station | Accepted + rejected blankets | Throw grid: motion-grid classifier for thrown left (accepted), thrown right or dropped beside the table (rejected) (`passing/throw_grid.py`, 2 XGBoost models averaged). Backup: v5 (`passing/blanket_counter.py`) |
| **CH27** | Taping Station | Cycles per table (LEFT + RIGHT) | v14: motion-grid toss classifier (`taping/motion_grid.py`, 3 XGBoost models averaged, 18 GT clips). Backup: v11 (`taping/taping_counter.py`) |

## Results (as shown on the dashboard)

### CH27 Taping — 28 Apr 2026, 09:00–19:00 (9 of 10 hours; 16:00–17:00 not recorded)

| Metric | Value |
|--------|-------|
| **Cycles detected** | 3,662 (LEFT 1,797, RIGHT 1,865) with v14. The v11 backup counts 3,573 (LEFT 1,787, RIGHT 1,786) |
| **Throughput** | ~407 cycles/hr (09:00–16:00 + 17:00–19:00 analysed) |
| **v14 F1 (18 GT clips, unseen)** | **0.997** (627 tosses, 2 false, 2 missed; each part of the day held out in turn; back-to-back tosses counted separately, so not comparable with the v11 rows) |
| **v11 eval F1 (20 GT clips)** | **0.968** (P=0.962, R=0.973; in-sample — models trained on the same 20 clips; unchanged after full-day NMS fix — clip eval never used the buggy pass) |
| **v11 LEFT / RIGHT CV F1** | 0.901 ± 0.016 / 0.884 ± 0.027 (candidate level) |
| **v11 load model v3 CV F1** | LEFT 0.883, RIGHT 0.926 |

### CH19 Cutting — 27 Feb 2026, 11:00–18:35 (7.6 hrs)

| Metric | Value |
|--------|-------|
| **Cuts detected (slide grid, on the dashboard)** | 1,673 |
| **Slide grid on 8 fresh 2-min stretches, each hour held out** | 178 right / 1 false / 3 missed (v5: 80 / 26 / 101; v6: 168 / 79 / 13). Marked by Claude from still frames (`cutting/ai_marks_ch19.json`), not by a person; unclear moments left out |
| **Cuts detected (v5-robust, backup)** | 1,726 |
| **Cuts detected (v6-permissive, opt-in)** | 3,061 |
| **v5 active rate** | 4.6 cuts/min |
| **1 hr GT (4-worker / 2-worker recall)** | 32/32, 14/14; 0 FP (validated on first hour only) |

### CH21 Passing — 27 Feb 2026, 11:00–18:35 (7.6 hrs)

**Throw grid (on the dashboard):** accepted 1,737, rejected 310, total 2,047, reject rate 15.1%. In six random 8-minute stretches from hours 12–18, each hour held out of training: accepted 246 right / 3 false / 1 missed (v5: 194 / 7 / 53), rejected 26 / 3 / 0 (v5: 21 / 9 / 5). Those stretches were marked by Claude from still frames (`passing/ai_marks_ch21.json`), not by a person. Known gap: throws to the far upper left (rejects) are sometimes missed.

| Metric | v5 (backup) | v4 (previous) |
|--------|--------------|---------------|
| **Accepted (weighed)** | 1,462 | 1,488 |
| **Rejected** | 342 | 431 |
| **Total blankets** | 1,804 | 1,919 |
| **Reject rate** | 19.0% | 22.5% |
| **Labeled-clip accuracy (3 clips, 82 cycles, existing GT)** | Accepted P=1.000 / R=0.967 (59/61, 0 FP); Rejected P=0.895 / R=0.810 (17/21 TP, 2 FP) | Accepted P=0.787 / R=0.787; Rejected P=0.303 / R=0.476 |
| **Full-day output validated on 1 hr GT ranges (20 min analyzed: 0–12 min + 51:40–59:21, 5 s matching)** | Accepted **P=0.959 / R=0.972** (TP 70, FP 3, FN 2); Rejected **P=0.609 / R=0.636** (TP 14, FP 9, FN 8) | Accepted P=0.855 / R=0.917 (TP 66, FP 11, FN 6); Rejected P=0.275 / R=0.500 (TP 11, FP 29, FN 11) |

**v5 classification (December 2026 rewrite):**
1. Per-frame abs-diff motion in two throw sub-ROIs: left landing zone top 3/4 rows (`LEFT_THROW_DETECT_ROI`) and the top-left 2×2 core of the right landing zone (`RIGHT_THROW_DETECT_ROI`).
2. **Accepted** = left-toss motion pulse (smoothed 5-frame mean abs diff > 14, pulses merged within 1 s) **confirmed by scale activity** (`max scale_diff >= 10` within ±1.5 s — a weighing just happened).
3. **Rejected** = right-toss pulse in the right core (smoothed mean > 6.5, merged within 2.5 s), suppressing pulses within ±5 s of a confirmed accepted throw (right-ROI spill/worker motion).
4. Scale/table state machines remain for signal context (`scale_diff`, `table_texture` in `frame_data`) but no longer gate the counts.

**Detector vs overlay ROIs:** `SCALE_DETECT_ROI=(1440,440,1520,500)` and `TABLE_DETECT_ROI=(980,340,1240,450)` are the compact patches validated for scale/table signals; `SCALE_ROI=(1417,464,1614,670)` / `TABLE_ROI=(1148,279,1416,677)` are the full-size overlay boxes used by the browser labeler/calibrator. Do not swap them — using overlay boxes as detector regions causes scale drift and misses.

## Repository Layout

```
blanket-tracker/
├── index.html                       # live dashboard (generated, all 3 cameras)
├── generate_unified_dashboard.py    # unified 3-tab generator → writes index.html
├── run_full_day_v6_parallel.py      # CH27 parallel full-day runner (production)
├── run_full_day.py                  # sequential multi-camera batch runner (CH19/CH21/CH27 v11)
├── live_counter.py                  # live counting from a camera stream (all 3 cameras)
├── test_live_counter.py             # checks live_counter.py on Mac, Windows or Linux
├── compare_ground_truth.py          # CH21 GT comparison helper (1 hr timestamps)
├── discover_rois.py                 # ROI discovery helper
├── train_table_detector.py          # early table detector experiment
├── PROJECT_NOTES.md                 # detailed version history + technical notes
├── cutting/                         # CH19 — slide_grid.py (production), cutting_counter.py + cutting_fullday*.json + NVR videos
├── passing/                         # CH21 — blanket_counter.py, train_pass_classifier.py,
│                                    #   throw_grid.py (production), gt_labeler_web.py, roi_calibrator_web.py, clips/ (8 clips, 3 labeled)
└── taping/                          # CH27 — taping_counter.py, train_taping_classifier.py,
                                     #   train_load_model*.py, eval_parallel.py, gt_labeler_web.py,
                                     #   gt_clips/ (20 labeled clips), models + metadata, NVR videos
```

Video source files and large output JSONs are local-only (see `.gitignore`).

## Usage

**Process CH27 full day (production):**
```bash
python3 taping/motion_grid.py day       # writes taping/taping_fullday_motion_grid_v14.json (dashboard input)
python3 run_full_day_v6_parallel.py     # backup model: writes taping/taping_fullday_v11.json
```

**Process CH21 full day:**
```bash
python3 passing/throw_grid.py day       # writes passing/passing_fullday_throw_grid.json (dashboard counts)
python3 run_ch21_parallel.py            # backup counter + scale/table signal: writes passing/blanket_fullday.json
```

**Process CH19 full day:**
```bash
python3 cutting/slide_grid.py day       # writes cutting/cutting_fullday_slide_grid.json (dashboard counts)
```

**Process CH19 + CH21 + CH27 sequentially (backup counters):**
```bash
python3 run_full_day.py                 # all cameras, CH27 defaults to v11
python3 run_full_day.py --ch19-only     # cutting only
python3 run_full_day.py --ch21-only     # passing only
python3 run_full_day.py --ch27-only     # taping only (v11)
```

**Single video:**
```bash
python3 cutting/cutting_counter.py /path/to/ch19_video.mp4 --output cut.json
python3 passing/blanket_counter.py /path/to/ch21_video.mp4 --output pass.json
python3 taping/taping_counter.py /path/to/ch27_video.mp4 --output taping.json   # default v11
python3 taping/taping_counter.py video.mp4 --version v1 --frame-step 2          # legacy
```

**Live counting (one process per camera):**
```bash
export CH21_SOURCE='rtsp://...'         # the camera's 1920x1080 main stream; also CH19_SOURCE, CH27_SOURCE
python3 live_counter.py ch21            # counts to live/ch21_<date>.jsonl, Ctrl-C to stop
python3 live_counter.py ch21 FILE.mp4   # replay a recording (prints only)
```
Same models as the full-day counters; each event is reported about 10–15 s after it happens. It reconnects after a drop or freeze, but nothing is counted while the stream is down. Not yet tried on a real camera.

**Live counts on the dashboard:** on the same computer, run this in the project folder and open http://localhost:8765
```bash
python3 -m http.server 8765 --bind 127.0.0.1
```
A "Live today" panel appears once a counter receives video and updates every 5 seconds. The public GitHub page does not show it: live counts stay on that computer.

On Windows, in PowerShell:
```powershell
winget install Python.Python.3.12
winget install Gyan.FFmpeg              # then open a new PowerShell window
pip install opencv-python numpy xgboost scikit-learn scipy
python test_live_counter.py             # about 3 minutes, must end with ALL OK
$env:CH21_SOURCE = 'rtsp://...'
python live_counter.py ch21
```
Stop with Ctrl-C; closing the window can lose the last few events. Set Windows to never sleep. If xgboost fails to load, install the Microsoft Visual C++ Redistributable (x64).

**Regenerate dashboard:**
```bash
python3 generate_unified_dashboard.py   # reads the fullday JSONs, writes index.html
```
Inputs: `cutting/cutting_fullday_slide_grid.json` (counts; for the backup counter set env `CH19_JSON=cutting/cutting_fullday.json`), `cutting/cutting_fullday.json` (brightness signal), `passing/passing_fullday_throw_grid.json` (counts; for the backup counter set env `CH21_JSON=passing/blanket_fullday.json`), `passing/blanket_fullday.json` (scale/table signal), `taping/taping_fullday_motion_grid_v14.json` (for the backup model set env `CH27_JSON=taping/taping_fullday_v11.json`). Commit + push `index.html` to deploy on GitHub Pages.

**CH27 evaluation (20 GT clips):**
```bash
cd taping && python3 eval_parallel.py --version v11
```

**CH27 training:**
```bash
cd taping
python3 train_taping_classifier.py --per-table --classifier xgb           # toss models
python3 train_taping_classifier.py --per-table --classifier xgb --load-model  # load models
```

**Ground-truth labeling (browser-based; writes `<clip>.labels.json` next to video):**
```bash
# CH27 (port 8785): 20 labeled 5-min clips in taping/gt_clips/
cd taping && python3 gt_labeler_web.py gt_clips/gt_clip1_morning.mp4

# CH21 (port 8787): 8 clips in passing/clips/, 3 labeled (1105_1110, 1115_1120, 1130_1135)
cd passing && python3 gt_labeler_web.py clips/1105_1110.mp4
```
CH27 keys: ←/→ step frame · Shift+←/→ 1 s · Space play · Tab/T table · A load · D toss · Enter note · Backspace delete · Cmd+S save · Cmd+Z undo · R ROI overlay.
CH21 keys: A=load · D=scale · Z=left_throw · C=right_throw · Cmd+S save.
See `taping/gt_clips/MEMORY.md` for the labeling convention.

**CH21 ROI calibrator:**
```bash
cd passing && python3 roi_calibrator_web.py "Passing Full Vid 9hr/NVR_ch21_...mp4"   # port 8781
```

## Requirements

```bash
pip install opencv-python numpy xgboost scikit-learn joblib
```

## Dashboard

Single self-contained HTML with embedded data — no server needed. Three tabs (CH27 · CH21 · CH19), dark theme, Canvas API charts: KPI cards, hourly/segment tables, cumulative timelines, signal charts, duration/confidence/interval distributions. Hosted on GitHub Pages (`index.html`).

## Key Learnings

- **Derivative/texture detection beats absolute thresholds**: blanket color and lighting vary widely; change signals are consistent.
- **Hysteresis prevents chattering**; physics-based min-duration/min-gap filters reject noise.
- **Multi-scale catches different work phases** (CH19: 4-worker cuts vs 2-worker scissors).
- **Learned pulse classifiers beat hand thresholds** where signal is subtle (CH27 F1 0.61 → 0.968).
- **Post-processing matters as much as the model**: several CH27 bugs (cooldown overwrite, inverted override, NMS order, version gate) each cost ~0.003–0.005 F1.
- **Evaluation must match production config**: CH27's 0.968 is in-sample on the 20 training clips; per-clip CV is ~0.88–0.90. Always check held-out/generalization before trusting a number.
- **Cross-camera sanity checks** catch silent failures (e.g. CH19 v6 running ~2× plausible passing throughput).
