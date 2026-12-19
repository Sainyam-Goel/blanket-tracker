#!/usr/bin/env python3
"""Parallel CH21 full-day run — processes all NVR segments in parallel, merges with offsets."""
import contextlib
import io
import json
import os
import sys
import time
from datetime import datetime
from multiprocessing import Pool, cpu_count
from pathlib import Path

BASE = Path(__file__).parent
VIDEO_DIR = BASE / "passing" / "Passing Full Vid 9hr"
OUT = BASE / "passing" / "blanket_fullday.json"


def list_videos():
    if not VIDEO_DIR.exists():
        return []
    return sorted(VIDEO_DIR.glob("NVR_*.mp4"), key=lambda p: p.name)


def process_segment(args):
    i, video_path = args
    sys.path.insert(0, str(BASE / "passing"))
    from blanket_counter import BlanketCounter

    t0 = time.time()
    counter = BlanketCounter(source=str(video_path))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = counter.run()
    elapsed = time.time() - t0
    r = result["results"]
    print(f"[seg {i}] {video_path.name}: {r['accepted']} accepted / "
          f"{r['rejected']} rejected in {elapsed:.0f}s", flush=True)
    return {"segment": i, "video": str(video_path), "elapsed": elapsed, "result": result}


def main():
    videos = list_videos()
    if not videos:
        print(f"No videos found in {VIDEO_DIR}")
        return
    workers = int(os.environ.get("CH21_WORKERS", min(cpu_count(), len(videos), 6)))
    workers = max(1, min(workers, len(videos)))
    print(f"Running {len(videos)} CH21 segments with {workers} parallel workers...\n", flush=True)

    with Pool(workers) as pool:
        results = pool.map(process_segment, list(enumerate(videos)))
    results.sort(key=lambda r: r["segment"])

    all_results = []
    total_duration = 0.0
    total_processing = 0.0
    for r in results:
        res = r["result"]
        res["time_offset_sec"] = round(total_duration, 2)
        res["segment_index"] = r["segment"]
        for evt in res.get("events", []):
            evt["time_sec"] = round(evt["time_sec"] + total_duration, 2)
        for fd in res.get("frames", []):
            fd["time_sec"] = round(fd["time_sec"] + total_duration, 2)
        total_duration += res.get("video_info", {}).get("duration_sec", 0)
        total_processing += r["elapsed"]
        all_results.append(res)

    total_accepted = sum(r["results"]["accepted"] for r in all_results)
    total_rejected = sum(r["results"]["rejected"] for r in all_results)
    total_blankets = sum(r["results"]["total_blankets"] for r in all_results)
    total_weighed = sum(r["results"]["blankets_weighed"] for r in all_results)
    all_events = []
    for r in all_results:
        all_events.extend(r.get("events", []))
    table_off_count = sum(1 for e in all_events if e.get("type") == "table_blanket_off")

    merged = {
        "generated_at": datetime.now().isoformat(),
        "metadata": {
            "type": "full_day",
            "total_videos": len(videos),
            "video_files": [os.path.basename(r["video"]) for r in results],
            "duration_sec": round(total_duration, 2),
            "processing_time_sec": round(total_processing, 2),
        },
        "videos": all_results,
        "total_blankets_weighed": total_weighed,
        "total_accepted": total_accepted,
        "total_rejected": total_rejected,
        "total_blankets": total_blankets,
        "total_table_blanket_off": table_off_count,
    }

    OUT.write_text(json.dumps(merged, indent=2))
    print(f"\nSaved {OUT}")
    print(f"Duration: {total_duration / 3600:.2f} hrs | Accepted: {total_accepted} | "
          f"Rejected: {total_rejected} | Total: {total_blankets} | "
          f"Reject rate: {100 * total_rejected / max(1, total_blankets):.1f}%")


if __name__ == "__main__":
    main()
