"""Extract all HMDB51 frames as high-quality JPEGs without resizing.

Run with: python3 scripts/extract_hmdb51_frames.py
Completed videos are recorded in a manifest so interrupted runs can resume.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


def extract(video, source, destination):
    relative = video.relative_to(source)
    target = destination / relative.with_suffix("")
    if target.exists():
        raise RuntimeError(f"Unrecorded output exists; inspect before retrying: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".extract-", dir=target.parent))
    try:
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
             "-threads", "1", "-noautorotate", "-i", str(video),
             "-map", "0:v:0", "-an", "-sn", "-dn", "-fps_mode", "passthrough",
             "-c:v", "mjpeg", "-threads", "1", "-q:v", "2",
             "-start_number", "1", str(staging / "%06d.jpg")],
            capture_output=True, text=True,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.strip())
        frames = sorted(staging.glob("*.jpg"))
        if not frames or any(f.name != f"{i:06d}.jpg" or f.stat().st_size == 0
                             for i, f in enumerate(frames, 1)):
            raise RuntimeError(f"Empty or invalid frame sequence: {video}")
        byte_count = sum(f.stat().st_size for f in frames)
        staging.rename(target)
        stat = video.stat()
        return {"video": relative.as_posix(), "frames": len(frames),
                "bytes": byte_count, "source_size": stat.st_size,
                "source_mtime_ns": stat.st_mtime_ns,
                "decoder_messages": result.stderr.strip()}
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--source", type=Path, default=project_root / "data/hmdb51")
    parser.add_argument("--destination", type=Path, default=project_root / "data/hmdb51_frames")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not shutil.which("ffmpeg"):
        parser.error("ffmpeg is required")
    if args.workers < 1:
        parser.error("--workers must be positive")
    videos = sorted(args.source.glob("*/*.avi"))
    if not videos:
        parser.error(f"No AVI videos found in {args.source}")
    manifest = args.destination.with_name(args.destination.name + "_manifest.jsonl")
    completed = {}
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            record = json.loads(line)
            completed[record["video"]] = record
    pending = []
    total_frames = 0
    for video in videos:
        relative = video.relative_to(args.source)
        record = completed.get(relative.as_posix())
        target = args.destination / relative.with_suffix("")
        if record and target.is_dir():
            stat = video.stat()
            if (stat.st_size != record["source_size"] or
                    stat.st_mtime_ns != record["source_mtime_ns"] or
                    sum(1 for _ in target.glob("*.jpg")) != record["frames"]):
                raise RuntimeError(f"Source or extracted frames changed: {video}")
            total_frames += record["frames"]
        else:
            pending.append(video)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    done = len(videos) - len(pending)
    failures = []
    start = time.monotonic()
    print(f"Videos: {len(videos)}; already completed: {done}; pending: {len(pending)}", flush=True)
    with manifest.open("a", buffering=1) as log, ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(extract, v, args.source, args.destination): v for v in pending}
        for job in as_completed(jobs):
            video = jobs[job]
            try:
                record = job.result()
                log.write(json.dumps(record) + "\n")
                total_frames += record["frames"]
                done += 1
            except Exception as error:
                failures.append({"video": str(video), "error": str(error)})
                print(f"FAILED {video}: {error}", flush=True)
            if (done + len(failures)) % 100 == 0 or done + len(failures) == len(videos):
                print(f"{done}/{len(videos)} completed; {total_frames:,} frames; "
                      f"{len(failures)} failures; {time.monotonic() - start:.0f}s", flush=True)
    if failures:
        print(json.dumps(failures, indent=2), flush=True)
        raise SystemExit(1)
    print(f"Finished: {done} videos, {total_frames:,} frames. Manifest: {manifest}", flush=True)


if __name__ == "__main__":
    main()
