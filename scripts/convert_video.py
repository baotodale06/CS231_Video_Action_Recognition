"""Convert a video to H.264/AAC MP4 using ffmpeg."""

import argparse
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Source video")
    parser.add_argument("output", type=Path, help="Destination MP4 file")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Source video does not exist: {args.input}")
    if args.output.exists():
        parser.error(f"Destination already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-nostdin", "-n", "-i", str(args.input),
         "-vcodec", "libx264", "-acodec", "aac", str(args.output)],
        check=True,
    )
    print(f"Converted: {args.input} -> {args.output}")


if __name__ == "__main__":
    main()
