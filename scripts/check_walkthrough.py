"""Decode the baseline recording and sample each chapter for visual review."""

import argparse
import hashlib
import subprocess
from pathlib import Path

# Sample after each transition, including both handover formats and the benchmark.
CUES = (8, 31, 79, 109, 150, 173, 191, 224, 235, 242, 267, 293)


def verify(video: Path, ffmpeg: str, sheet: Path) -> None:
    if sheet.exists():
        raise FileExistsError(f"Choose a new path for the review sheet: {sheet}")
    sheet.parent.mkdir(parents=True, exist_ok=True)
    # Playwright WebM files can lack duration metadata. Decode the full video
    # stream and read the last output timestamp instead of trusting its header.
    result = subprocess.run([
        ffmpeg, "-nostdin", "-v", "error", "-xerror", "-progress", "pipe:1",
        "-i", str(video), "-map", "0:v:0", "-f", "null", "-",
    ], check=True, capture_output=True, text=True)
    progress = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    seconds = int(progress["out_time_us"]) / 1_000_000
    if progress["progress"] != "end" or not 298 <= seconds <= 302:
        raise ValueError(f"Expected a five-minute walkthrough, decoded {seconds:.2f}s")

    # Use one frame per second so the selection works across recording rates.
    samples = "+".join(f"eq(n\\,{second})" for second in CUES)
    subprocess.run([
        ffmpeg, "-nostdin", "-v", "error", "-xerror", "-n", "-i", str(video),
        "-vf", f"fps=1,select={samples},scale=480:270,tile=3x4",
        "-frames:v", "1", "-update", "1", str(sheet),
    ], check=True)
    if not sheet.is_file() or not sheet.stat().st_size:
        raise RuntimeError("No chapter sheet generated")
    with video.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    print(f"Decoded {seconds:.2f}s | {progress['frame']} frames | SHA-256 {digest}")
    print(f"Sampled seconds {CUES} for captions, images and exports.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg", help="Path to an FFmpeg executable")
    args = parser.parse_args()
    sheet = args.video.with_suffix(".chapters.png")
    verify(args.video, args.ffmpeg, sheet)
    print(f"Inspect {sheet}")


if __name__ == "__main__":
    main()
