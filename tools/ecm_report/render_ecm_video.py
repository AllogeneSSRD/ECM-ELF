#!/usr/bin/env python3
"""Encode a completed directory of daily ECM PNGs as an H.264 MP4."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from datetime import date, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile


PAD_TO_EVEN = "pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:white"
SHARP_SCALE = "if(lte(iw,1920)*lte(ih,1080),2,1)"
# Replicate source pixels in RGB before converting them to subsampled chroma.
SHARP_FILTER = (
    f"scale=w='iw*{SHARP_SCALE}':h='ih*{SHARP_SCALE}':flags=neighbor,"
    f"format=rgb24,{PAD_TO_EVEN},format=yuv420p"
)
QUALITY_OPTIONS = {
    "sharp": ("-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-vf", SHARP_FILTER),
    "compact": ("-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-vf", PAD_TO_EVEN),
    "lossless": ("-c:v", "libx264rgb", "-crf", "0", "-pix_fmt", "rgb24"),
}


def read_frame_manifest(directory: Path) -> bytes:
    manifest = directory / "frames.json"
    try:
        return manifest.read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(f"no completed frame sequence (missing {manifest})") from exc


def frame_paths(directory: Path, manifest: bytes) -> list[Path]:
    metadata = json.loads(manifest)
    first = date.fromisoformat(metadata["start"])
    last = date.fromisoformat(metadata["end"])
    if last < first:
        raise ValueError(f"invalid date range in {directory / 'frames.json'}")
    paths = []
    for offset in range((last - first).days + 1):
        day = first + timedelta(days=offset)
        path = directory / f"{day:%Y%m%d}.png"
        if not path.is_file():
            raise ValueError(f"missing frame: {path}")
        paths.append(path)
    return paths


def render(directory: Path, output: Path, fps: float, ffmpeg: str, *, quality: str = "sharp") -> int:
    manifest = read_frame_manifest(directory)
    frames = frame_paths(directory, manifest)
    quality_options = QUALITY_OPTIONS[quality]
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".mp4", delete=False) as handle:
        temporary = Path(handle.name)
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror", "-y",
        "-f", "image2pipe", "-framerate", str(fps), "-c:v", "png", "-i", "pipe:0",
        "-frames:v", str(len(frames)), "-an", "-preset", "veryfast", *quality_options,
        "-movflags", "+faststart", str(temporary),
    ]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                with encoder.stdin as destination:
                    for path in frames:
                        with path.open("rb") as source:
                            shutil.copyfileobj(source, destination)
            except BrokenPipeError as exc:
                raise RuntimeError("FFmpeg stopped while reading the PNG sequence") from exc
            if encoder.wait() != 0:
                raise RuntimeError(f"FFmpeg exited with status {encoder.returncode}")
        if read_frame_manifest(directory) != manifest:
            raise RuntimeError(f"frames were regenerated during encoding: {directory}")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return len(frames)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames_dir", type=Path, help="directory containing frames.json and daily PNGs")
    parser.add_argument("--out", type=Path, help="output MP4 (default: beside the frame directory)")
    parser.add_argument("--fps", type=float, default=6, help="calendar days per second of video (default: 6)")
    parser.add_argument(
        "--quality", choices=QUALITY_OPTIONS, default="sharp",
        help="sharp for thin lines (default), compact at native size, or pixel-exact RGB lossless",
    )
    parser.add_argument("--ffmpeg", help="FFmpeg executable (default: ffmpeg on PATH)")
    args = parser.parse_args()
    if not math.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be finite and positive")
    directory = args.frames_dir.resolve()
    output = args.out or directory.parent / f"{directory.name}.mp4"
    if output.suffix.lower() != ".mp4":
        parser.error("--out must be an .mp4 file")

    try:
        ffmpeg = args.ffmpeg or shutil.which("ffmpeg")
        if not ffmpeg:
            raise ValueError("FFmpeg not found on PATH. Pass --ffmpeg PATH to an FFmpeg executable.")
        count = render(directory, output, args.fps, ffmpeg, quality=args.quality)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    print(f"Wrote {output} ({count} frames at {args.fps:g} fps, {args.quality})")


if __name__ == "__main__":
    main()
