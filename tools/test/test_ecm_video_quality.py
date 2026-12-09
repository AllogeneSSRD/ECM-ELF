"""Regression checks for thin colored lines in ECM progress videos."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageStat

ROOT = Path(__file__).resolve().parents[2]
RENDER = ROOT / "tools" / "ecm_report" / "render_ecm_video.py"
FFMPEG = os.environ.get("ECM_TEST_FFMPEG") or shutil.which("ffmpeg")


@unittest.skipUnless(FFMPEG, "FFmpeg is required to check encoded pixels")
class ECMVideoQualityTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data" / "experiments"
        scratch.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=scratch)
        self.root = Path(temporary.name)
        self.addCleanup(temporary.cleanup)
        self.frames = self.root / "overlay"
        self.frames.mkdir()
        (self.frames / "frames.json").write_text(
            '{"start": "2026-12-08", "end": "2026-12-08"}', encoding="utf-8",
        )

    def encode_and_decode(self, original: Image.Image, *flags: str) -> Image.Image:
        original.save(self.frames / "20261208.png")
        output = self.root / "overlay.mp4"
        result = subprocess.run(
            [sys.executable, str(RENDER), str(self.frames), "--ffmpeg", FFMPEG, *flags],
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", errors="replace"))
        png = subprocess.check_output([
            FFMPEG, "-v", "error", "-i", str(output), "-frames:v", "1",
            "-c:v", "png", "-f", "image2pipe", "-",
        ])
        with Image.open(io.BytesIO(png)) as decoded:
            return decoded.convert("RGB")

    def test_default_retains_single_pixel_colors(self):
        original = Image.new("RGB", (96, 48), "white")
        draw = ImageDraw.Draw(original)
        peaks = [(11, "#ec3838"), (12, "#00cc00"), (17, "#ec3838"), (24, "#00cc00")]
        for x, color in peaks:
            draw.line((x, 4, x, 42), fill=color)

        decoded = self.encode_and_decode(original)
        self.assertEqual(decoded.size, (192, 96))
        reduced = decoded.resize(original.size, Image.Resampling.BOX)
        for x, _ in peaks:
            strip = (x, 8, x + 1, 38)
            error = ImageChops.difference(original.crop(strip), reduced.crop(strip))
            self.assertLess(sum(ImageStat.Stat(error).mean) / 3, 8)

    def test_lossless_preserves_rgb_at_odd_dimensions(self):
        original = Image.new("RGB", (97, 49), "white")
        draw = ImageDraw.Draw(original)
        draw.line((32, 0, 32, 48), fill="#ec3838")
        draw.line((33, 1, 33, 47), fill="#00cc00")
        decoded = self.encode_and_decode(original, "--quality", "lossless")
        self.assertEqual(decoded.size, original.size)
        self.assertEqual(decoded.tobytes(), original.tobytes())

    def test_compact_and_wide_sharp_keep_native_dimensions(self):
        for width, flags in ((97, ("--quality", "compact")), (1921, ())):
            with self.subTest(width=width, flags=flags):
                original = Image.new("RGB", (width, 49), "white")
                decoded = self.encode_and_decode(original, *flags)
                self.assertEqual(decoded.size, (width + 1, 50))


if __name__ == "__main__":
    unittest.main()
