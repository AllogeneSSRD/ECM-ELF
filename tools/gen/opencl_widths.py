"""Shared fixed-width PARAM3 operator families (also consumed by the C++ registry)."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
RESOURCES = ROOT / "src/opencl/resources"


def load_widths():
    widths = []
    for line in (ROOT / "src/opencl/arithmetic/widths.def").read_text(encoding="ascii").splitlines():
        if not line or line.startswith("//"):
            continue
        match = re.fullmatch(r"ECM_WIDTH\((\d+), \d+, \d+, \d+\)", line)
        if not match:
            raise ValueError(f"Unexpected operator definition: {line}")
        bits = int(match[1])
        if bits <= 128 or bits % 32 or (widths and bits <= widths[-1]):
            raise ValueError(f"Invalid or unordered operator width: {bits}")
        widths.append(bits)
    if not widths:
        raise ValueError("Missing OpenCL operator widths")
    return tuple(widths)


WIDTHS = load_widths()
