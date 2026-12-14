"""Canonical paths for mp_addsub OpenCL kernels and generators."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KERNELS = ROOT / "kernels/opencl/bench"
MP_ADDSUB = KERNELS / "mp_addsub"
MP_GEN = MP_ADDSUB / "generated"
