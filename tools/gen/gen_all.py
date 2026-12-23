#!/usr/bin/env python3
"""Regenerate tracked mp_addsub ASM benchmarks. Use generate_opencl.py for PARAM3 and manual unroll."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from mp_asm_block_gen import write_add_block_file, write_sub_block_file
from paths import MP_GEN, ROOT

# Generator scripts live next to this driver (tools/gen); the repo root is two
# levels up. Keep these derived from __file__ so the driver works from any CWD.
GEN = Path(__file__).resolve().parent

# The generator labels are part of the frozen benchmark text. Keep them stable
# even when an individual task no longer needs a separate Python entry point.
BLOCKS = {
    "addmod_asm_block64": (write_add_block_file, 64, "asm_block64.cl"),
    "submod_asm_block32": (write_sub_block_file, 32, "asm_sub_block32.cl"),
    "submod_asm_block64": (write_sub_block_file, 64, "asm_sub_block64.cl"),
}
TASKS = ("addmod_asm_block16", "addmod_asm_block32", *BLOCKS, "addmod_asm_fused", "submod_asm_fused")


def generate(task: str) -> None:
    name = f"gen_mp_{task}.py"
    print(f"Generating {task}", flush=True)
    if task in BLOCKS:
        emit, width, filename = BLOCKS[task]
        emit(MP_GEN / filename, width, name)
    else:
        subprocess.check_call([sys.executable, str(GEN / name)], cwd=ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, help="Generate one benchmark instead of the complete set")
    args = parser.parse_args()
    MP_GEN.mkdir(parents=True, exist_ok=True)
    for task in (args.task,) if args.task else TASKS:
        generate(task)


if __name__ == "__main__":
    main()
