#!/usr/bin/env python3
"""Regenerate tracked mp_addsub ASM benchmarks. Use generate_opencl.py for PARAM3 and manual unroll."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from paths import MP_GEN, ROOT

# Generator scripts live next to this driver (tools/gen); the repo root is two
# levels up. Keep these derived from __file__ so the driver works from any CWD.
GEN = Path(__file__).resolve().parent

SCRIPTS = [
    "gen_mp_addmod_asm_block16.py",
    "gen_mp_addmod_asm_block32.py",
    "gen_mp_addmod_asm_block64.py",
    "gen_mp_submod_asm_block32.py",
    "gen_mp_submod_asm_block64.py",
    "gen_mp_addmod_asm_fused.py",
    "gen_mp_submod_asm_fused.py",
]


def main() -> None:
    MP_GEN.mkdir(parents=True, exist_ok=True)

    for name in SCRIPTS:
        path = GEN / name
        print(f"running {name}...")
        subprocess.check_call([sys.executable, str(path)], cwd=str(ROOT))
    print("done.")


if __name__ == "__main__":
    main()
