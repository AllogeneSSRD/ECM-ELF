"""Ship the same verified Fat GMP inputs for GUI, diagnostics and release builds."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/build'))
from gmp.build import ARCHIVE, MANIFEST, RECIPE, verify


def distribution(prefix):
    prefix = Path(prefix).resolve()
    verify(prefix)
    share = prefix / 'share/gmp'
    files = [(share / ARCHIVE, 'third_party/gmp/' + ARCHIVE),
             (prefix / MANIFEST, 'build-dependencies/gmp/fat.json')]
    files.extend((ROOT / 'tools/build/gmp' / n, 'tools/build/gmp/' + n) for n in RECIPE)
    licenses = [(share / 'COPYING.LESSERv3', 'GMP-LGPL-3.0.txt'),
                (share / 'COPYINGv3', 'GMP-GPL-3.0.txt'),
                (share / 'README', 'GMP-README.txt'),
                (ROOT / 'tools/build/gmp/VCPKG-LICENSE.txt', 'GMP-vcpkg-MIT.txt')]
    return files, licenses
