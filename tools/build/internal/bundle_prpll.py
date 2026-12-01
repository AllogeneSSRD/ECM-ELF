"""Bundle the pinned PRPLL kernel sources for the native Stage1 planner."""
from pathlib import Path
import json
import sys


def emit(out, name, files):
    out.write(f"static const std::vector<const char*> {name}_names{{\n")
    for file in files:
        out.write(f"    {json.dumps(file.name)},\n")
    out.write(f"}};\nstatic const std::vector<const char*> {name}_sources{{\n")
    for file in files:
        for line in file.read_text(encoding="utf-8").splitlines(keepends=True):
            out.write(f'    R"ecmprpll({line})ecmprpll"\n')
        out.write("    ,\n")
    out.write("};\n")


target, root = map(Path, sys.argv[1:])
with target.open("w", encoding="utf-8", newline="\n") as bundle:
    bundle.write("// Generated from the pinned PRPLL sources.\n#include <vector>\n")
    emit(bundle, "cl", sorted((root / "cuda").glob("*.cuh")) + sorted((root / "cl").glob("*.cl")))
    emit(bundle, "gcd", sorted((root / "cl/gcd").glob("*.cl")))
    for prefix, name in (("Cl", "cl"), ("GcdCl", "gcd")):
        bundle.write(f"const std::vector<const char*>& get{prefix}FileNames() {{ return {name}_names; }}\n")
        bundle.write(f"const std::vector<const char*>& get{prefix}Files() {{ return {name}_sources; }}\n")
