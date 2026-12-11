"""Bundle the pinned PRPLL kernel sources for the native Stage1 planner."""
from pathlib import Path
import json
import sys


def emit(out, name, files, guard_opencl_headers):
    out.write(f"static const std::vector<const char*> {name}_names{{\n")
    for file in files:
        out.write(f"    {json.dumps(file.name)},\n")
    out.write(f"}};\nstatic const std::vector<const char*> {name}_sources{{\n")
    for file in files:
        source = file.read_text(encoding="utf-8")
        if guard_opencl_headers and file.suffix == ".cl" and "#pragma once\n" in source:
            # Adreno virtual headers passed to clCompileProgram have no FileEntry
            # for the driver's pragma-once handler.
            guard = "ECM_PRPLL_EMBEDDED_" + file.stem.upper()
            source = source.replace("#pragma once\n", f"#ifndef {guard}\n#define {guard}\n", 1)
            source += f"\n#endif // {guard}\n"
        for line in source.splitlines(keepends=True):
            out.write(f'    R"ecmprpll({line})ecmprpll"\n')
        out.write("    ,\n")
    out.write("};\n")


target, root = map(Path, sys.argv[1:3])
guard_opencl_headers = "--guard-opencl-headers" in sys.argv[3:]
with target.open("w", encoding="utf-8", newline="\n") as bundle:
    bundle.write("// Generated from the pinned PRPLL sources.\n#include <vector>\n")
    emit(bundle, "cl", sorted((root / "cuda").glob("*.cuh")) + sorted((root / "cl").glob("*.cl")),
         guard_opencl_headers)
    emit(bundle, "gcd", sorted((root / "cl/gcd").glob("*.cl")), guard_opencl_headers)
    for prefix, name in (("Cl", "cl"), ("GcdCl", "gcd")):
        bundle.write(f"const std::vector<const char*>& get{prefix}FileNames() {{ return {name}_names; }}\n")
        bundle.write(f"const std::vector<const char*>& get{prefix}Files() {{ return {name}_sources; }}\n")
