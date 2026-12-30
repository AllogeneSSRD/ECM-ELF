"""Reuse a completed local deployment only while its inputs and installed bytes match."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from verify_local_payload import check_payload, sha256


ROOT = Path(__file__).resolve().parents[3]
OUTPUTS = {"cpu": "ecm.exe", "gwnum": "gwnum.dll", "opencl": "ecm_opencl.dll",
           "cuda": "ecm_cuda.dll", "gui_v2": "ecm_gui_v2.exe", "gui_v3": "ecm_gui_v3.exe"}
ENVIRONMENT = ("CL", "_CL_", "LINK", "_LINK_", "INCLUDE", "LIB", "LIBPATH", "PATH",
               "CFLAGS", "CXXFLAGS", "LDFLAGS", "CUDAFLAGS", "CUDA_PATH", "WindowsSDKVersion",
               "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "CMAKE_PREFIX_PATH", "CMAKE_TOOLCHAIN_FILE")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fail_scan(error):
    raise error


def tree(folder):
    for base, dirs, files in os.walk(folder, onerror=fail_scan):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
        for name in files:
            yield Path(base) / name


def inputs(root, components):
    # Include untracked/generated inputs, including added and removed files.
    # Never scan the work directory, local queues or developer-only scripts.
    for name in ("CMakeLists.txt", "LICENSE", "test/diagnostics/diagnostics_probe.cpp",
                 "docs/ECM_TOML_REFERENCE.en.md", "docs/ECM_TOML_REFERENCE.zh-CN.md"):
        yield root / name
    for name in ("src", "include", "config", "kernels", "tools/build/internal", "tools/build/gwnum",
                 "tools/packaging", "tools/gen", "third_party/prpll", "tools/build/gmp", ".refactor/gmp-ecm"):
        yield from tree(root / name)
    yield from (root / "tools/build").glob("*.ps1")
    pari = root / "third_party/pari-2.17.3"
    yield pari / "provenance.json"
    for name in read_json(pari / "provenance.json")["sha256"]:
        yield pari / name
    gw = root / ".refactor/p95v3106b01.source/gwnum"
    yield from gw.glob("*.h")
    yield gw / "gwnum64.lib"
    yield gw / "polymult64.lib"
    prefixes = set()
    for name, folder in components.items():
        profile = folder / "profile.json"
        yield profile
        fields = read_json(profile)["fields"]
        prefix = Path(fields["gmp_root"])
        if prefix not in prefixes:
            prefixes.add(prefix)
            yield from tree(prefix)
        yield Path(fields["vcvars"])
        tools = Path(fields["compiler"]).parent
        for binary in ("link.exe", "nmake.exe", "c1xx.dll", "c2.dll", "dumpbin.exe"):
            yield tools / binary
        if name == "gui_v2":
            for relative in ("assets/gui_v2", "third_party/imgui", "third_party/imgui_vulkan",
                             "third_party/gui_v2_vulkan"):
                yield from tree(root / relative)
        if name == "gui_v3":
            sdk = Path(fields["webview_sdk"])
            yield from tree(sdk / "build/native/include")
            for relative in ("LICENSE.txt", "NOTICE.txt", "build/native/x64/WebView2Loader.dll",
                             "build/native/x64/WebView2Loader.dll.lib"):
                yield sdk / relative
        if name in ("gui_v2", "gui_v3"):
            ssl = Path(fields["openssl_root"])
            yield from tree(ssl / "include/openssl")
            for relative in ("bin/libcrypto-3-x64.dll", "bin/libssl-3-x64.dll", "share/openssl/copyright"):
                yield ssl / relative
        if name == "opencl":
            yield from tree(Path(fields["sdk/include"]) / "CL")
        if name == "cuda":
            yield from tree(root / "third_party/cgbn/include")
            toolkit = Path(fields["nvcc"]).parents[1]
            yield from tree(toolkit / "include")
            yield from (toolkit / "bin").rglob("nvrtc*64_*.dll")
            for library in ("cuda", "cudart", "cudart_static", "nvrtc"):
                yield toolkit / "lib/x64" / (library + ".lib")


def source_input(path):
    return path.suffix.lower() in {
        ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".hxx", ".inl", ".inc", ".def",
        ".cu", ".cuh", ".cl", ".asm", ".rc", ".cmake", ".in", ".js", ".css", ".html",
        ".xml", ".json", ".py", ".ttf", ".txt",
    }


def fingerprint(root, components, jobs):
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        revision = None  # A source archive can still build but cannot certify reuse.
    digest = hashlib.sha256(revision or b"")
    digest.update(json.dumps([sys.executable, sys.version]).encode())
    for key in ENVIRONMENT:
        digest.update(json.dumps([key, os.environ.get(key)]).encode())
    sources = {}
    paths = sorted(set(inputs(root, components)), key=str)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for path, value in zip(paths, pool.map(sha256, paths)):
            if source_input(path):
                sources[str(path)] = value
            else:
                digest.update(os.fsencode(path) + b"\0" + bytes.fromhex(value))
    return {"other": digest.hexdigest() if revision else None, "sources": sources}


def identity(snapshot):
    return hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()


def nmake_lines(path):
    # CMake may emit NMake recipes (including localized /showIncludes) in the
    # Windows ANSI code page even when compiler dependency files are UTF-8.
    data = path.read_bytes()
    try:
        return data.decode("utf-8-sig").splitlines()
    except UnicodeDecodeError:
        return data.decode("mbcs").splitlines()


def nmake_edges(folder):
    # build.make includes the translation unit and explicit OBJECT_DEPENDS.
    # The fresh MSVC .obj.d can be newer than compiler_depend.internal on a failed link.
    for make in folder.rglob("build.make"):
        for line in nmake_lines(make):
            target, sep, dep = line.partition(": ")
            if sep and not target.startswith("\t"):
                yield target.strip('"'), dep.strip('"')
    for depfile in folder.rglob("*.obj.d"):
        target = depfile.with_suffix("").relative_to(folder)
        for dep in nmake_lines(depfile):
            if dep.strip():
                yield target, dep.strip()


def ninja_edges(folder):
    # MSVC's Ninja deps log contains headers but omits the primary source.
    manifest = (folder / "build.ninja").read_text(encoding="utf-8")
    for line in manifest.splitlines():
        if line.startswith("build ") and ".obj: " in line:
            target, rule = line[6:].split(": ", 1)
            for part in re.findall(r"(?:\$[ :$]|[^ ])+", rule.split(" || ", 1)[0])[1:]:
                if part != "|":
                    yield target.replace("$ ", " "), re.sub(r"\$([ :$])", r"\1", part)
    if not (folder / ".ninja_deps").is_file():
        return
    ninja = read_json(folder / "profile.json")["fields"]["make_tool"]
    deps = subprocess.check_output([ninja, "-C", str(folder), "-t", "deps"], encoding="utf-8")
    target = ""
    for line in deps.splitlines():
        if not line.startswith("    "):
            target = line.partition(": #deps ")[0]
        elif target.endswith(".obj"):
            yield target, line.strip()


def affected_outputs(folder, changed):
    # Inspect dependency graphs only on a concurrent edit. Never interpret a
    # dependency file as permission to remove paths outside this object cache.
    folder = folder.resolve()
    edges = ninja_edges(folder) if (folder / "build.ninja").is_file() else nmake_edges(folder)

    def key(path):
        return os.path.normcase(os.path.normpath(os.path.join(folder, path)))

    affected = {key(path) for path in changed}
    objects = set()
    generated = {key("v3_assets/gui_v3_web.h"), key("v3_assets/gui_v3_fields.h")}
    consumers = set()
    # Web resources first regenerate the embedded headers, then their consumers.
    # The order of the build rules is not significant.
    for target, dependency in edges:
        source = key(dependency)
        if source in generated and str(target).endswith(".obj"):
            consumers.add(Path(key(target)))
        if source not in affected:
            continue
        output = Path(key(target))
        if str(output) in generated:
            affected.update(generated)
        elif output.suffix == ".obj":
            objects.add(output)
    if generated & affected:
        objects.update(consumers)
        objects.update(map(Path, generated))
    for output in sorted(objects):
        if not output.is_file():
            continue
        relative = output.resolve().relative_to(folder)
        in_target = any(part.lower() == "cmakefiles" and child.endswith(".dir")
                        for part, child in zip(relative.parts, relative.parts[1:]))
        if output.is_symlink() or (output.suffix == ".obj" and not in_target):
            raise ValueError(f"Unexpected local build output: {output}")
        yield output


def evidence(components, install, profile):
    receipt = install / "build-manifest.json"
    manifest = read_json(receipt)
    if (manifest["schema"] != 2 or manifest["complete"] is not True or manifest["component"] != profile or
            manifest["components"] != {k: str(v) for k, v in components.items()}):
        raise ValueError("incomplete or incompatible build manifest")
    expected = manifest["payload_sha256"]
    state = {"manifest": sha256(receipt)}
    if profile == "all" and sha256(install.parent / "local-build.json") != state["manifest"]:
        raise ValueError("local manifests disagree")
    for name, directory in components.items():
        image = OUTPUTS[name]
        if sha256(directory / image) != expected[image]:
            raise ValueError(f"component output changed: {image}")
        state[name] = sha256(directory / "CMakeCache.txt")
    for file in ("ecm.toml", "worktodo.txt"):
        if not (install / file).is_file():
            raise ValueError(f"missing {file}")
    return state, expected


def check_sources(before, components, jobs):
    snapshot = read_json(before)
    previous = snapshot["sources"]
    paths = sorted({p for p in inputs(ROOT, components) if source_input(p)}, key=str)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        current = dict(zip(map(str, paths), pool.map(sha256, paths)))
    changed = {p for p in previous.keys() | current.keys() if previous.get(p) != current.get(p)}
    if not changed:
        return 0
    for path in sorted(changed):
        print(f"Changed during local build: {path}")
    outputs = [path for folder in components.values() for path in affected_outputs(folder, changed)]
    for output in outputs:
        print(f"Invalidating {output}")
        output.unlink()
    snapshot["sources"] = current
    before.write_text(json.dumps(snapshot), encoding="ascii")
    return 4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("probe", "check", "record"))
    parser.add_argument("stage", type=Path)
    parser.add_argument("install", type=Path)
    parser.add_argument("--component", nargs=2, action="append", required=True)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    components = {key: Path(path) for key, path in args.component}
    marker = args.stage / "reuse.json"
    before = args.stage / "inputs-before.json"
    if args.action == "check":
        return check_sources(before, components, args.jobs)
    # The local build lock covers all passes. Only a completed, stable build
    # publishes a marker. Neither a failed build nor a probe is a cache hit.
    probe = args.action == "probe"
    snapshot = None
    try:
        snapshot = fingerprint(ROOT, components, args.jobs)
        if snapshot["other"] is None:
            raise ValueError("no Git revision")
        digest = identity(snapshot)
        if probe:
            if args.force or not marker.is_file():
                raise ValueError("forced build" if args.force else "no previous verified build")
            saved = read_json(marker)
            if saved["inputs"] != digest:
                raise ValueError("build inputs changed")
            state, expected = evidence(components, args.install, args.stage.name)
            if state != saved["state"]:
                raise ValueError("build evidence changed")
            check_payload(args.install, expected, args.jobs, 1, expected, quiet=True)
            print(f"Local {args.stage.name} unchanged: verified {len(expected)} installed files, skipping build and deployment.")
        else:
            if not before.is_file() or snapshot != read_json(before):
                raise ValueError("inputs changed during the build")
            state, _ = evidence(components, args.install, args.stage.name)
            temporary = marker.with_suffix(".tmp")
            temporary.write_text(json.dumps(dict(inputs=digest, state=state)), encoding="ascii")
            temporary.replace(marker)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        marker.unlink(missing_ok=True)
        if probe:
            if snapshot is None:
                print(f"Cannot snapshot local build inputs: {error}", file=sys.stderr)
                return 1
            before.write_text(json.dumps(snapshot), encoding="ascii")
        print(f"Local reuse unavailable: {error}")
        return 3 if probe else 0
    finally:
        if not probe:
            before.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
