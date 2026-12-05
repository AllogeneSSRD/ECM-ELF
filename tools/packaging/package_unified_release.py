"""Verify and publish the Windows host, GPU modules and optional worker runtimes."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from cuda_inspection_cache import InspectionCache, sha
from gmp_payload import distribution
from package_release import (ROOT, TARGETS, CONFIG_REFERENCES, GUI_TLS_FILES, SHARED_STAGE2_MODULES,
                             assert_outputs_available, compile_object, gui_identity, images, inspect_modules,
                             libecm_sources, read, release_paths, source_paths, stage1_module_labels,
                             stage2_catalog, verify_inputs, verify_stage2_membership, write_payload_archive,
                             write_release_sources)

sys.path.insert(0, str(ROOT / 'tools/build/internal'))
from verify_local_payload import inspect_images

GWNUM_ROOT = ROOT / '.refactor/p95v3106b01.source'
GWNUM_LIBS = tuple(GWNUM_ROOT / 'gwnum' / name for name in ('gwnum64.lib', 'polymult64.lib'))
BASE_PET_FILES = ('pet_ely.png', 'pet_ely.json', 'CLASSIC-ELY-NOTICE.md', 'ELYTerminal-LICENSE.txt')
THIRD_PARTY_LICENSES = {
    'licenses/GWNUM-GIMPS.txt': GWNUM_ROOT / 'license.txt',
    'licenses/PRPLL-GPL-3.0.txt': ROOT / 'third_party/prpll/LICENSE',
    'licenses/ImGui-MIT.txt': ROOT / 'third_party/imgui/LICENSE.txt',
    'licenses/Ely-Pet-MIT.txt': ROOT / 'third_party/gui_v2_pet/LICENSE',
    'licenses/Volk-MIT.txt': ROOT / 'third_party/gui_v2_vulkan/volk/LICENSE.md',
    'licenses/Vulkan-Headers-LICENSE.md': ROOT / 'third_party/gui_v2_vulkan/LICENSE.md',
}


def gwnum_sources():
    source_dir = GWNUM_ROOT / 'gwnum'
    text_suffixes = {'.asm', '.mac', '.inc', '.c', '.cpp', '.h', '.txt', '.bat', ''}
    return [GWNUM_ROOT / 'license.txt',
            *(path for path in source_dir.rglob('*') if path.is_file() and path.suffix.lower() in text_suffixes)]


def version():
    return re.search(r'version\[\]\s*=\s*"([0-9.]+)"',
                     (ROOT / 'include/ecm/platform/program_version.h').read_text())[1]


def file_set_digest(paths):
    pairs = [(str(path), sha(path)) for path in sorted(paths)]
    return hashlib.sha256(json.dumps(pairs).encode()).hexdigest()


def input_identity(plan):
    identity = {'project': file_set_digest({*source_paths(), ROOT / 'CMakeLists.txt'})}
    if plan['shared']:
        gmp_sources, gmp_licenses = distribution(plan['gmp'])
        paths = {path for path, _ in (*gmp_sources, *gmp_licenses)}
        paths.update(libecm_sources(ROOT / '.refactor/gmp-ecm'))
        paths.update(gwnum_sources())
        paths.update(THIRD_PARTY_LICENSES.values())
        paths.update(ROOT / 'assets/gui_v2' / name for name in BASE_PET_FILES)
        identity['distribution'] = file_set_digest(paths)
    return identity


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def verified_copy(source, target, expected=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    if expected is not None and sha(target).lower() != expected.lower():
        raise ValueError(f'Payload identity changed: {source}')


def cuda_payload(plan, profile, records):
    config = plan['cuda'][profile]
    cuda, build = Path(config['toolkit']), Path(config['build'])
    ptx, sass = TARGETS[profile]
    fields = read(build / 'profile.json')['fields']
    if (fields.get('role'), fields.get('layout'), fields.get('backend'), fields.get('architecture'),
        fields.get('ptx_architecture')) != ('release', 'backend-dll-v1', 'cuda', sass, ptx):
        raise ValueError(f'Wrong unified CUDA build profile: {profile}')
    cache_path = build / 'CMakeCache.txt'
    cmake = dict(re.findall(r'^([A-Z_0-9]+):[^=\n]+=([^\n]*)$', cache_path.read_text(encoding='utf-8'), re.M))
    expected = {'ECM_STAGE1_DLL_PILOT': 'ON', 'ECM_BUILD_CUDA_STAGE1_MODULE': 'ON', 'ECM_ENABLE_CUDA': 'OFF',
                'ECM_CUDA_FULL_BUILD': 'ON', 'ECM_CUDA_ENABLE_PRAC': 'ON', 'ECM_TIERS': '',
                'ECM_CUDA_ARCHITECTURES': sass + '-real', 'ECM_CUDA_PTX_ARCH': ptx}
    if any(cmake.get(key) != value for key, value in expected.items()):
        raise ValueError(f'Wrong CMake options for unified CUDA module: {profile}')
    nvrtc = sorted((build / 'cuda-module-runtime.txt').read_text().splitlines())
    expected_nvrtc = {'cu11.8': ('nvrtc64_112_0.dll', 'nvrtc-builtins64_118.dll'),
                      'cu12.6': ('nvrtc64_120_0.dll', 'nvrtc-builtins64_126.dll')}[profile]
    if nvrtc != sorted(expected_nvrtc):
        raise ValueError(f'Wrong NVRTC runtime pair for {profile}: {nvrtc}')
    for name in nvrtc:
        vendor = next(path for path in (cuda / 'bin').rglob(name) if path.is_file())
        if sha(build / name) != sha(vendor):
            raise ValueError(f'Wrong Toolkit DLL in the release build: {name}')
    binary = build / 'ecm_cuda.dll'
    cache = InspectionCache(records / 'cuobjdump-cache', cuda, force=plan['reinspect_cuda'])
    image = images(cuda, binary, ptx, sass, cache)
    stage1_report = records / f'{profile}.stage1.modules.json'
    image['stage1_modules_sha256'] = inspect_modules(cuda, build, 'stage1', stage1_report, cache)
    stage1 = read(stage1_report)['modules']
    if Counter(module['label'] for module in stage1) != stage1_module_labels(ROOT / 'src/cuda/dispatch/tiers.def'):
        raise ValueError('Incorrect Stage1 module membership in the unified backend')
    stage2_labels = SHARED_STAGE2_MODULES | {'arithmetic_kernels', 'transform_kernels'}
    stage2_objects = {}
    for unit in read(build / 'compile_commands.json'):
        source = Path(unit['file'])
        if source.suffix == '.cu' and source.stem in stage2_labels:
            obj = compile_object(unit)
            if 'ecm_cuda_module.dir' in obj.parts:
                if source.stem in stage2_objects:
                    raise ValueError(f'Repeated Stage2 compile object: {source.stem}')
                stage2_objects[source.stem] = obj
    stage2_report = records / f'{profile}.stage2.modules.json'
    image['stage2_modules_sha256'] = inspect_modules(cuda, build, 'stage2', stage2_report, cache, stage2_objects)
    stage2 = read(stage2_report)
    verify_stage2_membership(stage2, 'grouped', stage2_catalog())
    if any(module['ptx_targets'] != ['.target sm_' + ptx] for module in (*stage1, *stage2['modules'])):
        raise ValueError(f'Unexpected module PTX target for {profile}')
    print(f'  {profile} CUDA inspections: reused {cache.hits}, inspected {cache.misses}', flush=True)
    return {name: build / name for name in [binary.name, *nvrtc]}, image


def shared_payload(plan):
    components = {key: Path(value) for key, value in plan['components'].items()}
    cpu, opencl, gwnum, gui = (components[name] for name in ('cpu', 'opencl', 'gwnum', 'gui'))
    gmp = Path(plan['gmp'])
    diagnostics = read(cpu / 'diagnostics_build_manifest.json')
    if diagnostics['schema'] != 1 or not diagnostics['local_pari'] or Path(diagnostics['gmp_prefix']) != gmp:
        raise ValueError('The unified host requires matching GMP and the full diagnostic runtime')
    verify_inputs(diagnostics['sources_sha256'])
    gui_manifest = gui_identity(gui, gmp)
    files = {'ecm.exe': cpu / 'ecm.exe', 'ecm_opencl.dll': opencl / 'ecm_opencl.dll',
             'gwnum.dll': gwnum / 'gwnum.dll', 'ecm_gui_v2.exe': gui / 'ecm_gui_v2.exe'}
    hashes = {'gmp-10.dll': sha(gmp / 'bin/gmp-10.dll'), 'ecm_gui_v2.exe': gui_manifest['exe_sha256']}
    for name, digest in diagnostics['files_sha256'].items():
        path = Path(name)
        if path.is_absolute() or '..' in path.parts or (name in hashes and hashes[name] != digest):
            raise ValueError(f'Invalid diagnostics payload: {name}')
        files[name], hashes[name] = cpu / name, digest
    for name in GUI_TLS_FILES:
        files[name], hashes[name] = gui / name, gui_manifest['worker_tls_files_sha256'][name]
    resource_root = ROOT / 'src/opencl/resources'
    for path in sorted(resource_root.rglob('*')):
        if path.is_file():
            name = 'opencl_resources/' + path.relative_to(resource_root).as_posix()
            files[name], hashes[name] = opencl / name, sha(path)
    for name in ('xdna/arithmetic/montgomery.h', 'xdna/stage1/montgomery/worker.py',
                 'xdna/stage1/montgomery/param3_512.py', 'xdna/stage1/montgomery/param3_512.cc'):
        files[name], hashes[name] = cpu / name, sha(ROOT / 'src' / name)
    for name in BASE_PET_FILES:
        files['assets/' + name] = ROOT / 'assets/gui_v2' / name
    localization = gui / 'localization/v2'
    for path in localization.rglob('*'):
        if path.is_file():
            name = path.relative_to(gui).as_posix()
            source = ROOT / 'src/ecm/application/gui_v2/localization' / path.relative_to(localization)
            files[name], hashes[name] = path, sha(source)
    return files, hashes


def check_entrypoints(folder, dumpbin, files, program_version):
    executables = {name for name in files if name.lower().endswith('.exe')}
    if executables != {'ecm.exe', 'ecm_gui_v2.exe', 'ecm_diagnostics_host.exe'}:
        raise ValueError(f'Unexpected executables in the unified payload: {sorted(executables)}')
    inspect_images(dumpbin, folder, files)
    for program, args in (('ecm.exe', ['stage1', '--version']),
                          ('ecm.exe', ['stage2', '--target', 'cpu', '--version']),
                          ('ecm_gui_v2.exe', ['--version'])):
        banner = subprocess.check_output([str(folder / program), *args], cwd=folder, stderr=subprocess.STDOUT)
        if program_version not in banner.decode(errors='replace'):
            raise ValueError(f'Unexpected version from {program} {args}: {banner!r}')


def verify_and_package(plan, input_hash):
    records = Path(plan['build_root']) / 'components'
    output, gmp = Path(plan['out']), Path(plan['gmp'])
    ver = version()
    package = plan['package']
    final = [path for profile in plan['profiles'] for path in release_paths(output, ver, profile)]
    if package:
        assert_outputs_available(final)
    shared, expected = shared_payload(plan) if plan['components'] else ({}, {})
    gwnum_link_inputs = {path.name: sha(path) for path in GWNUM_LIBS} if shared else {}
    manifest = dict(schema=5, layout='backend-dll-v1', version=ver, profiles={}, gmp_sha256=sha(gmp/'bin/gmp-10.dll'))
    with tempfile.TemporaryDirectory(prefix='unified-release-', dir=records) as scratch:
        staging = Path(scratch)
        (staging / '.gitignore').write_text('*\n', encoding='ascii')
        if package:
            gmp_sources, gmp_licenses = distribution(gmp)
            source_archive = staging / 'release-source.zip'
            write_release_sources(source_archive, gmp_sources, [*gwnum_sources(), *GWNUM_LIBS])
        for profile in plan['profiles']:
            cuda_files, image = cuda_payload(plan, profile, records)
            declared = {**shared, **cuda_files}
            with ThreadPoolExecutor(max_workers=plan['verify_jobs']) as pool:
                identity = dict(zip(declared, pool.map(sha, declared.values())))
            receipts = {records / f'{profile}.cuda-module.json': dict(inputs_sha256={'project': input_hash['project']},
                files_sha256={name: identity[name] for name in cuda_files}, cuda=plan['cuda'][profile])}
            if shared:
                receipts[records / f'{profile}.unified.json'] = dict(inputs_sha256=input_hash, files_sha256=identity,
                    gwnum_link_inputs=gwnum_link_inputs, builds={**plan['components'], 'cuda': plan['cuda'][profile]})
            if plan['skip_build']:
                for path, receipt in receipts.items():
                    if read(path) != receipt:
                        raise ValueError(f'Frozen unified release input or artifact changed: {path.name}')
            if shared:
                folder, archive, _ = release_paths(staging, ver, profile)
                folder.mkdir()
                for name, src in declared.items():
                    verified_copy(src, folder / name, expected.get(name, identity[name]))
                check_entrypoints(folder, plan['dumpbin'], declared, ver)
            else:
                exports = subprocess.check_output([plan['dumpbin'], '/nologo', '/exports', str(cuda_files['ecm_cuda.dll'])])
                if any(name not in exports for name in (b'ecm_stage1_query', b'ecm_stage2_query')):
                    raise ValueError('The unified CUDA module must export both stage APIs')
            if not plan['skip_build']:
                for path, receipt in receipts.items():
                    write_json(path, receipt)
            if package:
                for name, path in THIRD_PARTY_LICENSES.items():
                    verified_copy(path, folder / name)
                for path, name in gmp_licenses:
                    verified_copy(path, folder / 'licenses' / name)
                for name in ('COPYING', 'COPYING.LIB'):
                    verified_copy(ROOT / '.refactor/gmp-ecm' / name, folder / 'licenses' / f'GMP-ECM-{name}.txt')
                for name in CONFIG_REFERENCES:
                    verified_copy(ROOT / 'docs' / name, folder / name)
                verified_copy(ROOT / 'LICENSE', folder / 'LICENSE')
                verified_copy(source_archive, folder / 'source' / source_archive.name)
                config = (ROOT / 'config/ecm.toml.example').read_text(encoding='utf-8-sig')
                config = re.sub(r'(?m)^target = "gpu"(?=\s|$)', 'target = "cpu"', config, count=1)
                for name in ('ecm.toml', 'ecm.toml.example'):
                    (folder / name).write_text(config, encoding='utf-8')
                (folder / 'worktodo.txt').write_text('# Add ECM or ECMSTAGE2 tasks here.\n', encoding='utf-8')
                files = {path.relative_to(folder).as_posix(): sha(path) for path in sorted(folder.rglob('*')) if path.is_file()}
                manifest['profiles'][profile] = dict(directory=folder.name, archive=archive.name, files_sha256=files,
                    archive_sha256=write_payload_archive(folder, archive, files), images=image)
        if package:
            output.mkdir(parents=True, exist_ok=True)
            assert_outputs_available(final)
            published = []
            try:
                for path in final:
                    (staging / path.name).rename(path)
                    published.append(path)
                write_json(records / 'package-manifest.json', manifest)
            except OSError:
                for path in reversed(published):
                    path.rename(staging / path.name)
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument('--capture-inputs', type=Path)
    phase.add_argument('--check-inputs', type=Path)
    args = parser.parse_args()
    plan = read(args.plan)
    identity = input_identity(plan)
    if args.capture_inputs:
        if plan['package']:
            assert_outputs_available(path for profile in plan['profiles'] for path in release_paths(Path(plan['out']), version(), profile))
        write_json(args.capture_inputs, identity)
    else:
        if identity != read(args.check_inputs):
            raise ValueError('Release build inputs changed during the build')
        verify_and_package(plan, identity)


if __name__ == '__main__':
    main()
