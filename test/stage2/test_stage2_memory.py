"""Build and run a CPU allocation fixture. Each case uses a fresh output directory."""

import argparse
import hashlib
import json
from pathlib import Path
import re

from stage2_probe import fresh_dir, run_logged, write_json

from stage2_native_source import ROOT, STAGE2, mask, native_view


def between(text, first, last):
    if text.count(first) != 1 or text.count(last) != 1:
        raise ValueError(f'Expected unique native anchors {first!r} and {last!r}')
    return text[text.index(first) : text.index(last)]


def initial_fragments():
    source = STAGE2 / 'checks.cpp'
    baby = STAGE2 / 'points.cpp'
    mont = between(source.read_text(encoding='utf-8'), 'int mont_selftest(', 'int xadd_selftest(')
    allocate = between(
        baby.read_text(encoding='utf-8'),
        '    BabyBuffer dn,dqx,dqz,da,dm,dj,dx,dz,tree,output,mask;',
        '    CK(stage2_wait::copy(dn.ptr',
    )
    if allocate.count('tree.allocate(words*8)') != 1:
        raise ValueError('Expected one tree allocation mutation target')
    allocate = allocate.replace('tree.allocate(words*8)', 'tree.allocate(words*8+(mutate?8:0))')
    # Extra square checks must borrow the same four arrays. Catch new device
    # allocations even if they appear outside the extracted allocation block.
    if mask(mont).count('cudaMalloc(') != 4 or mask(mont).count('cudaFree(') != 4:
        raise ValueError('Montgomery startup allocation topology changed')
    frees = re.findall(r'^    cudaFree\(da\); cudaFree\(db\); cudaFree\(dn\); cudaFree\(dout\);$', mont, re.M)
    if len(frees) != 1:
        raise ValueError('native startup release anchor is not unique')
    fragments = dict(
        NATIVE_MONT_ALLOC=between(
            mont, '    unsigned long long *da = nullptr, *db = nullptr,', '    CK(cudaMemcpy(da, ha.data()'
        ),
        NATIVE_MONT_FREE=frees[0],
        NATIVE_BABY_ALLOC=allocate,
    )
    return fragments, [source, baby], 'native_extent_mutation_rejected'


def owner_fragments():
    text, native_sources = native_view()
    fold = between(text, 'struct FoldDeviceState {', 'void fold_device_fixture(')
    frontier = text[text.index('struct ScaledFrontierDevice {') :]
    fragments = dict(
        NATIVE_RELEASE=between(
            fold, 'memory.release();\n        if(map)', '    bool init(PolyLayer &L'
        ).rsplit('}', 1)[0],
        NATIVE_ALLOCATE=between(fold, 'memory.words[0]=layout.source_words', '        f=layout.f;'),
        NATIVE_METADATA_SHAPE=between(
            frontier, 'unsigned long long pw=0,need=0,bytes=0;', '        auto max_mb='
        ),
        NATIVE_METADATA_ALLOCATE=between(
            frontier, 'const auto error=cudaMalloc(&metadata', '        CK(error);enabled=true;'
        )
        + 'CK(error);',
    )
    return fragments, native_sources, 'native_metadata_extent_mutation_rejected'


def prepare(case, out):
    template = Path(__file__).with_name(f'stage2_{case}_memory_fixture.cpp')
    if case == 'workspace':
        return template, [], None
    fragments, sources, mutation = initial_fragments() if case == 'initial' else owner_fragments()
    header = ROOT / f'src/common/stage2/planning/{case}_memory.h'
    text = template.read_text(encoding='utf-8')
    replacements = {f'"../../{header.relative_to(ROOT).as_posix()}"': f'"{header.as_posix()}"'}
    replacements.update({f'// @{key}@': value for key, value in fragments.items()})
    for marker, replacement in replacements.items():
        if text.count(marker) != 1:
            raise ValueError(f'{template.name} needs exactly one {marker}')
        text = text.replace(marker, replacement)
    cpp = out / 'fixture.cpp'
    cpp.write_text(text, encoding='utf-8')
    sources.extend(
        [
            ROOT / 'src/common/stage2/geometry.h',
            header,
            template,
            Path(__file__),
            Path(__file__).with_name('stage2_native_source.py'),
            Path(__file__).with_name('stage2_probe.py'),
            ROOT / 'test/support/stage_cli.py',
            ROOT / 'test/support/cpp_source.py',
        ]
    )
    return cpp, sources, mutation


def run(out, name, command, reject_case=None):
    proc = run_logged(command, out / f'{name}.log', text=True, encoding='utf-8', errors='replace', timeout=60)
    if reject_case:
        if proc.returncode != 1 or not re.fullmatch(rf'{reject_case} check \d+', proc.stderr.strip()):
            raise ValueError(f'{reject_case} did not reject the wrong allocation extent as expected')
    elif proc.returncode:
        raise RuntimeError(proc.stdout + proc.stderr)
    return proc.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('workspace', 'initial', 'owner'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--vcvars',
        type=Path,
        default=Path(
            r'C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat'
        ),
    )
    args = parser.parse_args()
    out = fresh_dir(args.output)
    (out / '.gitignore').write_text('*\n', encoding='ascii')
    cpp, sources, mutation = prepare(args.case, out)
    exe = out / 'fixture.exe'
    script = out / 'compile.cmd'
    script.write_text(
        f'@echo off\ncall "{args.vcvars}" >nul 2>&1\nif errorlevel 1 exit /b 1\n'
        f'cl /nologo /std:c++17 /EHsc /O2 /utf-8 "{cpp}" /Fe:"{exe}" /Fo:"{out / "fixture.obj"}"\n',
        encoding='utf-8',
    )
    run(out, 'compile', ['cmd', '/c', str(script)])
    result = json.loads(run(out, 'runtime', [str(exe)]))
    if mutation:
        run(out, 'mutation', [str(exe), '--mutate'], args.case)
        result[mutation] = True
        result['sources'] = {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
        }
    write_json(out / 'result.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'sources'}))


if __name__ == '__main__':
    main()
