"""Compile and run one Stage2 MSVC host fixture in an isolated directory."""
import argparse
import itertools
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'test/support'))
from stage_cli import fresh_dir, run_logged, sha256, write_json


FIXTURES = {
    'runtime': 'stage2_runtime_tune_fixture.cpp',
    'point-backends': 'stage2_point_backend_fixture.cpp',
    'bounds': 'stage2_runtime_bounds_fixture.cpp',
    'phase-model': 'stage2_phase_prediction_fixture.cpp',
    'd-search': 'stage2_d_search_fixture.cpp',
    'probability': 'stage2_probability_fixture.cpp',
    'tune-format': 'stage2_tune_format_fixture.cpp',
}


def compile_fixture(args, source, out):
    uses_gmp = args.fixture not in ('probability', 'tune-format')
    gmp = ROOT / 'third_party/gmp-zen3/dist'
    target = 'probability' if args.fixture == 'probability' else 'fixture'
    exe = out / (target + '.exe')
    obj = out / (target + '.obj')
    flags = 'cl /nologo /std:c++17 /EHsc'
    if args.fixture != 'tune-format':
        flags += ' /O2'
    flags += ' /utf-8'
    if uses_gmp:
        flags += f' /I"{ROOT / "include"}" /I"{ROOT / "src"}" /I"{gmp / "include"}"'
    flags += f' "{source}" /Fe:"{exe}" /Fo:"{obj}"'
    if uses_gmp:
        flags += f' /link /LIBPATH:"{gmp / "lib"}" gmp.lib'
    cmd = out / 'compile.cmd'
    cmd.write_text(f'@echo off\ncall "{args.vcvars}" >nul 2>&1\nif errorlevel 1 exit /b 1\n{flags}\n',
                   encoding='utf-8')
    timeout = 120 if args.fixture == 'd-search' else 90 if uses_gmp else 60
    build = run_logged(['cmd', '/c', cmd], out / 'compile.log', text=True, timeout=timeout,
                       errors=None if args.fixture == 'tune-format' else 'replace')
    if build.returncode:
        raise RuntimeError(build.stdout + build.stderr)
    if uses_gmp:
        for dll in (gmp / 'bin').glob('*.dll'):
            shutil.copy2(dll, out / dll.name)
    return exe


def snapshot(args, source, out):
    files = [source, Path(__file__).resolve(), ROOT / 'test/support/stage_cli.py']
    planning = ROOT / 'src/common/stage2/planning'
    files.extend(planning / name for name in (
        'runtime_tune.h', 'tune_search.h', 'portable_model.h', 'width_prediction.h', 'd_catalog.h'))
    if args.fixture == 'd-search':
        files.extend(planning / name for name in (
            'd_search.h', 'runtime_cache.h', 'tune_portable.h', 'tune_components.h'))
        files.extend(ROOT / name for name in (
            'src/common/tune/profile.h', 'src/common/tune/tune_columns.def',
            'src/common/tune/tune_rows.def', 'include/ecm/platform/program_version.h'))
    if args.profile:
        files.append(args.profile.resolve())
    identities = {}
    for path in files:
        if path.is_relative_to(ROOT):
            label = path.relative_to(ROOT).as_posix()
            target = out / 'sources' / label
        else:
            label = str(path)
            target = out / 'input_profile.toml'
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        identities[label] = sha256(path)
    return identities


def probability(exe, out):
    sys.path.insert(0, str(ROOT / 'tools/ecm_prob'))
    import rho
    cases = []
    for b1, ratio, bits, delta in itertools.product(
            [20, 256, 1000, 10000, 1e6, 1e7, 110e6, 260e6],
            [1, 10, 100, 10000], [20, 30, 60, 100, 130, 180, 225],
            [rho.ECM_EXTRA_SMOOTHNESS,
             rho.ECM_EXTRA_SMOOTHNESS + math.log(rho.EXTRA_SMOOTHNESS_32BITS_D)]):
        # The reference's integration assumes B2 <= effective group-order size.
        # Saturation beyond that bound is checked separately in the native model.
        b2 = b1 * ratio
        n = 2.0**(bits - .5)
        if b2 <= n / math.exp(delta):
            cases.append((b1, b2, bits, delta))
    stdin = ''.join(' '.join(map(str, row)) + '\n' for row in cases)
    values = list(map(float, subprocess.check_output([str(exe)], input=stdin, text=True).split()))
    assert len(values) == len(cases)
    maximum = 0.0
    rows = []
    for row, value in zip(cases, values):
        b1, b2, bits, delta = row
        expected = max(0.0, min(1.0, rho.prob(b1, b2, 2.0**(bits - .5), 0, 0, delta)))
        error = abs(value - expected)
        maximum = max(maximum, error)
        rows.append(dict(b1=b1, b2=b2, factor_bits=bits, delta=delta,
                         expected=expected, actual=value, absolute_error=error))
        assert math.isfinite(value) and 0 <= value <= 1
        assert error <= 2e-12, rows[-1]
    edges = [(1000, 1e15, 20, 3.134), (1e6, 1e18, 8192, 3.134),
             (1e6, 1e12, 10, 3.134), (20, 20, 30, 3.134)]
    edge_values = list(map(float, subprocess.check_output(
        [str(exe)], input=''.join(' '.join(map(str, row)) + '\n' for row in edges), text=True).split()))
    assert all(math.isfinite(v) and 0 <= v <= 1 for v in edge_values)
    assert edge_values[2] == 1
    for bad in ['1 100 30 3.134\n', '100 99 30 3.134\n', '100 1000 1 3.134\n']:
        assert subprocess.run([str(exe)], input=bad, text=True, capture_output=True).returncode != 0
    report = dict(passed=True, cases=len(cases), max_absolute_error=maximum,
                  reference='tools/ecm_prob/rho.py', rows=rows,
                  edge_cases=[dict(input=row, actual=v) for row, v in zip(edges, edge_values)])
    (out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({key: report[key] for key in ['passed', 'cases', 'max_absolute_error']}))


def tune_format(exe, out):
    records = [dict(type='device', device_index=0, name='GPU "test"', uuid_hex='abc',
                    sm_major=8, sm_minor=9),
               dict(type='sample', status='measured', length=65536, log2_length=16,
                    median_seconds=0.005, conv_iter_per_s=200.0, seconds=[0.004, 0.006],
                    outer_radix_bits=[6, 5], compact_scratch=True, bad=0),
               dict(type='sample', status='skipped_memory', length=131072, log2_length=17),
               dict(type='complete', measured=1, skipped=1, failed=0, usable=True)]
    result = subprocess.run([str(exe)], input='\n'.join(map(json.dumps, records)),
                            capture_output=True, text=True, check=True)
    (out / 'profile.toml').write_text(result.stdout, encoding='utf-8')
    parsed = tomllib.loads(result.stdout)
    assert parsed['device']['name'] == records[0]['name']
    assert 'device_index' not in parsed['device']
    for record in records[1:3]:
        assert parsed['ntt'][f'length_{record["length"]}'] == {k: v for k, v in record.items() if k != 'type'}
    assert parsed['summary']['usable'] is True
    batches = [dict(type='sample', status='measured', length=64, batch=b,
                    median_seconds=.001 * b, conv_iter_per_s=1000.0) for b in [1, 3, 16]]
    result = subprocess.run([str(exe), '--batched'], input='\n'.join(map(json.dumps, batches)),
                            capture_output=True, text=True, check=True)
    grouped = tomllib.loads(result.stdout)['ntt']['length_64']
    assert set(grouped) == {'slices_1', 'slices_3', 'slices_16'}
    assert all(grouped['slices_' + str(b)]['batch'] == b for b in [1, 3, 16])
    for bad in [dict(type='sample', length=64), dict(type='sample', length=64, batch=0),
                dict(type='sample', length=64, batch='1.2')]:
        assert subprocess.run([str(exe), '--batched'], input=json.dumps(bad), capture_output=True, text=True).returncode
    for bad in ['{"type":"sample"}', '{"type":"device","type":"device"}',
                '{"type":"device",}', '{"type":"device"}garbage',
                '{"type":"device","value":null}', '{"type":"unknown"}',
                '{"type":"sample","length":"a.b"}', '{"type":"device","x":[{}]}']:
        assert subprocess.run([str(exe)], input=bad, capture_output=True, text=True).returncode != 0
    previous = 0
    for level in range(1, 11):
        lines = subprocess.check_output([str(exe), str(level)], text=True).splitlines()
        values = list(map(int, lines[0].split()))
        assert values == [3, 20 + min(level - 1, 7), 2 * level * level + 1]
        assert list(map(int, lines[1].split())) == [1, 4, 16, 64, 256, 1024, 4096, 16384, 65535][:min(level, 9)]
        assert values[2] > previous
        previous = values[2]
    for level in [0, 11]:
        assert subprocess.run([str(exe), str(level)], capture_output=True).returncode != 0
    print('PASS: native TOML roundtrip, rejected callbacks, effort levels 1..10')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fixture', choices=FIXTURES, default='runtime')
    parser.add_argument('--profile', type=Path, help='Single-anchor phase-model prediction audit')
    parser.add_argument('--vcvars', type=Path, default=Path(
        r'C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat'))
    args = parser.parse_args()
    if not __debug__:
        parser.error('Fixture checks require Python assertions')
    if args.profile and args.fixture != 'phase-model':
        parser.error('--profile requires --fixture phase-model')
    out = fresh_dir(args.output)
    (out / '.gitignore').write_text('*\n', encoding='ascii')
    source = Path(__file__).resolve().with_name(FIXTURES[args.fixture])
    exe = compile_fixture(args, source, out)
    if args.fixture == 'probability':
        return probability(exe, out)
    if args.fixture == 'tune-format':
        return tune_format(exe, out)

    command = [exe] if args.fixture == 'd-search' else [exe, out]
    if args.profile:
        command.append(args.profile.resolve())
    proc = run_logged(command, out / 'fixture.log', text=True, errors='replace', timeout=120)
    if proc.returncode:
        raise RuntimeError(proc.stdout + proc.stderr)
    report = json.loads(proc.stdout)
    if args.fixture == 'd-search':
        report['sources'] = snapshot(args, source, out)
    if args.fixture == 'phase-model':
        report['input_sha256'] = snapshot(args, source, out)
        report['fixture_sha256'] = sha256(exe)
    write_json(out / 'result.json', report)
    if args.profile:
        report = dict(complete=report['complete'], prediction_only=True, rows=len(report['rows']),
                      result=str(out / 'result.json'))
    print(json.dumps(report))


if __name__ == '__main__':
    main()
