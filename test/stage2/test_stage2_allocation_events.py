"""Check one CPU-only allocation ledger against production allocation statements.

NTT uses synthetic fuse descriptors, S4 also tests an incorrect model, and giant
can compare completed ledgers. No GPU runtime or device work is involved.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from stage2_native_source import NTT_FILES, STAGE2, arena_source, block, function, native_view
from stage2_probe import ROOT, clean_env, fresh_dir, run_logged, sha256, write_json

HERE = Path(__file__).resolve().parent
BASE = ROOT / 'src/common/stage2'
HEADERS = {
    'ntt': ('planning/ntt_memory.h', 'planning/requests.h', 'geometry.h', 'giant_tree.h'),
    's4': ('planning/s4_memory.h', 'planning/s4_program.h', 'planning/requests.h', 'geometry.h', 'giant_tree.h'),
    'giant': ('planning/giant_memory.h', 'planning/giant_state.h', 'geometry.h', 'giant_schedule.h'),
}


def sources(case):
    files = [Path(__file__).resolve(), HERE / 'stage2_probe.py', HERE / 'stage2_native_source.py',
             ROOT / 'test/support/cpp_source.py', ROOT / 'test/support/stage_cli.py',
             HERE / f'stage2_{case}_memory_fixture.cpp', *(BASE / h for h in HEADERS[case])]
    if case == 'ntt':
        return '', [*files, *NTT_FILES, HERE / 'stage2_request_program_fixture.cpp']
    text, native_sources = native_view()
    if case == 's4':
        files.append(HERE / 'stage2_s4_program_fixture.cpp')
    else:
        files.extend([ROOT / 'tools/bench/stage2_memory_ledger.py', ROOT / 'tools/bench/bench_stage2_production.py'])
    return text, [*files, *native_sources]


def identities(files):
    return {str(path.relative_to(ROOT)): sha256(path) for path in files}


def template(case, name):
    cpp = (HERE / f'stage2_{case}_{name}_fixture.cpp').read_text(encoding='utf-8')
    for header in HEADERS[case]:
        path = BASE / header
        cpp = cpp.replace(f'"../../{path.relative_to(ROOT).as_posix()}"', f'"{path.as_posix()}"')
    return cpp


def compile_and_run(args, env, name='fixture'):
    out = args.output
    targets = [(name, out / f'{name}.cpp')]
    if name == 'fixture' and args.case == 'ntt':
        targets.append(('request_fixture', HERE / 'stage2_request_program_fixture.cpp'))
    command = out / ('compile.cmd' if name == 'fixture' else f'compile_{name}.cmd')
    log = out / ('compile.log' if name == 'fixture' else f'{name}_compile.log')
    lines = ['@echo off', f'call "{args.vcvars}" >nul 2>&1']
    for target, source in targets:
        lines.append('if errorlevel 1 exit /b 1')
        lines.append(f'cl /nologo /std:c++17 /EHsc /O2 /utf-8 "{source}" '
                     f'/Fe:"{out / target}.exe" /Fo:"{out / target}.obj"')
    command.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    build = run_logged(['cmd.exe', '/d', '/c', command], log, timeout=180, env=env)
    if build.returncode:
        raise ValueError({
            'fixture': 'CPU fixture compilation failed; see compile.log',
            'mutant': 'mutation fixture failed to compile',
            'program': 'program fixture failed to compile',
            'regression': 'pre-fix regression compilation failed',
        }[name])
    return run_logged([out / f'{name}.exe'], out / f'{name}.log', timeout=120, env=env)


def check_ntt(out, env, result):
    regression = run_logged([out / 'request_fixture.exe'], out / 'request_fixture.log', timeout=120, env=env)
    if regression.returncode:
        raise ValueError('request topology regression failed; see request_fixture.log')
    result['request_regression'] = json.loads(regression.stdout)
    if result['request_regression']['bad']:
        raise ValueError('invalid request topology regression result')


def statement(text, anchor):
    if text.count(anchor) != 1:
        raise ValueError('native statement is not unique: ' + anchor)
    begin = text.index(anchor)
    return text[begin:text.index(';', begin) + 1]


def extract_s4(text):
    begin = text.index('struct S4Ctx {')
    ctx = text[begin:text.index('\n};', begin) + 3]
    start = text.index('int s4_reduce_selftest(')
    selftest = text[start:text.index('\n}', start) + 2]
    cases = re.search(r'const unsigned long long cases = (\d+);', selftest)
    if not cases or int(cases[1]) != 96:
        raise ValueError('mandatory selftest case count changed')
    # Native shape and reducer destruction order are explicitly checked: this
    # fixture isolates allocations, so host/GMP member destruction is omitted.
    shape_destructor = block(text, '~Shape()')
    reducer_destructor = block(text, '~S4Reduce()')
    if not re.search(r'\bif\s*\(dy\)\s*cudaFree\(dy\);\s*dt_destroy\(\);', shape_destructor):
        raise ValueError('shape destructor changed')
    if not (reducer_destructor.index('delete s') < reducer_destructor.index('cudaFree(dn)') <
            reducer_destructor.index('cudaFree(dbad)')):
        raise ValueError('reducer destruction order changed')
    engine = function((STAGE2 / 'engine.cpp').read_text(encoding='utf-8-sig'), 'run_polynomial_stage2')
    if engine.index('S4Ctx s4;') >= engine.index('S4Reduce red;'):
        raise ValueError('context declaration order changed')
    return dict(
        NATIVE_CTX=ctx,
        NATIVE_OUTPUT=block(text, 'if(allocation_need>C.d_out_cap)'),
        NATIVE_PACK=block(text, 'if (!g_s4_pack_direct && pack_words > C.d_pack_cap)'),
        NATIVE_FIND=block(text, 'Shape *find(unsigned long long slot_bits, unsigned long long slot_words, int bpw) const'),
        NATIVE_MODULUS=statement(text, 'CK(cudaMalloc(&R.dn,'),
        NATIVE_CONSTANT=statement(text, 'CK(cudaMalloc(&S->dy,'),
        NATIVE_SELFTEST_ALLOC='\n'.join(statement(selftest, s) for s in
                                        ('CK(cudaMalloc(&dd, dig.size()', 'CK(cudaMalloc(&dout, (size_t)(cases * R.w)')),
        NATIVE_SELFTEST_FREE='\n'.join(statement(selftest, s) for s in ('cudaFree(dd);', 'cudaFree(dout);')),
        NATIVE_COUNTER=block(text, 'if (!R.dbad)'),
        NATIVE_METADATA_CTX=block(text, 'struct GrootMetadata {') + ';',
        NATIVE_METADATA_ALLOC=statement(text, 'const size_t meta_words=') + '\n' +
            statement(text, 'metadata.reserve(meta_words);'),
    )


def check_s4(args, env, result, cpp):
    out = args.output
    # The 128-window mutant must fail even though it leaves the same live bytes.
    header = BASE / 'planning/s4_memory.h'
    model = header.read_text(encoding='utf-8')
    if model.count('96*8') != 2:
        raise ValueError('selftest model mutation anchors changed')
    mutant = out / 'mutant.h'
    mutant.write_text(model.replace('96*8', '128*8').replace('"../geometry.h"',
                      f'"{(BASE / "geometry.h").as_posix()}"'), encoding='utf-8')
    mutant_cpp = out / 'mutant.cpp'
    mutant_cpp.write_text(cpp.replace(f'"{header.as_posix()}"', f'"{mutant.as_posix()}"'), encoding='utf-8')
    bad_run = compile_and_run(args, env, 'mutant')
    if bad_run.returncode != 1 or not any(s in bad_run.stderr for s in
                                          (b'S4 peak bytes differ', b'S4 event differs')):
        raise ValueError('wrong selftest model was not rejected')
    result['mutation'] = dict(expected_failure=True, returncode=bad_run.returncode,
                              reason=bad_run.stderr.decode('utf-8').strip(), header_sha256=sha256(mutant),
                              generated_sha256=sha256(mutant_cpp), binary_sha256=sha256(out / 'mutant.exe'))
    program_cpp = out / 'program.cpp'
    program_cpp.write_text(template('s4', 'program'), encoding='utf-8')
    program_run = compile_and_run(args, env, 'program')
    if program_run.returncode:
        raise ValueError('program fixture failed; see program.log')
    result['program'] = json.loads(program_run.stdout)
    if result['program']['bad'] or result['program']['gpu_calls']:
        raise ValueError('invalid CPU-only program result')
    result['program_binary_sha256'] = sha256(out / 'program.exe')
    result['program_generated_sha256'] = sha256(program_cpp)


def workspace_sites(source):
    """Use the ledger's frozen compiled source, never current line numbers."""
    lines = source.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('struct S3Workspace'))
    end = next(i for i in range(start, len(lines)) if lines[i] == '};')
    return {f'ecm_cuda_stage2.cu:{i + 1}' for i in range(start, end)
            if 'cudaMalloc(' in lines[i]}


def transient_sites(source):
    lines = source.splitlines()
    starts = [next(i for i, line in enumerate(lines) if line.startswith(prefix))
              for prefix in ('struct ResidentGiant {', 'static void giant_chunk_chain(')]
    ends = [next(i for i in range(starts[0], len(lines)) if lines[i] == '};'),
            next(i for i in range(starts[1], len(lines)) if lines[i].startswith('static void dev_block_products('))]
    return ({f'ecm_cuda_stage2.cu:{i + 1}' for start, end in zip(starts, ends)
             for i in range(start, end) if 'cudaMalloc(' in lines[i]} |
            {f'ecm_cuda_stage2.cu:{i + 1}' for i, line in enumerate(lines)
             if 'cudaMalloc(&resident.segments,' in line})


def check_ledger(matrix_path, fixture):
    sys.path.insert(0, str(ROOT / 'tools/bench'))
    from stage2_memory_ledger import parse

    matrix = json.loads(matrix_path.read_text(encoding='utf-8'))
    if not matrix['complete'] or not matrix['memory_ledger']:
        raise ValueError('completed resident owned ledger is required')
    rows = []
    for run in matrix['runs']:
        if int(run['device_leaf']['fallback_chunks']) or not int(run['device_leaf']['chunks']) or not int(run['device_leaf']['device_trees']):
            raise ValueError('this ledger comparison requires the resident chunk path')
        exe = Path(run['command'][0])
        source = exe.parent / 'sources/src/cuda/ecm_cuda_stage2.cu'
        if sha256(exe) != matrix['identity']['binary_sha256'] or sha256(source) != matrix['identity']['sources']['src/cuda/ecm_cuda_stage2.cu']:
            raise ValueError('old runtime binary/source identity differs')
        debug = Path(run['debug_log'])
        if sha256(debug) != run['debug_sha256']:
            raise ValueError('old runtime log changed')
        ledger = parse(debug.read_text(encoding='utf-8'))
        compiled = source.read_text(encoding='utf-8')
        sites = workspace_sites(compiled)

        def live(snapshot):
            return sum(int(s['bytes']) for s in ledger['sites']
                       if s['scope'] == 'live' and s['snapshot'] == snapshot and s['site'] in sites)
        w = (int(run['shape']['S_bits']) + 63) // 64
        # Before inverse only the five constants and the small-prime point lease
        # exist. Recover its capacity from actual sites, not a guessed B1 rule.
        numerator = live('before_inverse') - 40 * w
        if numerator < 0 or numerator % (8 + 16 * w):
            raise ValueError('unexpected initial S3 allocation contract')
        initial = numerator // (8 + 16 * w)
        p = int(run['shape']['P'].split('=')[-1])
        n = int(run['shape']['giant_points'])
        q = int(run['point_plan']['points'])
        if int(run['device_leaf']['chunks']) != (n + q - 1) // q or int(run['device_leaf']['device_trees']) != (n + p - 1) // p:
            raise ValueError('resident chunk/tree coverage differs from predicted geometry')
        # Historical matrices predate compact products. Their caller policy is
        # part of the frozen evidence, not the default of the current binary.
        proc = subprocess.run([str(fixture), str(p), str(n), str(w), str(q), str(initial), '0'], capture_output=True, timeout=10)
        if proc.returncode:
            raise ValueError(proc.stderr.decode())
        prediction = json.loads(proc.stdout)
        checks = dict(initial=live('before_inverse'), after_giant=live('after_giant_loop'))
        for key, actual in checks.items():
            if prediction[key] != actual:
                raise ValueError(f'{run["name"]}: {key} prediction differs from owned ledger')
        # Resident scratch must have been released by these phase boundaries;
        # S3 retains its seed/segment/base capacities into descent.
        for snapshot in ('after_frontier_admission', 'after_descent'):
            if live(snapshot) != prediction['after_giant']:
                raise ValueError('S3 capacity unexpectedly changed across descent')
        component_sites = sites | transient_sites(compiled)
        interval_component = sum(int(s['bytes']) for s in ledger['sites']
                                 if s['scope'] == 'interval_peak' and s['snapshot'] == 'after_giant_loop' and s['site'] in component_sites)
        if interval_component != prediction['giant_peak']:
            raise ValueError(f'{run["name"]}: giant simultaneous sites {interval_component} differ from component peak {prediction["giant_peak"]}')
        rows.append(dict(matrix=str(matrix_path.resolve()), matrix_sha256=sha256(matrix_path),
                         name=run['name'], binary_sha256=sha256(exe), source_sha256=sha256(source),
                         debug_sha256=sha256(debug), initial_points=initial, prediction=prediction,
                         verified_checkpoints=4, verified_giant_interval_peak=interval_component))
    return rows


def workspace(text):
    start = text.index('struct S3Workspace {')
    return text[start:text.index('\n};', start) + 3]


def check_giant(args, env, result):
    out = args.output
    result['ledgers'] = [row for matrix in args.ledger_matrix for row in check_ledger(matrix, out / 'fixture.exe')]
    if args.regression_source:
        old = args.regression_source.resolve()
        old_sha = sha256(old)
        old_native = workspace(old.read_text(encoding='utf-8'))
        old_cpp = out / 'regression.cpp'
        cpp = template('giant', 'memory').replace('// @NATIVE_S3@', old_native)
        old_cpp.write_text('#define S3_TEST_LEGACY_SOURCE 1\n' + cpp, encoding='utf-8')
        old_run = compile_and_run(args, env, 'regression')
        if (not old_run.returncode or b'S3 bytes counter includes released capacities' not in old_run.stderr
                or sha256(old) != old_sha):
            raise ValueError('pre-fix source did not reproduce the S3 accounting error')
        result['regression'] = dict(source=str(old), source_sha256=old_sha, binary_sha256=sha256(out / 'regression.exe'),
                                    expected_failure=True, returncode=old_run.returncode)


def generate(case, text, result):
    if case == 'ntt':
        parts = {'NATIVE_ARENA': arena_source()}
    elif case == 's4':
        parts = extract_s4(text)
    else:
        parts = {'NATIVE_S3': workspace(text)}
    cpp = template(case, 'memory')
    for name, fragment in parts.items():
        marker = f'// @{name}@'
        if cpp.count(marker) != 1:
            raise ValueError('fixture marker changed: ' + name)
        cpp = cpp.replace(marker, fragment)
    hashes = {key: hashlib.sha256(value.encode()).hexdigest() for key, value in parts.items()}
    result['extracted_source_sha256'] = hashes if case == 's4' else next(iter(hashes.values()))
    return cpp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=HEADERS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--vcvars', type=Path, default=Path(
        r'C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat'))
    parser.add_argument('--ledger-matrix', type=Path, action='append', default=[],
                        help='giant only, compare a completed ledger (repeatable)')
    parser.add_argument('--regression-source', type=Path,
                        help='giant only, require a frozen pre-fix source to reproduce the S3 accounting error')
    args = parser.parse_args()
    if args.case != 'giant' and (args.ledger_matrix or args.regression_source):
        parser.error('--ledger-matrix and --regression-source require --case giant')
    out = args.output = fresh_dir(args.output, allow_empty=True)
    (out / '.gitignore').write_text('*\n', encoding='ascii')
    result = dict(complete=False, gpu_calls=0)
    if args.case == 's4':
        result['scope'] = 's4_component_allocation_events'
    try:
        text, files = sources(args.case)
        result['sources'] = identities(files)
        cpp = generate(args.case, text, result)
        generated = out / 'fixture.cpp'
        generated.write_text(cpp, encoding='utf-8')
        env = clean_env('NTT_')
        begin = time.monotonic()
        run = compile_and_run(args, env)
        if run.returncode:
            raise ValueError('CPU fixture failed; see fixture.log')
        result['fixture'] = json.loads(run.stdout)
        if result['fixture']['bad'] or result['fixture']['gpu_calls']:
            raise ValueError('invalid CPU-only result')
        if args.case == 'ntt':
            check_ntt(out, env, result)
        elif args.case == 's4':
            check_s4(args, env, result, cpp)
        else:
            check_giant(args, env, result)
        if identities(files) != result['sources']:
            raise ValueError('source changed during check')
        result.update(complete=True, elapsed_seconds=time.monotonic() - begin,
                      binary_sha256=sha256(out / 'fixture.exe'), generated_sha256=sha256(generated))
    except Exception as exc:
        result['error'] = str(exc)
        raise
    finally:
        write_json(out / 'checks.json', result)
    summary = result['fixture']
    if args.case == 'giant':
        summary = dict(fixture=summary, ledger_runs=len(result['ledgers']))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
