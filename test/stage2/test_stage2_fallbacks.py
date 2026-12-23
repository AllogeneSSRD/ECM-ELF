"""Replay a verified reference with chunk-budget or phase-release fallback checks."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/bench'))
sys.path.insert(0, str(ROOT / 'test/support'))
from bench_stage2_production import fields, freeze, sha
from stage_cli import clean_env, fresh_dir, read_log, run_logged, write_json


def load_reference(path, case, identity):
    data = json.loads(path.read_text(encoding='utf-8'))
    keys = {'phase-output': 'trimmed_output', 'owner-cache': 'trimmed_cache', 'giant-chunk': 'bounded_points'}
    if case == 'phase_trim':
        keys['workspace-bq'] = 'two_buffer'
    else:
        keys['chunk'] = 'workspace_chunk'
    if (not data['complete'] or data['mode'] != 'check' or data['comparison'] not in keys or
            not data['oracle'] or not data['oracle']['unit'] or data['identity'] != identity):
        raise ValueError(f'{case} requires a completed check with a matching build and independent unit oracle')
    row = next(r for r in data['runs'] if r['key'] == keys[data['comparison']])
    expected = {k: str(v) for k, v in data['oracle']['expected_leaf'].items()}
    save = Path(data['input']['save'])
    if row['leaf'] != expected or sha(save) != data['input']['save_sha256']:
        raise ValueError('Reference leaf or input differs from the CPU oracle')
    for key, digest in [('log', 'log_sha256'), ('debug_log', 'debug_sha256')]:
        if sha(row[key]) != row[digest]:
            raise ValueError(f'Reference {key} changed')
    if case == 'phase_trim':
        if row['environment'].get('NTT_PHASE_TRIM_RAW') != '1':
            raise ValueError('Reference must exercise phase reclamation')
        if any(row[k]['enabled'] != '1' for k in ('fold', 'root', 'frontier')):
            raise ValueError('Reference must use the resident path before failure injection')
    return row, expected, save, data['input']['save_sha256']


# Each entry sets the worker override and, for phase-release checks, the required fallback record.
SCENARIOS = {
    'chunk_budget': [
        ('pool_off', {'NTT_ARENA_WORKSPACE_POOL': '0'}, None),
        ('three_buffers', {'NTT_WORKSPACE_REUSE_BQ': '0'}, None),
        ('arena_refusal', {'NTT_ARENA_CAP_KB': '1'}, None),
        ('carry_fault', {'NTT_S4_CARRY_TEST_BAD': '1'}, None),
    ],
    'phase_trim': [
        ('frontier', {'NTT_SCALED_FRONTIER_ALLOC_FAIL': '1'}, 'scaled_frontier_device'),
        ('fold', {'NTT_FOLD_DEVICE_ALLOC_FAIL': '1'}, 'real_batched_folddevice'),
    ],
}


def replay(exe, out, row, expected, name, override, prefix, rows):
    command = list(row['command'])
    command[0] = str(exe)
    log, debug, output = out / (name+'.log'), out / (name+'.debug.log'), out / (name+'.jsonl')
    for flag, path in (('--log', log), ('--debug-log-file', debug), ('--results', output)):
        command[command.index(flag)+1] = str(path)
    if name == 'arena_refusal':
        command[command.index('--arena-mb')+1] = '0'
    settings = row['environment'] | override
    if not prefix:
        settings['NTT_S4_CHUNK_MAX'] = '1'
    env = clean_env('NTT_') | settings
    driver = out / (name+'_driver.log')
    proc = run_logged(command, driver, env=env, timeout=60 if prefix else 90)
    state = dict(name=name, command=command, returncode=proc.returncode, environment=settings,
                 log_sha256=sha(log) if log.exists() else None, debug_sha256=sha(debug) if debug.exists() else None)
    rows.append(state)
    if proc.returncode and name != 'carry_fault':
        raise ValueError(f'{name} failed with exit {proc.returncode}, see {driver}')
    if prefix:
        text = log.read_text(encoding='utf-8') + '\n' + debug.read_text(encoding='utf-8')
    else:
        state.update(environment={k:v for k,v in env.items() if k.startswith('NTT_')}, driver_sha256=sha(driver))
        text = read_log(driver)
        for path in (log, debug):
            if path.exists():
                text += '\n' + path.read_text(encoding='utf-8')
    if name == 'carry_fault':
        if (proc.returncode == 0 or 's4_carry_fault:' not in text or
                'deferred carry check of the chunked multiply failed' not in text or
                (output.exists() and output.read_text(encoding='utf-8').strip())):
            raise ValueError('Poisoned carry verdict was not rejected before publication')
        state['verified_fatal'] = True
        return
    native = json.loads(output.read_text(encoding='utf-8'))
    leaf = fields(text, 'target_descent_values')
    if leaf != expected or native['bad_factors'] or native['factors'] != row['result']['factors']:
        raise ValueError(f'{name}: independent full target leaves or factors differ')
    if any(t not in text for t in ('gmp_check_bad=0', 'gmp_selftest_bad=0', 'pending=0')):
        raise ValueError(f'{name}: mandatory arithmetic checks missing')
    state.update(leaf=leaf, result_sha256=sha(output))
    if prefix:
        state['fallback'] = fields(text, prefix)
        if state['fallback']['enabled'] != '0' or state['fallback']['fallback'] != 'allocation_fixture':
            raise ValueError(f'{name}: expected allocation fallback')
    else:
        state['chunk_plan'] = fields(text, 's4_chunk_plan')
        if name == 'arena_refusal' and fields(text, 'real_batched_breakdown')['arena_overflow'] == '0':
            raise ValueError('Arena refusal did not reach per-call fallback')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=SCENARIOS, required=True)
    p.add_argument('--exe', type=Path, required=True)
    p.add_argument('--reference-check', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    exe, ref = args.exe.resolve(), args.reference_check.resolve()
    out = fresh_dir(args.output, allow_empty=True)
    identity, ref_sha, tool_sha = freeze(exe), sha(ref), sha(__file__)
    row, expected, save, save_sha = load_reference(ref, args.case, identity)
    result = dict(complete=False, identity=identity, tool_sha256=tool_sha, rows=[])
    if args.case == 'phase_trim':
        result.update(reference_check=str(ref), reference_check_sha256=ref_sha)
    else:
        result['reference_sha256'] = ref_sha
    try:
        for name, override, prefix in SCENARIOS[args.case]:
            replay(exe, out, row, expected, name, override, prefix, result['rows'])
            if (sha(exe) != identity['binary_sha256'] or sha(ref) != ref_sha or
                    sha(__file__) != tool_sha or sha(save) != save_sha):
                raise ValueError('Build, reference, collector or save changed')
            print(name, 'OK', flush=True)
        result['complete'] = True
    except Exception as exc:
        result.update(error=str(exc), failed_case=name)
        raise
    finally:
        write_json(out/'checks.json', result)


if __name__ == '__main__':
    main()
