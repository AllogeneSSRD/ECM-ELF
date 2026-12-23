"""Check Stage2 prediction or wide-profile selection in an isolated worker run."""

import argparse
import json
from pathlib import Path
import re
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/bench'))
sys.path.insert(0, str(ROOT / 'test/support'))
from stage2_log import read_stage2_log
from stage_cli import fresh_dir, run_logged, sha256 as sha, write_json


def plan_records(out, name, cmd, timeout, success=True):
    log = out / (name + '.log')
    proc = run_logged(cmd, log, cwd=ROOT, text=True, errors='replace', timeout=timeout)
    assert (proc.returncode == 0) == success, (name, proc.returncode, log)
    return [json.loads(line) for line in proc.stdout.splitlines() if line.startswith('{')]


def check_prediction(a, out, profile, base):
    assert profile['profile']['prediction_model'] == 'giant_route_cost_v2'
    sources = [s for s in profile['ecm'].values() if s['d'] == 60060]
    assert len(sources) == 5
    assert {s['target_bits'] for s in sources} == {521}
    assert {s['b1'] for s in sources} == {20}
    assert all(s['giant_ladder_steps'] == 0 for s in sources), 'this fixture expects chain-only calibration'

    def run(name, options):
        return plan_records(out, name, base + options, 300)

    def select(name, b2, extras=()):
        rows = run(name, ['--b2', str(b2), '--plan-only', *extras])
        return (
            next(x for x in rows if x.get('type') == 'tune_selection'),
            next(x for x in rows if x.get('type') == 'stage2_plan'),
        )

    exact, _ = select('exact', 2600000000)
    assert exact['selected'] and exact['model'] == 'measured_exact_scope_v1'
    assert exact['D'] == 60060 and 'estimated_seconds' not in exact
    missing = out / 'no_prediction.toml'
    missing.write_text(
        a.profile.read_text(encoding='utf-8').replace('prediction_model = "giant_route_cost_v2"\n', ''),
        encoding='utf-8',
    )
    legacy, _ = select('missing_optin', 5200000000, ['--tune-profile', str(missing)])
    assert not legacy['selected']
    rejected, _ = select(
        'rejected_three_anchor_fit', 5200000000, ['--tune-profile', str(a.rejected_profile.resolve())]
    )
    assert not rejected['selected']
    for name, bound in [('above', 52000000000), ('below', 1000000000)]:
        choice, _ = select(name, bound)
        assert not choice['selected']
    lock, _ = select('fixed_insufficient_d', 5200000000, ['--d', '30030'])
    assert not lock['selected']
    ordinary, _ = select('fixed_ordinary', 5200000000, ['--carrier-exponent', '0'])
    assert ordinary['selected'] and ordinary['carrier_exponent'] == 0
    mx = sum(s['giant_points'] for s in sources) / len(sources)
    my = sum(s['median_seconds'] for s in sources) / len(sources)
    rate = sum((s['giant_points'] - mx) * (s['median_seconds'] - my) for s in sources) / sum(
        (s['giant_points'] - mx) ** 2 for s in sources
    )
    fixed = my - rate * mx
    holdouts = []
    for index, b2 in enumerate([5200000000, 13000000000, 20000000000]):
        assert b2 not in {s['b2'] for s in sources}
        choice, plan = select('holdout_plan_' + str(index), b2)
        assert choice['selected'] and choice['model'] == 'giant_route_cost_v2'
        assert choice['D'] == plan['D'] == 60060 and plan['B2'] == b2 and plan['I'] == b2 // 60060 + 2
        assert choice['fit_samples'] == 5 and choice['fit_max_relative_error'] <= 0.08
        assert choice['fit_b2_min'] < b2 < choice['fit_b2_max']
        assert plan['curve_workspace_memory']['initial_free_snapshot_fits']
        assert abs(choice['estimated_seconds'] - (fixed + rate * plan['I'])) < 1e-10
        assert choice['rank_seconds'] >= choice['estimated_seconds'] and 'median_seconds' not in choice
        result_path, log = out / ('curve_' + str(index) + '.jsonl'), out / ('curve_' + str(index) + '.log')
        run(
            'holdout_driver_' + str(index),
            ['--b2', str(b2), '--curves', '1', '--results', str(result_path), '--log', str(log)],
        )
        result = json.loads(result_path.read_text(encoding='utf-8'))
        assert result['status'] == 'stage2_completed' and result['requested_D'] == 0
        assert result['B2'] == b2 and result['tune_plan']['model'] == 'giant_route_cost_v2'
        assert result['hits'] == result['bad_factors'] == 0
        text = read_stage2_log(log)
        assert 'gmp_selftest_bad=0' in text and 'gmp_check_bad=0' in text
        assert re.search(r'real_batched_folddevice: requested=1 enabled=1 fallback=none\b', text)
        assert re.search(r'scaled_frontier_device: requested=1 enabled=1\b', text)
        wall = next(x for x in text.splitlines() if x.startswith('stage2_full_wall:'))
        assert 'clean=1' in wall
        actual = float(re.search(r'\btotal=([0-9.]+)', wall).group(1))
        error = abs(actual - choice['estimated_seconds']) / actual
        assert error <= 0.08, (b2, error, actual, choice)
        holdouts.append(
            dict(b2=b2, predicted=choice['estimated_seconds'], actual=actual, relative_error=error, selection=choice)
        )
    return dict(
        binary_sha256=sha(a.exe.resolve()),
        profile_sha256=sha(a.profile.resolve()),
        device=a.device,
        target_bits=521,
        b1=20,
        d=60060,
        holdouts=holdouts,
        arithmetic_bad=0,
        exact_priority=True,
        unsafe_fit_refused=True,
        no_extrapolation=True,
        missing_optin_retains_legacy=True,
        total_scope='stage2_full_wall.total; Stage1/process/planning/publication excluded',
    )


def check_wide(a, out, profile, base):
    samples = list(profile['ecm'].values())
    if a.target_bits is not None:
        samples = [sample for sample in samples if sample['target_bits'] == a.target_bits]
    assert len(samples) >= 2
    assert len({(s['target_bits'], s['b1'], s['b2']) for s in samples}) == 1
    best = min(samples, key=lambda s: s['median_seconds'] + 2 * s['mad_seconds'])
    if a.expect_carrier is None:
        assert all(s['carrier_exponent'] == 0 for s in samples)
        baseline = min(samples, key=lambda s: s['d'])
        assert best['d'] > baseline['d']
    else:
        assert a.expect_carrier > 0
        assert best['carrier_exponent'] == a.expect_carrier
        ordinary = [s for s in samples if s['carrier_exponent'] == 0 and s['d'] == best['d']]
        assert len(ordinary) == 1, 'Carrier comparison requires an ordinary sample at the same D.'
        baseline = ordinary[0]
        assert best['median_seconds'] < baseline['median_seconds']

    def plan_case(name, args, success=True):
        return plan_records(out, name, args + ['--plan-only'], 120, success)

    pos = base.index('--tune-profile')
    cmd = base[:pos] + ['--b2', str(best['b2'])] + base[pos:]
    records = plan_case('plan', cmd)
    selection = next(x for x in records if x.get('type') == 'tune_selection')
    plan = next(x for x in records if x.get('type') == 'stage2_plan')
    assert selection['selected'] and selection['D'] == plan['D'] == best['d']
    assert selection['carrier_exponent'] == plan['carrier_exponent'] == best['carrier_exponent']
    assert plan['curve_workspace_memory']['initial_free_snapshot_fits']
    if a.expect_carrier is not None:
        fixed = plan_case('fixed_ordinary', cmd + ['--carrier-exponent', '0'])
        fixed_choice = next(x for x in fixed if x.get('type') == 'tune_selection')
        assert fixed_choice['selected'] and fixed_choice['carrier_exponent'] == 0
        # Same performance scope does not prove divisibility. This point is only
        # used for plan-only validation and is never executed as a Stage1 result.
        unrelated = (1 << (best['target_bits'] - 1)) + 3
        assert unrelated.bit_length() == best['target_bits']
        assert ((1 << a.expect_carrier) - 1) % unrelated != 0
        unrelated_save = out / 'unrelated_plan_only.save'
        unrelated_save.write_text(
            'METHOD=ECM; PARAM=0; SIGMA=26; B1='
            + str(best['b1'])
            + '; N=0x'
            + format(unrelated, 'x')
            + '; X=1; Z=1;\n',
            encoding='utf-8',
        )
        unrelated_cmd = cmd.copy()
        unrelated_cmd[unrelated_cmd.index('--save') + 1] = str(unrelated_save)
        unrelated_rows = plan_case('unrelated_target', unrelated_cmd)
        unrelated_choice = next(x for x in unrelated_rows if x.get('type') == 'tune_selection')
        assert unrelated_choice['selected'] and unrelated_choice['carrier_exponent'] == 0
        plan_case('invalid_explicit_carrier', unrelated_cmd + ['--carrier-exponent', str(a.expect_carrier)], False)
    result_file, log = out / 'curve.jsonl', out / 'curve.log'
    proc = run_logged(
        cmd + ['--curves', '1', '--results', str(result_file), '--log', str(log)],
        out / 'driver.log',
        cwd=ROOT,
        text=True,
        errors='replace',
        timeout=900,
    )
    assert proc.returncode == 0, ('driver', proc.returncode, out / 'driver.log')
    result = json.loads(result_file.read_text(encoding='utf-8'))
    assert result['status'] == 'stage2_completed' and result['requested_D'] == 0
    assert result['tune_plan']['selected'] and result['tune_plan']['D'] == best['d']
    assert result['requested_carrier_exponent'] == 0
    assert result['carrier_exponent'] == result['tune_plan']['carrier_exponent'] == best['carrier_exponent']
    assert result['hits'] == result['bad_factors'] == 0
    text = read_stage2_log(log)
    assert re.search(r'real_shape: D=' + str(best['d']) + r'\b', text)
    assert re.search(
        r'stage2_modulus: target_bits='
        + str(best['target_bits'])
        + r' carrier_bits='
        + str(best['arithmetic_bits'])
        + r' carrier_exponent='
        + str(best['carrier_exponent'])
        + r'\b',
        text,
    )
    assert 'gmp_selftest_bad=0' in text and 'gmp_check_bad=0' in text
    assert re.search(r'real_batched_folddevice: requested=1 enabled=1 fallback=none\b', text)
    assert re.search(r'scaled_frontier_device: requested=1 enabled=1\b', text)
    wall = next(x for x in text.splitlines() if x.startswith('stage2_full_wall:'))
    total = float(re.search(r'\btotal=([0-9.]+)', wall).group(1))
    assert 'clean=1' in wall
    return dict(
        binary_sha256=sha(a.exe.resolve()),
        profile_sha256=sha(a.profile.resolve()),
        save_sha256=sha(a.save.resolve()),
        target_bits=best['target_bits'],
        B1=best['b1'],
        B2=best['b2'],
        device=a.device,
        baseline_d=baseline['d'],
        selected_d=best['d'],
        baseline_samples=baseline['seconds'],
        baseline_carrier=baseline['carrier_exponent'],
        selected_carrier=best['carrier_exponent'],
        carrier_divisibility_gate_verified=a.expect_carrier is not None,
        selected_samples=best['seconds'],
        baseline_median=baseline['median_seconds'],
        selected_median=best['median_seconds'],
        measured_reduction_fraction=1 - best['median_seconds'] / baseline['median_seconds'],
        production_full_wall=total,
        production_worker_wall=result['seconds'],
        selection=selection,
        joint_peak_bytes=plan['curve_workspace_memory']['peak_bytes'],
        required_free_bytes=plan['curve_workspace_memory']['required_free_bytes'],
        arithmetic_bad=0,
        total_scope='stage2_full_wall.total; Stage1/process/planning/publication excluded',
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=('prediction', 'wide'), required=True)
    p.add_argument('--exe', type=Path, required=True)
    p.add_argument('--save', type=Path, required=True)
    p.add_argument('--profile', type=Path, required=True)
    p.add_argument('--device', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument(
        '--expect-carrier',
        type=int,
        help='Verify a paired arithmetic profile and require this winning exponent (>0).',
    )
    p.add_argument('--target-bits', type=int, help='Select one width from a merged profile.')
    p.add_argument('--rejected-profile', type=Path, help='Required for prediction')
    a = p.parse_args()
    if not __debug__:
        p.error('These checks require Python assertions')
    if a.case == 'prediction':
        if not a.rejected_profile:
            p.error('prediction requires --rejected-profile')
        if a.expect_carrier is not None or a.target_bits is not None:
            p.error('--expect-carrier and --target-bits require wide')
    elif a.rejected_profile:
        p.error('--rejected-profile requires prediction')
    out = fresh_dir(a.output)
    paths = [a.exe.resolve(), a.save.resolve(), a.profile.resolve()]
    if a.rejected_profile:
        paths.append(a.rejected_profile.resolve())
    identities = {str(path): sha(path) for path in paths}
    profile = tomllib.loads(a.profile.read_text(encoding='utf-8'))
    ini = out / 'bench.ini'
    ini.write_text('verbose=false\nstage2_debug_log=false\n', encoding='utf-8')
    base = [
        str(a.exe.resolve()), '--ini', str(ini), '--save', str(a.save.resolve()),
        '--device', str(a.device), '--batch-mb', str(profile['policy']['batch_mb']),
        '--arena-mb', str(profile['policy']['arena_mb']), '--owner-budget-mb', str(profile['policy']['fold_mb']),
        '--tune-profile', str(a.profile.resolve()), '--log-level', 'quiet',
    ]

    check = check_prediction if a.case == 'prediction' else check_wide
    try:
        report = check(a, out, profile, base)
        assert identities == {str(path): sha(path) for path in paths}
    except Exception as exc:
        exc.add_note(f'{a.case}: {out}')
        raise
    write_json(out / 'result.json', report)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
