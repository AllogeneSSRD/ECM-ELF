"""Production CUDA Auto B2 on an isolated save, tune file and work queue."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tomllib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--legacy-exe', action='store_true')
    parser.add_argument('--device', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / '.gitignore').write_text('*\n', encoding='ascii')
    tune = out / 'tune.toml'
    config = out / 'ecm.toml'
    config.write_text(f'''config_version = 4
[shared]
tune_file = "tune.toml"
worktodo_file = "worktodo.txt"
[stage1]
stage1_gpu_device = {args.device}
[stage2]
stage2_gpu_device = {args.device}
stage1_tune_file = "tune.toml"
auto_b2 = true
short_calibration = false
b2_round_chain = false
''', encoding='utf-8')
    cmd = [str(args.exe.resolve())]
    if not args.legacy_exe:
        cmd.extend(['stage2', '--gpu-backend', 'cuda', '--target', 'gpu'])
    cmd.extend(['--config', str(config)])
    env = {k: v for k, v in os.environ.items() if not k.startswith('NTT_')}

    def run(name, extra, error=''):
        proc = subprocess.run(cmd + list(map(str, extra)), cwd=out, env=env,
                              capture_output=True, text=True, errors='replace', timeout=60)
        output = proc.stdout + proc.stderr
        (out / f'{name}.log').write_text(output, encoding='utf-8')
        assert (proc.returncode == 0) == (not error), (name, output)
        if error:
            assert error in output, (name, output)
        return [json.loads(line) for line in proc.stdout.splitlines() if line.startswith('{')]

    # The throughput rows are controlled planner inputs, independent of the
    # installed GPU's measured speed. Rates are aggregate iterations/second.
    uuid = next(r['uuid_hex'] for r in run('device', ['--cost-device-info'])
                if r.get('type') == 'cost_device')
    initial = f'''[profile]
format = 24
unit = "full_stage2"
[condition.0]
uuid_hex = "{uuid}"
[condition.1]
uuid_hex = "{'0' * 32}"
[stage1_auto_b2]
matrix = [
 ["condition", "operand_bits", "scalar_multiplier", "probe_b1", "batch", "iter_per_s"],
 [0, 521, 1, 1000, 64, 250.0],
 [0, 521, 1, 1000, 128, 500.0],
 [0, 521, 12, 1000, 256, 800.0],
 [1, 521, 1, 1000, 512, 500000.0],
]
'''
    save = out / 'input.save'
    save.write_text('METHOD=ECM; PARAM=0; SIGMA=26; B1=1000; N=0x' +
                    format((1 << 521) - 1, 'x') + '; X=3;\n', encoding='ascii')
    auto = ['--save', save, '--auto-b2', '--plan-only', '--d', 30030,
            '--auto-min-b2', 20000000, '--auto-max-b2', 120000000]
    run('missing_throughput', auto, 'no qualified Stage1 throughput tune')
    tune.write_text(initial, encoding='utf-8')

    def plan(name, extra=(), adjust=1):
        rows = run(name, [*auto, *extra])
        selected = next(row for row in rows if row.get('type') == 'auto_b2')
        assert selected['stage1_batch'] == 128
        assert selected['T1_source'] == 'stage1_cgbn_short_tune'
        assert math.isclose(selected['stage2_ratio'], selected['estimated_seconds'] / selected['T1'])
        assert math.isclose(selected['stage2_guarded_ratio'], selected['rank_seconds'] / selected['T1'])
        assert math.isclose(selected['benefit_per_second'], selected['success_probability'] /
                            (selected['T1'] + adjust * selected['rank_seconds']))
        assert selected['requested_B2'] <= selected['B2'] <= 120000000
        assert any(row.get('B2') == selected['B2'] and row.get('D') == selected['D'] for row in rows[1:])
        return selected

    baseline = plan('unconstrained')
    band = plan('time_band', ['--auto-stage2-ratio-min', baseline['stage2_ratio'] * .97,
                              '--auto-stage2-ratio-max', baseline['stage2_guarded_ratio'] * 1.03,
                              '--stage2-ratio-adjust', 0.01], adjust=.01)
    assert band['stage2_ratio'] >= band['stage2_ratio_min']
    assert band['stage2_guarded_ratio'] <= band['stage2_ratio_max']
    run('time_cap_refused', [*auto, '--auto-stage2-ratio-max', 1e-9, '--stage2-ratio-adjust', 1e-9],
        'requested Stage2/Stage1 time range')
    run('reversed_band', [*auto, '--auto-stage2-ratio-min', 2, '--auto-stage2-ratio-max', 1],
        'minimum exceeds maximum')
    run('rounding_cannot_cross_cap', [*auto, '--auto-min-b2', 90000000, '--auto-max-b2', 90000000,
                                     '--b2-round-chain', 1], 'no costed candidate')
    queue = out / 'worktodo.txt'
    queue_row = 'ECMSTAGE2N="input.save",0,0,1\n'
    queue.write_text(queue_row, encoding='ascii')
    run('queue_cap_refused', ['--worktodo', queue, '--once', '--d', 30030,
                             '--auto-min-b2', 20000000, '--auto-max-b2', 120000000,
                             '--auto-stage2-ratio-max', 1e-9], 'requested Stage2/Stage1 time range')
    assert queue.read_text(encoding='ascii') == queue_row
    run('time_override_removed', [*auto, '--stage1-seconds-per-curve', 3], '--stage1-seconds-per-curve')
    run('csv_override_removed', [*auto, '--stage1-cost-csv', 'old.csv'], '--stage1-cost-csv')
    if not args.legacy_exe:
        exact = ['--d', 30030, '--auto-min-b2', 115000000, '--auto-max-b2', 115000000, '--b2-round-chain', 0]
        existing = next(row for row in run('preplan_baseline', ['--save', save, '--plan-only', '--auto-b2',
                                                               '--target-factor-bits', 115, *exact])
                        if row.get('type') == 'auto_b2')
        preplan = ['--preplan', '--mersenne', 521, '--b1', 1000, *exact]
        run('preplan_bits', [*preplan, '--target-factor-bits', 115, '--factor-bits', '115,130,145'])
        bits_report = (out / 'preplan_bits.log').read_text(encoding='utf-8')
        assert 'ECM-ELF preplan | M521 | CUDA device' in bits_report
        assert f"Using B1=1000, B2={existing['B2']} (effective), D={existing['D']}" in bits_report
        assert 'Optimized for a 115-bit factor' in bits_report
        assert 'Stage 2 VRAM' in bits_report and '[arena cap ' in bits_report
        assert 'Digits~' in bits_report and 'EDS/GW' in bits_report
        run('preplan_digits', [*preplan, '--target-factor-digits', 35, '--factor-digits', '35:70:35'])
        digits_report = (out / 'preplan_digits.log').read_text(encoding='utf-8')
        assert 'Optimized for a 35-digit factor' in digits_report
        assert '114.6' in digits_report and '230.9' in digits_report
        assert '2e15*' in digits_report and 'GWNUM B2 limit = 1e15' in digits_report
        run('preplan_cold_edwards', [*preplan, '--param', 'edwards', '--factor-digits', '35',
                                    '--stage1-tune-file', out / 'missing_edwards.toml'])
        cold_report = (out / 'preplan_cold_edwards.log').read_text(encoding='utf-8')
        assert 'Edwards AM' in cold_report and 'B2=115000000 (effective)' in cold_report
        assert 'Provisional plan' in cold_report and '[unverified, allowed' in cold_report
        run('preplan_outside_ratio', [*preplan, '--param', 'm0', '--factor-digits', '35',
                                      '--auto-stage2-ratio-max', '1e-8'], 'outside allowed ratio')
        outside = (out / 'preplan_outside_ratio.log').read_text(encoding='utf-8')
        assert 'B2=115000000 (effective)' in outside and 'allowed off - 1e-08x' in outside
        for parameter in (1, 2, 3):
            run(f'preplan_param{parameter}', [*preplan, '--param', f'm{parameter}', '--factor-digits', '35'])
            variant = (out / f'preplan_param{parameter}.log').read_text(encoding='utf-8')
            assert f'Montgomery PARAM{parameter}' in variant and 'B2=115000000 (effective)' in variant
            assert 'CUDA model only' in variant and 'Provisional plan' in variant
        run('preplan_unit_conflict', [*preplan, '--factor-bits', '115', '--factor-digits', '35'],
            'choose one factor tier unit')
        run('preplan_queue_refused', [*preplan, '--worktodo', queue], 'unsupported preplan option --worktodo')
        assert queue.read_text(encoding='ascii') == queue_row
        live_save = out / 'execution.save'
        stage1 = subprocess.run([str(args.exe.resolve()), 'stage1', '--config', str(config), '--target', 'gpu',
                                 '--gpu-backend', 'cuda', '--gpu-algorithm', 'cgbn', '--param', 'm0',
                                 '-d', str(args.device), '-sigma', '26', '-gpucurves', '1', '-save', str(live_save),
                                 '1000', '0'], cwd=out, env=env, input='(2^521-1)\n', capture_output=True,
                                text=True, errors='replace', timeout=60)
        (out / 'execution_stage1.log').write_text(stage1.stdout+stage1.stderr, encoding='utf-8')
        assert stage1.returncode == 0 and live_save.is_file(), stage1.stdout+stage1.stderr
        run('execution_direct', ['--save', live_save, '--b2', 115000000, '--d', 30030,
                                 '--log-level', 'curve', '--tune-runtime', 0, '--results', out/'direct.jsonl'])
        direct = (out / 'execution_direct.log').read_text(encoding='utf-8')
        assert 'B1=1000 B2=115000000 D=30030 P=2880' in direct
        assert direct.index('stage2_execution_plan:') < direct.index('stage2_result:') < direct.index('curve_done:')
        assert 'stage2_execution_memory: scope=cuda_vram arena_cap_mib=' in direct

        queue_save = out / 'execution_queue.save'
        queue_save.write_bytes(live_save.read_bytes())
        live_queue = out / 'execution_worktodo.txt'
        live_queue.write_text('ECMSTAGE2N="execution_queue.save",0,0,1\n', encoding='ascii')
        run('execution_queue', ['--worktodo', live_queue, '--once', '--auto-min-b2', 115000000,
                                '--auto-max-b2', 115000000, '--d', 30030, '--log-level', 'curve',
                                '--tune-runtime', 0, '--results', out/'queue.jsonl'])
        queued = (out / 'execution_queue.log').read_text(encoding='utf-8')
        assert 'B1=1000 B2=115000000 D=30030 P=2880' in queued
        assert queued.index('stage2_execution_plan:') < queued.index('stage2_execution_estimate:') < queued.index('curve_done:')
        assert 'stage1_s_per_curve=2.874' in queued and 'guarded_ratio=' in queued
        assert not live_queue.read_text(encoding='ascii').strip()
    assert tomllib.loads(tune.read_text(encoding='utf-8'))['profile']['format'] == 24
    assert tune.read_text(encoding='utf-8') == initial
    print(json.dumps({'baseline': baseline, 'time_band': band}, indent=2))


if __name__ == '__main__':
    main()
