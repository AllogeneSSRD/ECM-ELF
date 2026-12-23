"""Production CUDA Auto B2 on an isolated save, tune file and work queue."""
import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import re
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
[worker.3]
device = "cpu"
stage2_cpu_threads = 1
cpu_memory_mib = 96
b2_ratio = 5000
[worker.4]
device = "cpu"
b2 = 199999999
b2_ratio = 5000
[worker.5]
device = "cpu"
b2_ratio = 0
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
                            (selected['T1'] + selected['rank_seconds']))
        assert selected['adjustment_ratio'] == adjust
        assert selected['requested_B2'] <= selected['B2'] <= 120000000
        assert any(row.get('B2') == selected['B2'] and row.get('D') == selected['D'] for row in rows[1:])
        return selected

    baseline = plan('unconstrained')
    unconstrained = auto[:-4]
    relative = next(row for row in run('default_relative_window', unconstrained)
                    if row.get('type') == 'auto_b2')
    assert 100000 <= relative['requested_B2'] <= relative['B2'] <= 1000000000
    run('default_relative_floor', [*unconstrained, '--auto-max-b2', 99999], 'empty search interval')
    run('relative_cap', [*unconstrained, '--auto-min-b2', 1000000001, '--auto-max-b2', 1500000000],
        'empty search interval')
    higher = plan('adjusted', ['--ecm-stage2-adjust-ratio', 3], adjust=3)
    assert higher['B2'] <= baseline['B2']
    band = plan('time_band', ['--ecm-stage2-time-ratio-min', baseline['stage2_ratio'] * .97,
                              '--ecm-stage2-time-ratio-max', baseline['stage2_guarded_ratio'] * 1.03])
    assert band['stage2_ratio'] >= band['stage2_ratio_min']
    assert band['stage2_guarded_ratio'] <= band['stage2_ratio_max']
    run('time_cap_refused', [*auto, '--ecm-stage2-time-ratio-max', 1e-9],
        'requested Stage2/Stage1 time range')
    run('reversed_band', [*auto, '--ecm-stage2-time-ratio-min', 2, '--ecm-stage2-time-ratio-max', 1],
        'minimum exceeds maximum')
    run('rounding_cannot_cross_cap', [*auto, '--auto-min-b2', 90000000, '--auto-max-b2', 90000000,
                                     '--b2-round-chain', 1], 'no costed candidate')
    queue = out / 'worktodo.txt'
    queue_row = 'ECMSTAGE2N="input.save",0,0,1\n'
    queue.write_text(queue_row, encoding='ascii')
    run('queue_cap_refused', ['--worktodo', queue, '--once', '--d', 30030,
                             '--auto-min-b2', 20000000, '--auto-max-b2', 120000000,
                             '--ecm-stage2-time-ratio-max', 1e-9], 'requested Stage2/Stage1 time range')
    assert queue.read_text(encoding='ascii') == queue_row
    run('time_override_removed', [*auto, '--stage1-seconds-per-curve', 3], '--stage1-seconds-per-curve')
    run('csv_override_removed', [*auto, '--stage1-cost-csv', 'old.csv'], '--stage1-cost-csv')
    if not args.legacy_exe:
        exact = ['--d', 30030, '--auto-min-b2', 115000000, '--auto-max-b2', 115000000, '--b2-round-chain', 0]
        existing = next(row for row in run('preplan_baseline', ['--save', save, '--plan-only', '--auto-b2',
                                                               '--target-factor-bits', 115, *exact])
                        if row.get('type') == 'auto_b2')
        preplan = ['--preplan', '--mersenne', 521, '--b1', 1000, *exact]
        run('preplan_bits', [*preplan, '--target-factor-bits', 115, '--factor-bits', '115,130,145',
                             '--b2', 200000000000])
        bits_report = (out / 'preplan_bits.log').read_text(encoding='utf-8')
        assert 'ECM-ELF preplan | M521 | CUDA device' in bits_report
        assert existing['B2'] == 115000000
        assert f"Using B1=1.0e3, B2=115e6 (effective), D={existing['D']}" in bits_report
        assert 'Optimized for a 115-bit factor' in bits_report
        assert 'Stage 2 VRAM' in bits_report and '[arena cap ' in bits_report
        assert 'Digits~' in bits_report and 'EDS-GW/GW' in bits_report
        assert 'CPU worker 3 | 1 threads | RAM budget 96 MiB' in bits_report
        assert bits_report.index('B2 ratio') < bits_report.index('RAM GB GW/EDS')
        if (args.exe.resolve().parent / 'gwnum.dll').is_file():
            projected = next(line.split() for line in bits_report.splitlines() if ' 39.5 ' in line)
            assert projected[7].startswith('~') and projected[9].endswith('x'), projected
            if os.name == 'nt' and ctypes.windll.kernel32.GetActiveProcessorGroupCount() == 1:
                allowed, system = ctypes.c_size_t(), ctypes.c_size_t()
                assert ctypes.windll.kernel32.GetProcessAffinityMask(
                    ctypes.c_void_p(-1), ctypes.byref(allowed), ctypes.byref(system))
                cpus = [cpu for cpu in range(allowed.value.bit_length()) if allowed.value & (1 << cpu)]
                if len(cpus) >= 2:
                    original = config.read_text(encoding='utf-8')
                    gpu_pool = ','.join(map(str, cpus[1:]))
                    separate = original.replace('[worker.3]\n',
                        f'[worker.1]\ndevice = "gpu"\ncpu_affinity = "{gpu_pool}"\n'
                        f'[worker.3]\ncpu_affinity = "{cpus[0]}"\n')
                    config.write_text(separate, encoding='utf-8')
                    try:
                        run('preplan_disjoint_affinity', [*preplan, '--target-factor-bits', 115,
                                                         '--factor-bits', 115, '--b2', 100000000])
                    finally:
                        config.write_text(original, encoding='utf-8')
                    disjoint_report = (out / 'preplan_disjoint_affinity.log').read_text(encoding='utf-8')
                    assert 'M521 | CUDA device' in disjoint_report and 'CPU worker 3 | 1 threads' in disjoint_report
                    assert 'logical CPU' not in disjoint_report, disjoint_report
                    cpu_row = next(line.split() for line in disjoint_report.splitlines() if line.strip().startswith('35.0 '))
                    assert cpu_row[3] == '100e6' and cpu_row[5] != '-/-', cpu_row
        run('preplan_cpu_override', [*preplan, '--target-factor-bits', 115, '--factor-bits', '130',
                                     '--cpu-worker', 3, '--memory-mib', 48, '--b2', 240372701414])
        override_report = (out / 'preplan_cpu_override.log').read_text(encoding='utf-8')
        assert 'CPU worker 3 | 1 threads | RAM budget 48 MiB' in override_report
        if (args.exe.resolve().parent / 'gwnum.dll').is_file():
            limited = next(line.split() for line in override_report.splitlines() if ' 39.5 ' in line)
            assert all(0 < float(value) <= 0.05 for value in limited[5].split('/')), limited
        run('preplan_digits', [*preplan, '--target-factor-digits', 35, '--factor-digits', '35:70:35',
                               '--b2', 2000000000000000])
        digits_report = (out / 'preplan_digits.log').read_text(encoding='utf-8')
        assert 'Optimized for a 35-digit factor' in digits_report
        assert '114.6' in digits_report and '230.9' in digits_report
        assert '2.00e15*' in digits_report and 'GWNUM B2 limit = 1e15' in digits_report
        run('preplan_standard_b1', ['--preplan', '--mersenne', 521, '--param', 'e', *exact,
                                    '--target-factor-digits', 50, '--factor-digits', '25:75:5'])
        standards = (out / 'preplan_standard_b1.log').read_text(encoding='utf-8')
        assert 'Using B1=44e6, B2=115e6 (effective)' in standards
        rows = {int(cells[0]): cells[2:4] for line in standards.splitlines()
                if (cells := line.split()) and len(cells) == 10 and cells[0].isdigit()}
        assert [rows[d][0] for d in range(25, 76, 5)] == [
            '50e3', '250e3', '1.0e6', '3.0e6', '11e6', '44e6',
            '110e6', '260e6', '800e6', '2.4e9', '7.2e9',
        ], rows
        assert 'CPU worker 3 | 1 threads | RAM budget 96 MiB | B2 source: Auto B2' in standards
        assert 'ET = GWNUM expected time' not in standards
        assert 'B2 ratio = B2/B1' not in standards
        assert 'Displayed bounds are rounded down' not in standards
        if (args.exe.resolve().parent / 'gwnum.dll').is_file():
            assert all(100 * b1 <= float(rows[d][1]) <= min(1e14, 1000000 * b1)
                       for d, b1 in [(25, 50000), (50, 44000000), (75, 7200000000)]), rows
        run('preplan_configured_ratio', [*preplan, '--factor-digits', 35, '--cpu-worker', 3])
        ratio = (out / 'preplan_configured_ratio.log').read_text(encoding='utf-8')
        assert 'B2 source: b2_ratio=5000' in ratio
        cells = next(line.split() for line in ratio.splitlines() if line.startswith('     35 '))
        assert cells[3].rstrip('*') == '5.00e6' and cells[4] == '5000x', cells
        run('preplan_configured_b2', ['--preplan', '--mersenne', 521, '--b1', 12999, '--d', 30030,
                                     '--auto-min-b2', 115999999, '--auto-max-b2', 115999999,
                                     '--b2-round-chain', 0, '--factor-digits', 35, '--cpu-worker', 4])
        configured = (out / 'preplan_configured_b2.log').read_text(encoding='utf-8')
        assert 'Using B1=12e3, B2=115e6 (effective)' in configured
        assert 'B2 source: configured b2' in configured
        cells = next(line.split() for line in configured.splitlines() if line.startswith('     35 '))
        if (args.exe.resolve().parent / 'gwnum.dll').is_file():
            assert cells[2:5] == ['12e3', '199e6', '15386x'], cells
        run('preplan_absolute_cap', ['--preplan', '--mersenne', 521, '--b1', 1000000000,
                                    '--auto-min-b2', 100000000000001, '--cpu-worker', 5],
            'empty search interval')
        run('preplan_above_previous_cap', ['--preplan', '--mersenne', 521, '--param', 'e', '--b1', 10000000,
                                          '--auto-min-b2', 2700000000000, '--d', 1381380, '--b2-round-chain', 0,
                                          '--factor-digits', 40, '--cpu-worker', 5])
        above_previous_cap = (out / 'preplan_above_previous_cap.log').read_text(encoding='utf-8')
        assert 'B2=2.70e12 (effective)' in above_previous_cap, above_previous_cap
        run('preplan_no_b2', [*preplan, '--factor-digits', 35, '--cpu-worker', 5])
        automatic = (out / 'preplan_no_b2.log').read_text(encoding='utf-8')
        assert 'B2 source: Auto B2' in automatic and 'CPU B2 needs' not in automatic
        if (args.exe.resolve().parent / 'gwnum.dll').is_file():
            cells = next(line.split() for line in automatic.splitlines() if line.startswith('     35 '))
            assert 100000 <= float(cells[3]) <= 1000000000 and cells[5] != '-/-', cells
            dual = re.search(r'CPU Auto B2: tier=35 .*selected=(gwpoly|eds-gw) B2=(\d+) .*'
                             r'gwpoly_B2=(\d+) gwpoly_ET_seconds=([\d.]+) '
                             r'eds-gw_B2=(\d+) eds-gw_ET_seconds=([\d.]+)', automatic)
            assert dual, automatic
            backend, selected, tree_b2, tree_et, eds_b2, eds_et = dual.groups()
            assert all(100000 <= int(b2) <= 1000000000 for b2 in (tree_b2, eds_b2)), automatic
            expected = 'gwpoly' if float(tree_et) <= float(eds_et) else 'eds-gw'
            assert backend == expected and selected == (tree_b2 if backend == 'gwpoly' else eds_b2), automatic
        run('preplan_cold_edwards', [*preplan, '--param', 'edwards', '--factor-digits', '35',
                                    '--stage1-tune-file', out / 'missing_edwards.toml'])
        cold_report = (out / 'preplan_cold_edwards.log').read_text(encoding='utf-8')
        assert 'Edwards AM' in cold_report and 'B2=115e6 (effective)' in cold_report
        assert 'Provisional plan' in cold_report and '[Stage 2 only]' in cold_report and '[unverified, allowed' in cold_report
        run('preplan_outside_ratio', [*preplan, '--param', 'm0', '--factor-digits', '35',
                                      '--ecm-stage2-time-ratio-max', '1e-8'], 'outside allowed ratio')
        outside = (out / 'preplan_outside_ratio.log').read_text(encoding='utf-8')
        assert 'B2=115e6 (effective)' in outside and 'allowed off - 1e-08x' in outside
        for parameter in (1, 2, 3):
            run(f'preplan_param{parameter}', [*preplan, '--param', f'm{parameter}', '--factor-digits', '35'])
            variant = (out / f'preplan_param{parameter}.log').read_text(encoding='utf-8')
            assert f'Montgomery PARAM{parameter}' in variant and 'B2=115e6 (effective)' in variant
            assert 'CUDA model only' in variant and 'Provisional plan' in variant
        run('preplan_wide_cuda', ['--preplan', '--mersenne', 19037, '--param', 'e', '--target-factor-digits', 40,
                                 '--factor-digits', 40, '--auto-min-b2', 600000000, '--auto-max-b2', 600000000,
                                 '--d', 60060, '--b2-round-chain', 0])
        wide_cuda = (out / 'preplan_wide_cuda.log').read_text(encoding='utf-8')
        assert 'M19037 | CUDA device' in wide_cuda and 'B2=600e6 (effective)' in wide_cuda
        assert 'wide_stage2_analytic_projection' in wide_cuda and 'Stage 2 VRAM' in wide_cuda
        if (args.exe.resolve().parent / 'gwnum.dll').is_file():
            reference = re.search(r'T1_seconds=([\d.]+) T1_source=cpu-edwards-(?:arithmetic-)?projection', wide_cuda)
            assert reference and float(reference[1]) > 0, wide_cuda
        if (args.exe.resolve().parent / 'gwnum.dll').is_file():
            run('preplan_wide_cpu', ['--preplan', '--mersenne', 65537, '--b1', 1000000, '--b2', 100000000,
                                    '--factor-digits', 40, '--memory-mib', 512])
            wide_cpu = (out / 'preplan_wide_cpu.log').read_text(encoding='utf-8')
            assert 'M65537 | CPU Edwards AM' in wide_cpu and 'Showing CPU Stage2 plans for 65537 bits' in wide_cpu
            cells = next(line.split() for line in wide_cpu.splitlines() if line.startswith('     40 '))
            assert cells[3] == '100e6' and cells[5] != '-/-' and cells[7].startswith('~'), cells
        run('preplan_unrepresentable_exponent', ['--preplan', '--mersenne', 4294967296],
            'representable exponent')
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

        for enabled in (0, 1):
            settings = config.read_text(encoding='utf-8')
            config.write_text(settings.replace('[stage2]', f'[stage2]\necm_stage2_adjust = {enabled}'),
                              encoding='utf-8')
            try:
                name = f'execution_adjust_{enabled}'
                (out / f'{name}.save').write_bytes(live_save.read_bytes() * 4)
                live_queue.write_text(f'ECMSTAGE2N="{name}.save",0,0,4\n', encoding='ascii')
                run(name, ['--worktodo', live_queue, '--once', '--auto-min-b2', 115000000,
                           '--auto-max-b2', 115000000, '--d', 30030, '--log-level', 'curve',
                           '--tune-runtime', 0, '--tune-error-limit', 1,
                           '--ecm-stage2-adjust-ratio', 10, '--results', out/f'{name}.jsonl'])
                adjusted = (out / f'{name}.log').read_text(encoding='utf-8')
                ratios = re.findall(r'stage2_execution_estimate: .*? adjustment_ratio=(\S+)', adjusted)
                assert len(ratios) == 4 and float(ratios[0]) == 10, adjusted
                if enabled:
                    assert 'stage2_time_adjust: backend=cuda' in adjusted and float(ratios[-1]) <= 3, adjusted
                    saved = tomllib.loads(config.read_text(encoding='utf-8'))
                    ratio = saved['worker']['1']['ecm_stage2_adjust_ratio']
                    assert 'stage2_time_adjust_saved: worker=1' in adjusted and 1 / 3 <= ratio <= 3, saved
                else:
                    assert 'stage2_time_adjust:' not in adjusted and all(float(ratio) == 10 for ratio in ratios), adjusted
                    assert 'ecm_stage2_adjust_ratio' not in config.read_text(encoding='utf-8')
            finally:
                config.write_text(settings, encoding='utf-8')
    assert tomllib.loads(tune.read_text(encoding='utf-8'))['profile']['format'] == 24
    assert tune.read_text(encoding='utf-8') == initial
    print(json.dumps({'baseline': baseline, 'time_band': band}, indent=2))


if __name__ == '__main__':
    main()
