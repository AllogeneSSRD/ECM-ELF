"""Check one Edwards worker workflow in a fresh evidence directory."""
import argparse
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'test/support'))
from stage_cli import clean_env, fresh_dir, sha256 as sha, write_json
from stage1_worker import worker_calls
from test_edwards_gpu_pipeline import records, curve, values, stage1, mont


def boundaries(a, report, call):
    """Representative tiers and fail-closed publication."""
    s1, s2, out = a.stage1, a.stage2, a.output
    for bits in (1279, 4423, 8191, 9689):
        save = out/f'm{bits}.save'
        call(f'stage1_m{bits}', [s1, '--curve', 'ed', '--target', 'gpu', '-d', a.device,
            '-sigma', 20260922, '-gpucurves', 1, '--tmp-dir', out/f'tmp_{bits}', '-save', save, 20, 20],
            str((1 << bits)-1).encode())
        n, x, sigma, _, status = records(save)[0]; assert status == 'POINT'
        if bits == 9689:
            ini = out/'s2.ini'; ini.write_text(f'device={a.device}\n')
            result = out/'wide.jsonl'; debug = out/'wide_debug.log'
            call('stage2_m9689', [s2, '--ini', ini, '--save', save, '--b2', 13230, '--d', 210,
                 '--device', a.device, '--results', result, '--log', out/'wide_engine.log',
                 '--debug-log-file', debug, '--short-calibration', 0, '--tune-runtime', 0, '--factor-only'])
            row = json.loads(result.read_text().splitlines()[-1]); a24, _ = curve(n, sigma)
            expected = values(n, x, a24, 13230)
            found = re.findall(r'descent_values:.*?hash=(\d+)', debug.read_text(encoding='utf-8'))
            assert found and found[-1] == expected and not row['factors'] and not row['bad_factors']
            report['checks'][-1]['independent_leaf_hash'] = expected
    save = out/'sigma64.save'
    common = [s1, '--curve', 'ed', '--target', 'gpu', '-d', a.device,
              '-sigma', (1 << 64)-1, '--tmp-dir', out/'sigma64_tmp', '-save', save]
    call('sigma64', [*common, '-gpucurves', 1, 20, 20], str((1 << 127)-1).encode())
    assert records(save)[0][2] == (1 << 64)-1
    text = call('reject_sigma_wrap', [*common, '-gpucurves', 2, 20, 20], str((1 << 127)-1).encode(), good=False)
    assert 'exceeds 2^64-1' in text
    text = call('reject_lcm12', [*common, '-gpucurves', 1, '--lcm', 12, 20, 20], str((1 << 127)-1).encode(), good=False)
    assert '48*lcm' in text
    # An unwritable destination is a failed publication, not a finished task.
    failed = out/'publication_failure'; failed.mkdir()
    (failed/'e_m127_20.save').mkdir()
    todo = failed/'worktodo.txt'; finished = failed/'finished.txt'; ini = failed/'ecm.toml'
    task = 'ECM2=1,2,127,-1,20,0,1,17\n'; todo.write_text(task)
    ini.write_text(f'curve=ed\ntarget=gpu\ndevice={a.device}\nworktodo={todo}\nfinished={finished}\ntmp_dir={failed}\nlog_file=\n')
    text = call('publication_failure', [s1, '-ini', ini], good=False)
    assert todo.read_text() == task and not finished.exists() and 'publication failed' in text


def metadata(a, report, call):
    """Replay worker output through GUI persistence."""
    s1, s2, out, probe = a.stage1, a.stage2, a.output, a.probe

    def replay(name, stage, log, model):
        result = out/(name+'.jsonl')
        call(name, [probe, stage, log, result, model])
        rows = [json.loads(line) for line in result.read_text().splitlines()]
        assert rows and all(row['execution_target'] == 'gpu' for row in rows)
        for row in rows:
            if row['curve_model'] == 'ed': assert 'param' not in row
            else: assert row['curve_model'] == 'mont' and row['param'] == 0
        return rows
    n = 1009*((1 << 127)-1)
    text = call('stage1_cli', [s1, '--curve', 'ed', '--target', 'gpu', '-d', a.device, '-sigma', 17,
        '-gpucurves', 1, '--tmp-dir', out/'cli_tmp', '-save', out/'cli.save', 1000, 1000], str(n).encode())
    assert 'curve_model=ed execution_target=gpu' in text
    rows = replay('gui_stage1_cli', 'stage1', out/'stage1_cli.log', 'ed')
    assert rows[0]['sigma'] == 17 and rows[0]['factors'] == ['1009']
    queue = out/'worktodo.txt'; finished = out/'finished.txt'; ini1 = out/'stage1.ini'
    queue.write_text('ECM2=1009,2,127,-1009,1000,0,1,17\n')
    ini1.write_text(f'curve=ed\ntarget=gpu\ndevice={a.device}\nworktodo={queue}\nfinished={finished}\ntmp_dir={out/"queue_tmp"}\nlog_file=\n')
    text = call('stage1_queue', [s1, '-ini', ini1])
    assert 'Edwards Atkin-Morain' in text and 'param3' not in text
    replay('gui_stage1_queue', 'stage1', out/'stage1_queue.log', 'ed')
    save = out/'ed_point.save'; n = 10007*((1 << 127)-1)
    call('stage1_point', [s1, '--curve', 'ed', '--target', 'gpu', '-d', a.device, '-sigma', 17,
        '-gpucurves', 1, '--tmp-dir', out/'point_tmp', '-save', save, 20, 20], str(n).encode())
    ini2 = out/'stage2.ini'; ini2.write_text(f'device={a.device}\n')
    def stage2(name, source, b2, extra=None):
        return call(name, [s2, '--ini', ini2, '--save', source, '--b2', b2, '--d', 210,
            '--device', a.device, '--results', out/(name+'_engine.jsonl'), '--log', out/(name+'_engine.log'),
            '--short-calibration', 0, '--tune-runtime', 0, '--factor-only', *(extra or [])])
    ed = stage2('stage2_ed', save, 40000)
    rows = replay('gui_stage2_ed', 'stage2', out/'stage2_ed.log', 'ed')
    assert rows[0]['factors'] == ['10007'] and rows[0]['sigma'] == 17
    n = (1 << 128)+1; point = mont.stage1(26, 1000, n); mont_save = out/'mont_point.save'
    mont_save.write_text(f'METHOD=ECM; SIGMA=26; B1=1000; N=0x{n:x}; X=0x{point["x"]:x};\n')
    legacy = stage2('stage2_mont', mont_save, 1000000)
    rows = replay('gui_stage2_mont', 'stage2', out/'stage2_mont.log', 'mont')
    assert rows[0]['factors'] == ['59649589127497217'] and rows[0]['sigma'] == 26
    quiet = stage2('stage2_ed_quiet', save, 40000, ['--log-level', 'quiet', '--gui-events'])
    result_lines = [line for line in quiet.splitlines() if line.startswith('stage2_result:')]
    assert len(result_lines) == 1 and 'curve_model=ed' in result_lines[0] and 'sigma=17' in result_lines[0]
    quiet_log = out/'quiet_result_only.log'; quiet_log.write_text(result_lines[0]+'\n')
    replay('gui_stage2_quiet', 'stage2', quiet_log, 'ed')
    mixed = out/'mixed_pipe.log'; mixed.write_text(ed+'\n'+legacy+'\n'+result_lines[0]+'\n')
    rows = replay('gui_mixed_models', 'stage2', mixed, 'mixed')
    assert [row['curve_model'] for row in rows] == ['ed', 'mont', 'ed']


def small_primes(a, report, call):
    from test_edwards_gpu_large_bounds import save_rows

    s1, s2, out = a.stage1, a.stage2, a.output
    ini = out/'ecm.toml'; ini.write_text(f'device={a.device}\n')
    for label, prime, sigma, ell in [('unit', 1, 17, None), ('p131_q3', 131, 31, 3),
                                    ('p67_q5', 67, 19, 5), ('p97_q7', 97, 26, 7)]:
        n = prime*((1 << 127)-1); save = out/(label+'.save')
        a24, rx, rz = stage1(n, sigma, 2)
        assert math.gcd(a24*(a24-1), n) == 1 and math.gcd(rz, n) == 1
        qx = rx*pow(rz, -1, n) % n
        assert math.gcd(qx, n) == 1
        oracle = {q: math.gcd(mont.ladder(q, qx, 1, a24, n)[1], n) for q in (3, 5, 7)}
        if ell:
            assert oracle[ell] == prime and mont.ladder(ell, qx, 1, a24, n)[0] % prime != 0
        call(label+'_stage1', [s1, '--curve', 'ed', '--target', 'gpu', '-d', a.device, '-sigma', sigma,
             '-gpucurves', 1, '-save', save, '--tmp-dir', out/(label+'_tmp'), 2, 2], str(n).encode())
        got = save_rows(save)
        assert len(got) == 1 and got[0]['status'] == 'POINT' and got[0]['x'] == qx
        name = label+'_reuse1'; result = out/(name+'.jsonl'); debug = out/(name+'_debug.log')
        call(name, [s2, '--ini', ini, '--save', save, '--b2', 1000, '--d', 210, '--device', a.device,
             '--short-calibration', 0, '--tune-runtime', 0, '--factor-only', '--results', result,
             '--log', out/(name+'_engine.log'), '--debug-log-file', debug], extra={'NTT_SMALL_PRIME_REUSE': '1'})
        row = json.loads(result.read_text().splitlines()[-1]); text = debug.read_text(encoding='utf-8')
        assert row['curve'] == 'ed' and row['param'] is None and not row['bad_factors']
        assert all(1 < int(f) < n and n % int(f) == 0 for f in row['factors'])
        assert sorted(row['factors']) == ([str(prime)] if ell else [])
        if ell is None:
            expected = values(n, qx, a24, 1000)
            assert re.findall(r'descent_values:.*?hash=(\d+)', text)[-1] == expected
        line = re.findall(r'^small_prime_reuse: (.*)$', text, re.M)[-1]
        fields = dict(re.findall(r'(\w+)=(\S+)', line))
        assert fields['primes'] == '26' and fields['bad'] == '0' and fields['requested'] == '1'
        assert int(fields['reused']) == int(fields['checked']) == 23 and int(fields['fallback']) == 3
        report['checks'][-1].update(direct_prime_gcd={str(q): str(g) for q, g in oracle.items()},
            small_prime_proof=fields, stage2_point_source='gpu_save')
        write_json(out / 'summary.json', report)
        if ell is None:
            rejected = call('reject_disabled_production_cache', [s2, '--ini', ini, '--save', save,
                '--b2', 1000, '--d', 210, '--device', a.device, '--results', out/'rejected.jsonl'],
                extra={'NTT_SMALL_PRIME_REUSE': '0'}, good=False)
            assert 'requires NTT_SMALL_PRIME_REUSE=1' in rejected and not (out/'rejected.jsonl').exists()


CASES = {'boundaries': boundaries, 'metadata': metadata, 'small-primes': small_primes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--stage1', type=Path, required=True)
    parser.add_argument('--stage2', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', type=int, default=1)
    parser.add_argument('--probe', type=Path, help='Required only for metadata')
    a = parser.parse_args()
    if not __debug__:
        parser.error('These checks require Python assertions')
    if (a.case == 'metadata') != (a.probe is not None):
        parser.error('--probe is required for metadata and invalid for the other cases')
    a.stage1, a.stage2 = a.stage1.resolve(), a.stage2.resolve()
    a.output = fresh_dir(a.output, allow_empty=True)
    env = clean_env('NTT_')
    report = dict(device=a.device, checks=[], complete=False, formal_performance_samples=0)
    source = Path(__file__)
    oracle = source.with_name('test_edwards_gpu_pipeline.py')
    if a.case == 'boundaries':
        report.update(stage1_sha256=sha(a.stage1), stage2_sha256=sha(a.stage2),
                      test_sha256=sha(source), oracle_sha256=sha(oracle))
        env.update(NTT_S4_DESCENT_CHECK='1', NTT_NO_PROGRESS='1')
    else:
        identity = dict(stage1=sha(a.stage1), stage2=sha(a.stage2), test=sha(source))
        if a.case == 'metadata':
            a.probe = a.probe.resolve()
            identity.update(probe=sha(a.probe), reference=sha(ROOT / 'tools/stat/suyama_mont_ref.py'))
        else:
            identity.update(reference=sha(oracle), parser=sha(source.with_name('test_edwards_gpu_large_bounds.py')))
            env.update(NTT_NO_PROGRESS='1', NTT_SMALL_PRIME_CHECK='1', NTT_S4_DESCENT_CHECK='1')
        report['identity'] = identity
    (a.output / 'collector.py').write_bytes(source.read_bytes())
    call, persist = worker_calls(a.output, env, report, timeout=600 if a.case == 'boundaries' else 300)
    persist()
    CASES[a.case](a, report, call)
    report['complete'] = True
    persist()
    print('PASS', a.case, flush=True)


if __name__ == '__main__':
    main()
