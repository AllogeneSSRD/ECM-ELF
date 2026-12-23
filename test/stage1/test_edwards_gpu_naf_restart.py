"""Real stopped workers: saved binary/NAF modes and random sigma restore."""
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'support'))
from stage_cli import clean_env, fresh_dir, sha256 as sha
from stage1_worker import pausable_process, worker_calls
from test_edwards_gpu_pipeline import checkpoint, records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--stage1', type=Path, required=True)
    p.add_argument('--naf-baseline', type=Path, help='Old seven-tier NAF worker for cross-container V2 restore')
    p.add_argument('--toml-baseline', action='store_true', help='Use v4 TOML for the supplied baseline workers')
    p.add_argument('--device', type=int, default=1)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    old, new = a.baseline.resolve(), a.stage1.resolve()
    out = fresh_dir(a.output)
    report = dict(baseline_sha256=sha(old), stage1_sha256=sha(new), tool_sha256=sha(__file__),
        oracle_sha256=sha(Path(__file__).with_name('test_edwards_gpu_pipeline.py')),
        device=a.device, checks=[], complete=False)
    env = clean_env('ECM_', 'NTT_')
    call, persist = worker_calls(out, env, report)
    cases=[
        ('binary_saved_mode', old, 347, 4, True, 0, 0),
        ('naf_v2', new, 347, 4, True, 8, 5),
        ('naf_random', new, 521, 2, False, 6, 4)]
    if a.naf_baseline:
        previous=a.naf_baseline.resolve()
        report['naf_baseline_sha256']=sha(previous)
        cases.append(('naf_v2_old_tier',previous,677,2,True,8,5))
    for name, source, bits, count, fixed, window, doubling in cases:
        folder = out/name; folder.mkdir(); ini = folder/'ecm.toml'; queue = folder/'worktodo.txt'; finished = folder/'finished.txt'
        task = f'ECM2=1,2,{bits},-1,100000,0,{count}'+(',20260922' if fixed else '')+'\n'
        queue.write_text(task)
        base_ini = f'curve=ed\ntarget=gpu\ndevice={a.device}\nckpt_seconds=0.001\nckpt_backups=2\nworktodo={queue}\nfinished={finished}\ntmp_dir={folder}\nlog_file=\n'
        base_toml = ('config_version=4\n[shared]\nworktodo_file="worktodo.txt"\n'
                     'finished_file="finished.txt"\nlog_file=""\n[stage1]\nparam="e"\n'
                     f'target="gpu"\nstage1_gpu_backend="cuda"\nstage1_gpu_device={a.device}\n'
                     f'gpu_algorithm="cgbn"\nstage1_save_dir="{folder.as_posix()}"\n'
                     'checkpoint_interval_seconds=0.001\ncheckpoint_backups=2\nhandoff_mode="off"\n')
        if source == new or a.toml_baseline:
            ini.write_text(base_toml + f'edwards_naf_window_bits={window}\n')
            starter = [str(source), '--config', str(ini)]
        else:
            legacy = folder/'legacy.ini'
            legacy.write_text(base_ini + f'naf_w={window}\n')
            starter = [str(source), '-ini', str(legacy)]
        child_env = env | ({'ECM_EDWARDS_DBL_ALGO': str(doubling)} if doubling else {})
        if not window:child_env['ECM_EDWARDS_STAGE1_ALGO']='binary'
        with pausable_process(starter, out, child_env, out / (name + '_stopped.log')) as (proc, stop):
            deadline = time.monotonic()+120
            ready=False
            while not ready and time.monotonic() < deadline:
                assert proc.poll() is None, ('worker finished before checkpoint', name)
                candidates=[v for v in list(folder.glob('*.gpu.ckpt'))+list(folder.glob('.e_s1_*.ckpt')) if '.bak' not in v.name]
                for candidate in candidates:
                    try:ready=checkpoint(candidate)['done']>0
                    except (AssertionError,ValueError,PermissionError,FileNotFoundError):continue
                    if ready:break
                time.sleep(0.01)
            assert ready
            stop_started=time.monotonic()
            stop()
            assert proc.wait(timeout=120) != 0
            stop_latency=time.monotonic()-stop_started
        assert queue.read_text() == task and not finished.exists()
        primary = next(v for v in list(folder.glob('*.gpu.ckpt'))+list(folder.glob('.e_s1_*.ckpt')) if '.bak' not in v.name); frozen = out/(name+'_checkpoint.txt'); frozen.write_bytes(primary.read_bytes())
        data = checkpoint(primary)
        if name=='naf_v2_old_tier':
            assert 'container_bits=1024' in (out/(name+'_stopped.log')).read_text(encoding='utf-8')
        assert (data['window'], data['doubling'], data['b1'], data['count']) == (window, doubling, 100000, count)
        assert 0 < data['done'] < data['total']
        ini.write_text(base_toml + 'edwards_naf_window_bits=3\n')
        text = call(name+'_resume', [new, '--config', ini], extra={
            'ECM_EDWARDS_STAGE1_ALGO': 'binary' if window else 'naf',
            **({'ECM_EDWARDS_DBL_ALGO': '4' if doubling == 5 else '5'} if window else {}),
        })
        assert f'window={window} doubling={doubling}' in text and 'GPU Edwards resume:' in text
        if name=='naf_v2_old_tier': assert 'container_bits=768' in text
        assert not queue.read_text().strip() and finished.exists() and not list(folder.glob('.e_s1_*.ckpt'))
        if primary.name.endswith('.gpu.ckpt'):assert primary.read_bytes()==frozen.read_bytes()
        rows = records(next(folder.glob('e_*.save')))
        assert [r[2] for r in rows] == sorted(r['sigma'] for r in data['rows'])
        # Binary and NAF have identical affine endpoints; independently validate
        # all rows above, then compare with fresh explicitly selected NAF runs.
        for index, row in enumerate(rows):
            save = out/f'{name}_full_{index}.save'
            call(f'{name}_full_{index}', [new, '--curve', 'ed', '--target', 'gpu', '-d', a.device,
                '--naf-w', window or 6, '-sigma', row[2], '-gpucurves', 1, '--tmp-dir', out/f'{name}_tmp_{index}',
                '-save', save, 100000, 0], f'(2^{bits}-1)\n'.encode(),
                extra={'ECM_EDWARDS_DBL_ALGO': str(doubling or 4)})
            assert records(save) == [row]
        report.setdefault('restarts', []).append(dict(name=name, columns=data['done'], total=data['total'],
            saved_format=data['tag'],window=window, doubling=doubling, sigmas=[r['sigma'] for r in data['rows']], checkpoint_sha256=sha(frozen),
            signal_to_exit_seconds=stop_latency))
    report['complete'] = True; persist()


if __name__ == '__main__': main()
