"""Exact calibration bounds must ignore the production B2-rounding request.

All runs use a frozen save and fresh profiles; plan-only never consumes a queue.
--expect-bug retains a before-fix reproduction, including passing controls.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import sys
import tomllib

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/bench'))
from stage2_probe import (allowed_processes, copy_worker, fresh_dir, read_log, run_monitored,
                          sha256 as sha, worker_environment)
from bench_stage2_version import write
from bench_stage2_runtime_matrix import completed_records
from gpu_telemetry import TelemetryRecorder
from result_format import normalize_result
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage2_tune_tables import summaries


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('stage2','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--save',type=Path,required=True,help='Frozen no-factor cost-probe save with B1=20')
    p.add_argument('--device',type=int,default=1)
    p.add_argument('--allow-gpu-pid',action='append',type=int,default=[])
    p.add_argument('--expect-bug',action='store_true')
    p.add_argument('--run-curve',action='store_true',help='Also finish short_on as useful Stage2 work, not only plan it')
    a=p.parse_args();a.stage2=a.stage2.resolve()
    if a.expect_bug and a.run_curve:p.error('--run-curve requires the fixed implementation')
    for source in (a.stage2,a.stage2.parent/'gmp-10.dll',a.save):
        if not source.is_file():raise FileNotFoundError(source)
    b1=re.search(r'\bB1\s*=\s*(\d+)',a.save.read_text(encoding='utf-8-sig'))
    if not b1 or int(b1[1])!=20:p.error('--save must be a no-factor cost probe with B1=20')
    out=fresh_dir(a.output)
    exe = copy_worker(a.stage2, out/'bin', required=('gmp-10.dll',))
    saved=out/'point.save';shutil.copy2(a.save,saved)
    original_save=sha(a.save);identity=sha(exe)
    env=worker_environment()
    env['NTT_NO_PROGRESS']='1'
    allowed = allowed_processes(a.allow_gpu_pid)
    report=dict(complete=False,expect_bug=a.expect_bug,exe_sha256=identity,save_sha256=original_save,cases=[],failures=[])
    write(out/'summary.json',report);shutil.copy2(__file__,out/'test_snapshot.py')
    telemetry=TelemetryRecorder(a.device,out/'telemetry.jsonl',interval=.2)
    try:
        cases=[('short_on',True,True,False),('short_off',False,True,False),
                ('short_disabled',True,False,False),('formal_rejected',True,True,True),('formal_fixed',True,True,True)]
        if not a.expect_bug:
            cases.extend([('default_on',None,True,False),('formal_default',None,True,True),
                          ('relocation_default',None,False,False),('relocation_conflict',True,False,False)])
        for name,rounding,calibration,formal in cases:
            directory=out/name;directory.mkdir();config=directory/'ecm.toml';profile=directory/'tune.toml'
            setting='' if rounding is None else '\nb2_round_chain='+str(rounding).lower()
            config.write_text('config_version=4\n[stage2]\ndevice="gpu"'+setting+
                '\nshort_calibration='+str(calibration).lower()+
                '\ntune_runtime_enabled=false\ngiant_chain="auto"\ngroot_balanced="auto"\n'
                'tune_min_repeats=1\nauto_carrier=false\n')
            common=[str(exe),'--config',str(config),'--device',str(a.device)]
            if formal:
                command=common+['--tune','ecm','--tune-save',str(saved),'--tune-d','210','--tune-b2','42020',
                    '--tune-repeats','1','--tune-budget-seconds','20','--tune-file',str(profile)]
                if name=='formal_fixed':command+=['--b2-round-chain','0']
            else:
                action=['--curves','1'] if a.run_curve and name=='short_on' else ['--plan-only']
                command=common+['--save',str(saved),*action,'--b2','26000000','--d','6006','--carrier-exponent','0',
                    '--tune-profile',str(profile),'--results',str(directory/'result.jsonl'),
                    '--submission',str(directory/'result.txt'),'--log',str(directory/'engine.log')]
            if name.startswith('relocation_'):command+=['--relocation','1']
            write(directory/'command.json',command)
            result = run_monitored(command, directory, env=env, timeout=120,
                                   monitor=telemetry.monitor, allowed=allowed)
            console = read_log(directory / 'console.log', errors='strict')
            rejected=name in ('formal_rejected','relocation_conflict')
            fails=a.expect_bug and rounding and calibration and not formal
            assert (result.returncode!=0)==(fails or rejected),console
            if name=='formal_rejected':assert 'B2 rounding is not an ECM calibration grid' in console
            elif name=='relocation_conflict':assert 'requires the complete giant interval' in console
            elif fails:assert 'invalid completed calibration shape' in console
            else:
                assert 'invalid completed calibration shape' not in console
                if name=='relocation_default':
                    plan,=[json.loads(line) for line in console.splitlines() if line.startswith('{"type":"stage2_plan"')]
                    assert plan['B2']==26000000 and plan['relocation']==1,plan
                if calibration:
                    measured=[r for r in summaries(tomllib.loads(profile.read_text(encoding='utf-8'))) if r['source']=='measured']
                    assert measured and all(r['b1']==20 and r['b2']==42020 and r['d']==210 for r in measured),measured
                if (rounding or name=='default_on') and not formal:
                    engine=directory/'engine.log'
                    trace=console+(engine.read_text(encoding='utf-8') if engine.exists() else '')
                    bounds=re.findall(r'stage2_bounds: requested_B2=(\d+) actual_B2=(\d+)',trace)
                    assert bounds and all(int(requested)==26000000 and int(actual)>int(requested) for requested,actual in bounds),bounds
                if a.run_curve and name=='short_on':
                    records=completed_records(directory/'result.jsonl');assert len(records)==1
                    normal=normalize_result(records[0])
                    assert records[0]['status']=='NF' and not normal['factors'] and not normal['bad_factors']
                    assert normal['B2']==int(bounds[-1][1]) and normal['B1']==20
                    trace = read_log(directory / 'engine.log', errors='strict')
                    assert 'gmp_check_bad=0' in trace and 'gmp_selftest_bad=0' in trace
            receipts=[]
            for path in directory.glob('data/experiments/**/measure*_[0-9].jsonl'):
                receipt=json.loads(path.read_text(encoding='utf-8'))
                assert receipt['d']==210 and receipt['clean']==1 and not receipt['bad'] and receipt['checked']>0
                assert receipt['giant_points']==(8208 if fails else 202),receipt
                receipts.append(dict(file=str(path),giant_points=receipt['giant_points']))
            if calibration and not rejected:assert receipts,'Missing calibration execution evidence'
            assert sha(a.save)==original_save and sha(exe)==identity,'Frozen inputs changed'
            report['cases'].append(dict(name=name,returncode=result.returncode,receipts=receipts))
            write(out/'summary.json',report);print('PASS:',name,flush=True)
        report['complete']=True
    except Exception as error:
        report['failures'].append(str(error));raise
    finally:
        telemetry.close();write(out/'summary.json',report)


if __name__=='__main__':main()
