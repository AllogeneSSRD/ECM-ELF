"""Real native OpenCL worker/save/queue qualification in an isolated directory."""
import argparse
import ctypes as ct
from ctypes import wintypes as wt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

if hasattr(sys,'set_int_max_str_digits'):
    sys.set_int_max_str_digits(0) # Supported save/result N can be 16384 bits.

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def curve(n,sigma,b1):
    u=(sigma*sigma-5)%n
    v=4*sigma%n
    a24=pow(v-u,3,n)*(3*u+v)*pow(16*pow(u,3,n)*v,-1,n)%n
    base=(pow(u,3,n),pow(v,3,n))
    def twice(p):
        a=(p[0]+p[1])**2%n
        b=(p[0]-p[1])**2%n
        e=(a-b)%n
        return a*b%n,e*(b+a24*e)%n
    def add(p,q):
        a=(q[0]-q[1])*(p[0]+p[1])%n
        b=(q[0]+q[1])*(p[0]-p[1])%n
        return base[1]*(a+b)**2%n,base[0]*(a-b)**2%n
    scalar=math.lcm(*range(1,b1+1))
    r,s=base,twice(base)
    for bit in bin(scalar)[3:]:
        t=add(r,s)
        r,s=(t,twice(s)) if bit=='1' else (twice(r),t)
    return r[0]*pow(r[1],-1,n)%n

def save_line(n,sigma=26,b1=20):
    x=curve(n,sigma,b1)
    return f'METHOD=ECM; PARAM=0; SIGMA={sigma}; B1={b1}; N=0x{n:x}; X=0x{x:x}; Z=1; CHECKSUM={b1*sigma*n*x%4294967291};\n'

def config(folder,device,arena=512):
    folder.mkdir(parents=True,exist_ok=False)
    path=folder/'ecm.toml'
    path.write_text(f'''config_version=4
[shared]
worktodo_file="worktodo.txt"
log_file="worker.log"
finished_file="finished.txt"
[stage2]
device="gpu"
stage2_gpu_backend="opencl"
stage2_gpu_device={device}
stage2_save_dir="."
log_level="phases"
arena_mib={arena}
auto_carrier=false
tune_runtime_enabled=false
stage2_results_file="results.jsonl"
checkpoint_dir="."
''',encoding='utf-8')
    return path

def records(folder):
    path=folder/'results.jsonl'
    return [json.loads(x) for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()] if path.exists() else []

def run(exe,folder,args,label='run',expect=0,environment=None):
    cmd=[str(exe),*(['stage2'] if exe.name == 'ecm.exe' else []),'--config',str((folder/'ecm.toml').resolve()),*map(str,args)]
    (folder/(label+'.command.json')).write_text(json.dumps(cmd,indent=2),encoding='utf-8')
    with (folder/(label+'.log')).open('w',encoding='utf-8') as log:
        env=os.environ.copy()
        env.update(environment or {})
        p=subprocess.run(cmd,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=240)
    if (expect==0 and p.returncode) or (expect!=0 and not p.returncode):
        raise AssertionError(f'{label}: exit {p.returncode}, expected {expect}; {folder}')
    return (folder/(label+'.log')).read_text(encoding='utf-8')

def stop_after_first_start(exe,folder,args=(),stage_prefix=()):
    # Signal the same inherited event used by the GUI, during the first curve.
    # The driver must finish that curve and commit exactly one receipt.
    kernel=ct.WinDLL('kernel32',use_last_error=True)
    kernel.CreateEventW.argtypes=[ct.c_void_p,wt.BOOL,wt.BOOL,wt.LPCWSTR]
    kernel.CreateEventW.restype=wt.HANDLE
    kernel.SetHandleInformation.argtypes=[wt.HANDLE,wt.DWORD,wt.DWORD]
    kernel.SetEvent.argtypes=[wt.HANDLE]
    kernel.CloseHandle.argtypes=[wt.HANDLE]
    event=kernel.CreateEventW(None,True,False,None)
    if not event or not kernel.SetHandleInformation(event,1,1):
        raise ct.WinError(ct.get_last_error())
    startup=subprocess.STARTUPINFO()
    startup.lpAttributeList={'handle_list':[event]}
    cmd=[str(exe),*stage_prefix,'--config',str((folder/'ecm.toml').resolve()),'--stage2-stop-handle',str(event),*args]
    lines=[]
    try:
        p=subprocess.Popen(cmd,cwd=folder,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            text=True,encoding='utf-8',errors='replace',startupinfo=startup)
        for line in p.stdout:
            lines.append(line)
            if 'curve_start:' in line:
                if not kernel.SetEvent(event):
                    raise ct.WinError(ct.get_last_error())
        code=p.wait(timeout=240)
    finally:
        kernel.CloseHandle(event)
        (folder/'stop.log').write_text(''.join(lines),encoding='utf-8')
    if code or len(records(folder))!=1:
        raise AssertionError('graceful stop must commit one curve')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--device',type=int,default=1)
    a=parser.parse_args()
    if a.out.exists():
        raise SystemExit('Choose a new evidence directory')
    a.out.mkdir(parents=True)
    shutil.copy2(__file__,a.out/Path(__file__).name)
    frozen=a.out/'bin'
    frozen.mkdir()
    for name in ['ecm_opencl_stage2.exe','gmp-10.dll','build_manifest.json']:
        shutil.copy2(a.build/name,frozen/name)
    shutil.copytree(a.build/'opencl_resources',frozen/'opencl_resources')
    exe=(frozen/'ecm_opencl_stage2.exe').resolve()
    tests=[]
    start=time.perf_counter()
    def case(name,line,b2=300,d=30,extra=(),expect=0,arena=512,environment=None):
        folder=a.out/name
        config(folder,a.device,arena)
        (folder/'input.save').write_text(line,encoding='utf-8')
        log=run(exe,folder,['--save',str((folder/'input.save').resolve()),'--b2',b2,'--d',d,'--curves',1,'--factor-only','--ntt-counts',1,*extra],expect=expect,environment=environment)
        rows=records(folder)
        if expect:
            assert not rows,'failure published result'
        else:
            assert len(rows)==1
            assert rows[0]['stage2-engine']['name']=='opencl-ntt'
        tests.append(name)
        return rows,log
    rows,_=case('stage2_hit',save_line(257000771,6))
    assert rows[0].get('factors')==['257']
    # The 624-point window cuts across both P=960 polynomial boundaries.
    for streamed in (0,1):
        label=f'full_g_stream_{streamed}'
        rows,_=case(label,save_line((1<<2203)-1),b2=20000000,d=9240,extra=['--batch-mb','1'],
                    environment={'ECM_OPENCL_FULL_G_BATCH':str(streamed),'ECM_OPENCL_POINTS':'cpu','ECM_OPENCL_CPU_CHAINS':'1'})
        assert rows[0]['status']=='NF'
        trace=(a.out/label/'worker.log').read_text(encoding='utf-8-sig')
        assert 'effective=624 cap=624' in trace
        assert f'num_poly_g={3 if streamed else 4} ' in trace
        checked=int(re.search(r'opencl_checks: .*?checked_words=(\d+)',trace)[1])
        if streamed:
            def positions(span):
                result=set()
                for lo in range(0,2166,span):
                    count=min(span,2166-lo)
                    result.update((lo,lo+count//2,lo+count-1))
                return result
            assert checked==original_checked+70*len(positions(960)-positions(624))
        else:original_checked=checked
    case('invalid_full_g',save_line((1<<127)-1),expect=2,environment={'ECM_OPENCL_FULL_G_BATCH':'2'})
    case('invalid_monic_levels',save_line((1<<127)-1),expect=2,environment={'ECM_OPENCL_MONIC_G_LEVELS':'2'})
    rows,_=case('quadratic_g_hit',save_line(257000771,6),environment={'ECM_OPENCL_QUADRATIC_G_LEAVES':'1'})
    assert rows[0].get('factors')==['257']
    paired=(a.out/'quadratic_g_hit/worker.log').read_text(encoding='utf-8-sig')
    assert 'opencl_g_leaves: quadratic_pairs=6' in paired
    # A factor may first appear while constructing [D]Q. Rebasing must publish
    # that proper factor, rather than dropping it or inventing an affine root.
    rows,log=case('giant_seed_hit',save_line(257000771,6),d=46)
    assert rows[0].get('factors')==['257']
    assert 'Giant points, G trees and fold' in log and 'Normalize fold and descend' not in log
    prime=(1<<127)-1
    line=save_line(prime)
    ordinary,_=case('no_factor',line)
    # Widen point generation over several G batches, with a final partial
    # window and a point chunk not divisible by the G degree. NTT work and
    # independent point-check coverage must remain identical to the baseline.
    case('point_window_reference',line,b2=960,
        environment={'ECM_OPENCL_POINT_WINDOW':'0','ECM_OPENCL_POINT_CHUNK':'7'})
    case('point_window_partial',line,b2=960,
        environment={'ECM_OPENCL_POINT_WINDOW':'18','ECM_OPENCL_POINT_CHUNK':'7'})
    # Diagnostic summaries belong to the file log, not the readable console.
    reference=(a.out/'point_window_reference/worker.log').read_text(encoding='utf-8-sig')
    window=(a.out/'point_window_partial/worker.log').read_text(encoding='utf-8-sig')
    def statistic(text,prefix):
        match=re.search(r'(?m)(?:^|\] )('+re.escape(prefix)+r':[^\r\n]*)$',text)
        assert match, f'missing diagnostic {prefix}:'
        return match[1]
    assert statistic(reference,'ntt_lengths')==statistic(window,'ntt_lengths')
    assert statistic(reference,'opencl_checks')==statistic(window,'opencl_checks')
    for log in (reference, window):
        # 127-bit fixture: two limbs per value, three values per origin.
        prepares = (2 if 'giant_base=1' in log else 1) if 'point_backend=opencl' in log else 0
        assert f'prepares={prepares} h2d_bytes={48*prepares} ' in statistic(log, 'opencl_point_base')
    assert 'requested=18 effective=16' in window
    case('point_window_budget_cap',line,b2=960,
        environment={'ECM_OPENCL_POINT_WINDOW':'65536','ECM_OPENCL_POINT_CHUNK':'7','NTT_S4_BATCH_MB':'1'})
    capped=(a.out/'point_window_budget_cap/worker.log').read_text(encoding='utf-8-sig')
    values=dict(re.findall(r'(requested|effective|cap|G_batch)=(\d+)',statistic(capped,'opencl_point_window')))
    assert int(values['effective'])<=int(values['cap']) and int(values['effective'])%int(values['G_batch'])==0
    assert statistic(reference,'ntt_lengths')==statistic(capped,'ntt_lengths')
    case('invalid_point_window',line,expect=2,environment={'ECM_OPENCL_POINT_WINDOW':'65537'})
    # Real wider-than-512-bit points exercise the adaptive call site, not only
    # its arithmetic policy. The same G batches must retain all their checks.
    adaptive_line=save_line((1<<607)-1)
    case('point_auto_reference',adaptive_line,b2=2600000,d=2310,
        environment={'ECM_OPENCL_POINT_AUTO':'0'})
    case('point_auto',adaptive_line,b2=2600000,d=2310,
        environment={'ECM_OPENCL_POINT_AUTO':'1'})
    ref_auto=(a.out/'point_auto_reference/worker.log').read_text(encoding='utf-8-sig')
    auto=(a.out/'point_auto/worker.log').read_text(encoding='utf-8-sig')
    assert statistic(ref_auto,'ntt_lengths')==statistic(auto,'ntt_lengths')
    assert statistic(ref_auto,'opencl_checks')==statistic(auto,'opencl_checks')
    eligible='name=NVIDIA' in auto and 'point_backend=opencl' in auto
    assert ('enabled=1' if eligible else 'enabled=0') in statistic(auto,'opencl_point_plan')
    case('point_auto_carrier',adaptive_line,b2=2600000,d=2310,
        extra=['--carrier-exponent',1214],environment={'ECM_OPENCL_POINT_AUTO':'1'})
    case('point_auto_manual_lock',adaptive_line,b2=2600000,d=2310,
        environment={'ECM_OPENCL_POINT_AUTO':'1','ECM_OPENCL_POINT_CHUNK':'64'})
    locked=(a.out/'point_auto_manual_lock/worker.log').read_text(encoding='utf-8-sig')
    assert 'enabled=0' in statistic(locked,'opencl_point_plan')
    case('invalid_point_auto',line,expect=2,environment={'ECM_OPENCL_POINT_AUTO':'2'})
    wide_line=save_line((1<<9941)-1)
    case('wide_auto_reference',wide_line,b2=960,environment={'ECM_OPENCL_WIDE_AUTO':'0','ECM_OPENCL_POINT_AUTO':'1'})
    case('wide_auto',wide_line,b2=960,environment={'ECM_OPENCL_WIDE_AUTO':'1','ECM_OPENCL_POINT_AUTO':'1'})
    wide_ref=(a.out/'wide_auto_reference/worker.log').read_text(encoding='utf-8-sig')
    wide_log=(a.out/'wide_auto/worker.log').read_text(encoding='utf-8-sig')
    assert statistic(wide_ref,'ntt_lengths')==statistic(wide_log,'ntt_lengths')
    assert statistic(wide_ref,'opencl_checks')==statistic(wide_log,'opencl_checks')
    wide_eligible='name=NVIDIA' in wide_log and 'point_backend=opencl' in wide_log
    assert ('wide_ramp=1' if wide_eligible else 'wide_ramp=0') in statistic(wide_log,'opencl_point_plan')
    if wide_eligible:
        assert int(re.search(r'max_points=(\d+)',statistic(wide_log,'opencl_point_plan'))[1])>16
    case('invalid_wide_auto',line,expect=2,environment={'ECM_OPENCL_WIDE_AUTO':'2'})
    case('short_scalar_plan',wide_line,b2=260000,d=2310,environment={'ECM_OPENCL_POINTS':'device'})
    compact=(a.out/'short_scalar_plan/worker.log').read_text(encoding='utf-8-sig')
    eligible=('name=NVIDIA GeForce RTX 4060 Laptop GPU ' in compact and 'wide_ramp=1' in compact)
    assert f'short_scalar_batch={int(eligible)}' in statistic(compact,'opencl_point_plan')
    if eligible:
        assert 'launches=2 ' in statistic(compact,'opencl_points')
        assert 'points=114 ' in statistic(compact,'opencl_giant_chain')
    case('short_scalar_manual',wide_line,b2=260000,d=2310,environment={'ECM_OPENCL_GIANT_CHAIN':'0'})
    manual=(a.out/'short_scalar_manual/worker.log').read_text(encoding='utf-8-sig')
    assert 'short_scalar_batch=0' in statistic(manual,'opencl_point_plan')
    assert 'enabled=0' in statistic(manual,'opencl_giant_chain')
    assert statistic(compact,'ntt_lengths')==statistic(manual,'ntt_lengths')
    assert statistic(compact,'opencl_checks')==statistic(manual,'opencl_checks')
    case('invalid_short_scalar_batch',line,expect=2,environment={'ECM_OPENCL_SHORT_POINT_BATCH':'2'})
    case('giant_chain_reference',adaptive_line,b2=2600000,d=2310,
        environment={'ECM_OPENCL_GIANT_CHAIN':'0'})
    case('giant_chain',adaptive_line,b2=2600000,d=2310,
        environment={'ECM_OPENCL_GIANT_CHAIN':'1'})
    chain_ref=(a.out/'giant_chain_reference/worker.log').read_text(encoding='utf-8-sig')
    chain_log=(a.out/'giant_chain/worker.log').read_text(encoding='utf-8-sig')
    assert statistic(chain_ref,'ntt_lengths')==statistic(chain_log,'ntt_lengths')
    assert statistic(chain_ref,'opencl_checks')==statistic(chain_log,'opencl_checks')
    counters=dict(re.findall(r'(enabled|points|seed_pairs)=(\d+)',statistic(chain_log,'opencl_giant_chain')))
    if 'point_backend=opencl' in chain_log:
        assert counters['enabled']=='1' and int(counters['points'])==1127
        assert 0<int(counters['seed_pairs'])<int(counters['points'])
    else:
        assert counters['enabled']=='0'
    case('giant_chain_partial',line,b2=960,environment={'ECM_OPENCL_GIANT_CHAIN':'1','ECM_OPENCL_POINT_WINDOW':'18'})
    case('giant_chain_manual_chunk',line,b2=960,
        environment={'ECM_OPENCL_GIANT_CHAIN':'1','ECM_OPENCL_POINT_WINDOW':'18','ECM_OPENCL_POINT_CHUNK':'7'})
    manual_chain=(a.out/'giant_chain_manual_chunk/worker.log').read_text(encoding='utf-8-sig')
    assert statistic(reference,'ntt_lengths')==statistic(manual_chain,'ntt_lengths')
    assert statistic(reference,'opencl_checks')==statistic(manual_chain,'opencl_checks')
    if 'point_backend=opencl' in manual_chain:
        assert int(re.search(r'launches=(\d+)',statistic(manual_chain,'opencl_giant_chain'))[1])==7
    case('invalid_giant_chain',line,expect=2,environment={'ECM_OPENCL_GIANT_CHAIN':'2'})
    rows,_=case('giant_chain_nonunit_recovery',save_line(257000771,6),b2=2000,
        environment={'ECM_OPENCL_GIANT_CHAIN':'1'})
    assert rows[0].get('factors')==['257']
    recovery_log=(a.out/'giant_chain_nonunit_recovery/worker.log').read_text(encoding='utf-8-sig')
    if 'point_backend=opencl' in recovery_log:
        assert int(re.search(r'recovery_commands=(\d+)',statistic(recovery_log,'opencl_giant_chain'))[1])>0
    cpu_chains={'ECM_OPENCL_POINTS':'cpu','ECM_OPENCL_CPU_CHAINS':'1'}
    case('cpu_chains',line,b2=960,environment={**cpu_chains,'ECM_OPENCL_POINT_WINDOW':'18'})
    cpu_log=(a.out/'cpu_chains/worker.log').read_text(encoding='utf-8-sig')
    assert 'baby_points=4 giant_points=34' in statistic(cpu_log,'opencl_cpu_chain')
    assert statistic(reference,'ntt_lengths')==statistic(cpu_log,'ntt_lengths')
    assert statistic(reference,'opencl_checks')==statistic(cpu_log,'opencl_checks')
    rows,_=case('cpu_chain_nonunit',save_line(257000771,6),b2=2000,environment=cpu_chains)
    assert rows[0].get('factors')==['257']
    recovery=(a.out/'cpu_chain_nonunit/worker.log').read_text(encoding='utf-8-sig')
    assert int(re.search(r'recovery_windows=(\d+)',statistic(recovery,'opencl_cpu_chain'))[1])>0
    threaded={**cpu_chains,'ECM_OPENCL_GIANT_CPU_THREADS':'4','ECM_OPENCL_POINT_WINDOW':'18'}
    case('parallel_cpu_giants',line,b2=960,environment=threaded)
    parallel=(a.out/'parallel_cpu_giants/worker.log').read_text(encoding='utf-8-sig')
    assert 'threads=4' in statistic(parallel,'opencl_cpu_giants')
    assert statistic(reference,'opencl_checks')==statistic(parallel,'opencl_checks')
    rows,_=case('parallel_cpu_nonunit',save_line(257000771,6),b2=2000,environment=threaded)
    assert rows[0].get('factors')==['257']
    restored=(a.out/'parallel_cpu_nonunit/worker.log').read_text(encoding='utf-8-sig')
    assert 'threads=4' in statistic(restored,'opencl_cpu_giants')
    assert int(re.search(r'recovery_windows=(\d+)',statistic(restored,'opencl_cpu_chain'))[1])>0
    lifted,_=case('mersenne',line,extra=['--carrier-exponent',127])
    assert ordinary[0].get('factors',[])==lifted[0].get('factors',[])==[]
    target=((1<<41)-1)//13367
    cofactor=save_line(target,6)
    case('cofactor_ordinary',cofactor)
    case('cofactor_carrier',cofactor,extra=['--carrier-exponent',41])
    case('invalid_carrier',line,extra=['--carrier-exponent',128],expect=2)
    case('budget_failure',line,expect=2,arena=1)
    case('bad_checksum',line.replace('CHECKSUM=','CHECKSUM=1'),expect=2)
    case('basic_d_planner',line,d=0)
    case('unsupported_auto_carrier',line,extra=['--auto-carrier',1],expect=2)
    failure=a.out/'queue_budget_failure'
    config(failure,a.device,arena=1)
    (failure/'input.save').write_text(line,encoding='utf-8')
    queue_line='ECMSTAGE2=1,2,127,-1,"input.save",300,0,1\n'
    (failure/'worktodo.txt').write_text(queue_line,encoding='utf-8')
    run(exe,failure,['--once'],'failed_curve',expect=2)
    assert not records(failure) and (failure/'worktodo.txt').read_text(encoding='utf-8')==queue_line
    tests.append('queue_failure_does_not_advance')
    plan=a.out/'plan_only'
    config(plan,a.device)
    (plan/'input.save').write_text(line,encoding='utf-8')
    log=run(exe,plan,['--save',str((plan/'input.save').resolve()),'--b2',300,'--d',30,'--plan-only'])
    assert not records(plan) and 'estimated_payload_bytes' in log
    tests.append('plan_only')
    queue=a.out/'queue_resume'
    config(queue,a.device)
    (queue/'a.save').write_text(line*3,encoding='utf-8')
    (queue/'b.save').write_text(line,encoding='utf-8')
    first='ECMSTAGE2=1,2,127,-1,"a.save",300,0,5'
    second='ECMSTAGE2=1,2,127,-1,"b.save",400,0,1'
    (queue/'worktodo.txt').write_text(first+'\n'+second+'\n',encoding='utf-8')
    # Pin D in TOML so --once and an inherited stop retain identical identity.
    with (queue/'ecm.toml').open('a',encoding='utf-8') as f:f.write('d=30\n')
    stop_after_first_start(exe,queue)
    (queue/'worktodo.txt').write_text(second+'\n'+first+'\n',encoding='utf-8')
    run(exe,queue,['--once'],'reordered_first')
    run(exe,queue,['--once'],'resume_a')
    rows=records(queue)
    assert len(rows)==4
    arows=[r for r in rows if r['stage2-engine']['save'].endswith('a.save')]
    assert sorted(r['stage2-engine']['record'] for r in arows)==[1,2,3]
    tests.append('queue_stop_reorder_resume')
    # Shared CUDA settings must not leak into the native point timing profile.
    tuning=a.out/'point_runtime_tune'
    ini=config(tuning,a.device)
    ini.write_text(ini.read_text(encoding='utf-8').replace('[shared]\n','[shared]\ntune_file="cuda.toml"\n'),
                   encoding='utf-8')
    with ini.open('a',encoding='utf-8') as out:
        out.write('reduce_backend="coop32"\ngiant_chain="32"\n[worker.2]\n'
                  'opencl_tune_file="native.toml"\ntune_min_repeats=1\n')
    (tuning/'cuda.toml').write_text('# retained CUDA profile\n',encoding='utf-8')
    def tune_trial(label,enabled):
        # Each trial uses the same curve and its own direct checkpoint.
        save=tuning/(label+'.save')
        save.write_text(adaptive_line,encoding='utf-8')
        job=['--worker',2,'--save',str(save.resolve()),'--b2',260000,'--d',2310,
             '--curves',1,'--factor-only','--tune-runtime',int(enabled)]
        run(exe,tuning,job,label)

    for i in range(4):
        tune_trial(f'trial{i}',True)
    native=tuning/'native.toml'
    if 'NVIDIA' in auto and not os.getenv('ECM_OPENCL_POINTS'):
        import tomllib
        profile=native.read_bytes()
        data=tomllib.loads(profile.decode())
        rows=[value for key,value in data.items() if key.startswith('g_')]
        assert len(rows)==1 and set(rows[0])=={'device','cpu','chain'}
        assert all(count==1 and mean>0 for count,mean in rows[0].values())
        best=min(rows[0],key=lambda p:rows[0][p][1])
        selections=re.findall(r'opencl_point_tune: plan=(\w+) collect=(\d)',(tuning/'worker.log').read_text(encoding='utf-8-sig'))
        assert selections[-1]==(best,'0')
        tune_trial('no_learning',False)
        assert native.read_bytes()==profile
        native.write_text('# unrelated TOML\n',encoding='utf-8')
        tune_trial('foreign_profile',True)
        assert native.read_text(encoding='utf-8')=='# unrelated TOML\n'
    assert (tuning/'cuda.toml').read_text(encoding='utf-8')=='# retained CUDA profile\n'
    tests.append('opencl_worker_runtime_profile')
    out={'status':'passed','tests':tests,'seconds':time.perf_counter()-start,
         'device':a.device,'binary_sha256':sha(exe),'files':{str(p.relative_to(a.out)):sha(p) for p in a.out.rglob('*') if p.is_file()}}
    (a.out/'verification.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps({'status':'passed','tests':len(tests),'seconds':out['seconds']},ensure_ascii=False))

if __name__=='__main__':
    main()
