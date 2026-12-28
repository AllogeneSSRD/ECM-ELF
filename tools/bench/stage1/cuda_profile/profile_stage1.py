#!/usr/bin/env python3
"""Freeze, time, profile and summarize reproducible CUDA Stage1 experiments."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import counters
from workloads import (HERE, REPO, freeze, json_file, make_command, prepare_pm1, prepare_type20, result, sha, steady_kernels)

sys.path.insert(0, str(HERE.parents[1]))
import nsys_runner

PHASES = ('timing','nsys','ncu')
CMD = Path(os.environ.get('SystemRoot', r'C:\Windows'))/'System32/cmd.exe'


def call(command, work, log, *, stdin=b'', timeout=180, systems=False):
    with (work/log).open('wb') as target:
        if systems:
            done = nsys_runner.run(command, cwd=work, stdout=target, stderr=subprocess.STDOUT, timeout=timeout)
        else:
            done = subprocess.run(list(map(str,command)),cwd=work,input=stdin,stdout=target,stderr=subprocess.STDOUT,timeout=timeout)
    if done.returncode:
        raise RuntimeError(f'{command[0]} exited {done.returncode}; see {work/log}')


def gpu_inventory():
    text = subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,pci.bus_id,driver_version','--format=csv,noheader'],text=True)
    devices = [dict(name=n.strip(), uuid=u.strip().removeprefix('GPU-').replace('-','').lower(),
                    pci=p.strip().lower()[-12:], driver=d.strip()) for n,u,p,d in csv.reader(text.splitlines())]
    return [dict(item,ordinal=i) for i,item in enumerate(sorted(devices,key=lambda d:d['pci']))]


def manifest(root):
    data = json.loads((root/'experiment.json').read_text(encoding='utf-8'))
    if data.get('schema')!=1:
        raise ValueError('Unsupported CUDA Stage1 experiment manifest')
    return data


def prepare(args):
    names = gpu_inventory()
    if any(i>=len(names) for i in args.device or [0]):
        raise ValueError('Unknown CUDA device. The tool uses CUDA PCI_BUS_ID order.')
    devices = [names[i] for i in sorted(set(args.device or [0]))]
    root = (args.output or REPO/'data/experiments'/f"cuda-stage1-{args.workload}-{datetime.now():%Y%m%d-%H%M%S}").resolve()
    root.mkdir(parents=True)
    frozen = freeze(root,args.exe.resolve(strict=True))
    call([root/'bin/ecm.exe','--version'], root,'version.txt')
    if args.workload=='type20':
        settings = dict(p=args.p,length=args.length,b1=args.b1,batches=sorted(set(args.batch or [512])),
                        graph=args.graph,naf=args.naf,sigma=args.sigma,memory_mib=args.memory_mib)
        cases, extra = prepare_type20(root,settings,devices,call)
    else:
        settings = dict(p=args.p,plans=list(dict.fromkeys(args.plan or [(71,0),(74,0),(74,786432)])),
                        batches=sorted(set(args.batch or [1,2])), steps=args.steps, seed=args.seed, validation_b1=args.validation_b1)
        cases, extra = prepare_pm1(root,settings,devices,args.probe,call)
    version = (root/'version.txt').read_text(encoding='utf-8').strip()
    sources = [p for p in HERE.iterdir() if p.suffix in ('.py','.cpp','.ps1')]
    sources.append(nsys_runner.RUNNER)
    sources.append(REPO/'src/cuda/stage1/ntt/prpll_plan_runtime.h')
    json_file(root/'experiment.json',dict(schema=1,workload=args.workload,settings=settings,devices=devices,cases=cases,
                                         binaries_and_inputs=frozen|extra,version=version,cuda_device_order='PCI_BUS_ID',
                                         source_sha256={p.relative_to(REPO).as_posix():sha(p) for p in sources}))
    print(root/'experiment.json',flush=True)


def find_nvidia_tool(which, override):
    if override:
        return override.resolve(strict=True)
    base = Path(os.environ.get('ProgramFiles',r'C:\Program Files'))/'NVIDIA Corporation'
    pattern = ('Nsight Compute */target/windows-desktop-win7-x64/ncu.exe' if which=='ncu' else
               'Nsight Systems */target-windows-x64/nsys.exe')
    found = list(base.glob(pattern))
    if not found:
        raise FileNotFoundError(f'Cannot locate {which}. Pass --{which} with its .exe path.')
    return max(found,key=lambda path:tuple(map(int,re.findall(r'\d+',str(path.relative_to(base)).split(os.sep)[0]))))


def completed(root, case, phase, job):
    parent = root/'samples'/phase/case['id']/job
    receipts = list(parent.glob('attempt-*/result.json'))
    if len(receipts)>1:
        raise ValueError(f'Duplicate completed samples: {parent}')
    if receipts:
        return json.loads(receipts[0].read_text(encoding='utf-8'))
    return None


def new_attempt(root, case, phase, job):
    parent = root/'samples'/phase/case['id']/job
    parent.mkdir(parents=True,exist_ok=True)
    attempts = [int(f.name.split('-')[-1]) for f in parent.glob('attempt-*') if f.is_dir()]
    work = parent/f'attempt-{max(attempts,default=0)+1:03d}'
    work.mkdir()
    return work


def wrap_app(work, command, stdin):
    # Explicit stdin and independently flushed application stdout avoid the
    # Windows Nsight child-stdio lifetime problem.
    for token in map(str,command):
        if re.search('["%\r\n]',token):
            raise ValueError(f'Unsupported character in Windows wrapper argument: {token!r}')
    quoted = ' '.join(f'"{arg}"' for arg in command)
    redirect = ''
    if stdin:
        (work/'input.txt').write_bytes(stdin)
        redirect = ' < input.txt'
    (work/'app.cmd').write_text('@echo off\n'+quoted+redirect+' > app.log 2>&1\nexit /b %errorlevel%\n',encoding='utf-8')
    return [CMD,'/d','/c','app.cmd']


def check_kernels(root, case, work, rows, target):
    if target:
        [row] = rows
        if (counters.signature(row['name'])!=counters.signature(target['name']) or
                list(row['block'])!=target['block'] or list(row['grid']) not in [list(g) for g in target['grids']]):
            raise ValueError(f'NCU selected the wrong launch: {work}')
    else:
        streams = {}
        for row in rows:
            streams.setdefault(row['stream'],[]).append(row['name'])
        expected = steady_kernels(root/case['plan'])
        if len(streams)!=case['batch'] or any(names!=expected for names in streams.values()):
            raise ValueError(f'NCU did not capture the full PRPLL step1 schedule on all streams: {work}')


def phase_job(root, spec, case, phase, job, tool, selectors=None, metric_id=None, timeout=300):
    if old:=completed(root,case,phase,job):
        return old
    work = new_attempt(root,case,phase,job)
    app, stdin = make_command(root,work,spec,case,phase)
    command = app
    if phase=='nsys':
        command = [tool,'profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none','--cuda-graph-trace=node',
                   f'--gpu-metrics-devices={metric_id}','--gpu-metrics-set=ad10x','--gpu-metrics-frequency=10000',
                   '--output=trace',*wrap_app(work,app,stdin)]
    elif phase=='ncu':
        command = [tool,'--devices',case['device'],'--target-processes','all','--rename-kernels','0',
                   '--clock-control','none','--cache-control','none']
        for section in counters.SECTIONS:
            command += ['--section',section]
        command += ['--metrics',','.join(counters.METRICS)]
        if selectors:
            command += ['--kernel-name-base','mangled','--kernel-name','regex:^'+re.escape(selectors['symbol'])+'$',
                        '--launch-skip',selectors['skip'],'--launch-count','1']
        else:
            command += ['--profile-from-start','off']
        command += ['--export','trace',*wrap_app(work,app,stdin)]
    json_file(work/'command.json',dict(command=list(map(str,command)), app=list(map(str,app)), phase=phase, case=case['id'],
                                       target=selectors, recorded_at=datetime.now().astimezone().isoformat()))
    started = datetime.now().astimezone()
    call(command,work,'app.log' if phase=='timing' else 'profiler.log',stdin=stdin if phase=='timing' else b'',
         timeout=timeout, systems=phase=='nsys')
    finished = datetime.now().astimezone()
    measured = result(work,spec,case,phase)
    if phase=='timing':
        measured['aggregate_iter_s'] = 1000*measured['steps']*case['batch']/measured['device_ms']
        measured['started_at'], measured['finished_at'] = started.isoformat(),finished.isoformat()
    elif phase=='nsys':
        call([tool,'export','--type','sqlite','--output=trace.sqlite','trace.nsys-rep'],work,'export.log',systems=True)
        measured['counters'] = counters.sys_capture(work/'trace.sqlite',spec['workload'],case)
    else:
        for file, flags in [('metrics.csv',['--page','raw']),('sass.csv',['--page','source','--print-source','sass'])]:
            call([tool,'--import','trace.ncu-rep','--rename-kernels','0',*flags,'--csv'],work,file)
        rows = counters.ncu(work/'metrics.csv',work/'sass.csv',case['device'])
        check_kernels(root,case,work,rows,selectors)
        json_file(work/'kernel-counters.json',rows)
        measured['profiled_launches']=len(rows)
    measured.update(path=work.relative_to(root).as_posix(),phase=phase,job=job)
    print(phase,case['id'],job,measured.get('aggregate_iter_s','captured'),flush=True)
    # Publish only after the workload, raw reports and exports have passed checks.
    json_file(work/'result.pending',measured)
    (work/'result.pending').replace(work/'result.json')
    return measured


def nvml(root):
    stamp=datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    with (root/f'nvml-timing-{stamp}.csv').open('wb') as target:
        return subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,uuid,utilization.gpu,clocks.sm,power.draw,temperature.gpu',
                                 '--format=csv,noheader,nounits','-lms','200'],stdout=target,stderr=subprocess.STDOUT)


def check_digests(spec, selected):
    known = {}
    for case, measured in selected:
        phase = measured['phase']
        # P−1 NCU profiles one steady step within a 3-step chain. Type 20
        # uses the same scalar in all three passes.
        scope = 'step' if spec['workload']=='pm1' and phase=='ncu' else 'main'
        for lane,digest in enumerate(measured['digests']):
            key = (scope,lane,case['batch'] if spec['workload']=='type20' else 0)
            old = known.setdefault(key,digest)
            if digest!=old:
                raise ValueError(f"Output mismatch for {case['id']} in {measured['path']} (lane {lane})")


def execute(args):
    root = args.run.resolve(strict=True)
    spec = manifest(root)
    for name,digest in spec['binaries_and_inputs'].items():
        if sha(root/name)!=digest:
            raise ValueError(f'Frozen input changed: {root/name}')
    inventory = {dev['ordinal']:dev['uuid'] for dev in gpu_inventory()}
    if any(dev['uuid']!=inventory.get(dev['ordinal']) for dev in spec['devices']):
        raise ValueError('CUDA device order changed since preparation')
    phases = PHASES if args.phase=='all' else (args.phase,)
    reports = []
    if args.repeats is not None and args.repeats<1:
        raise ValueError('--repeats must be positive')
    repeats_path = root/'timing-repeats.txt'
    repeats = int(repeats_path.read_text()) if repeats_path.exists() else args.repeats or 3
    if args.repeats is not None and args.repeats!=repeats:
        raise ValueError(f'Existing experiment specifies {repeats} timing repeats')
    for phase in phases:
        tool = None if phase=='timing' else find_nvidia_tool(phase,getattr(args,phase))
        if tool:
            if phase=='nsys':
                version = nsys_runner.run([tool,'--version'],stdout=subprocess.PIPE,check=True,timeout=args.timeout).stdout
            else:
                version = subprocess.check_output([str(tool),'--version'],input=b'')
            profile_version = version.decode(errors='replace')
            identity = dict(path=str(tool), version=profile_version.strip())
            marker = root/f'{phase}-tool.json'
            if marker.exists() and json.loads(marker.read_text(encoding='utf-8'))!=identity:
                raise ValueError(f'Different profiler from the completed samples: {marker}')
            if not marker.exists():
                json_file(marker,identity)
        system_ids = {}
        if phase=='nsys':
            inventory = nsys_runner.run([tool,'profile','--gpu-metrics-devices=help'],stdout=subprocess.PIPE,
                                        check=True,timeout=args.timeout).stdout.decode(errors='replace')
            for dev in spec['devices']:
                line = next((line for line in inventory.lower().splitlines() if dev['pci'] in line), '')
                match = re.match(r'\s*(\d+)\s*:',line)
                if not match:
                    raise ValueError(f"Nsight Systems cannot sample {dev['name']} at {dev['pci']}. Run from elevated PowerShell.")
                system_ids[dev['ordinal']]=int(match[1])
        if phase=='timing' and not repeats_path.exists():
            repeats_path.write_text(str(repeats)+'\n')
        needs_timing = phase=='timing' and any(not completed(root,c,'timing',f'r{i+1:02d}')
                                            for c in spec['cases'] for i in range(repeats))
        monitor = nvml(root) if needs_timing else None

        def per_device(dev):
            samples = []
            cases = [case for case in spec['cases'] if case['device']==dev]
            for index in range(repeats if phase=='timing' else 1):
                pivot = index%len(cases)
                ordered = cases[pivot:]+cases[:pivot]
                for case in (ordered if index%2==0 else ordered[::-1]):
                    jobs = [(f'r{index+1:02d}',None)] if phase=='timing' else [('main',None)]
                    if phase=='ncu' and spec['workload']=='type20':
                        reference = completed(root,case,'nsys','main')
                        if not reference:
                            raise ValueError(f"Complete Nsight Systems first for {case['id']}")
                        jobs = list(reference['counters']['selectors'].items())
                    for job,target in jobs:
                        samples.append((case,phase_job(root,spec,case,phase,job,tool,target,system_ids.get(dev),args.timeout)))
            return samples

        try:
            with ThreadPoolExecutor(max_workers=len(spec['devices']) if args.parallel_devices else 1) as pool:
                for rows in pool.map(per_device,(dev['ordinal'] for dev in spec['devices'])):
                    reports.extend(rows)
            check_digests(spec,reports)
        finally:
            if monitor:
                monitor.terminate()
                monitor.wait(timeout=10)


def plan_option(value):
    if not re.fullmatch(r'(71|74)(:[1-9]\d*)?',value):
        raise argparse.ArgumentTypeError('Use 71, 74 or TYPE:LENGTH in points')
    kind, _, length = value.partition(':')
    return int(kind),int(length or 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    for workload in ('type20','pm1'):
        p = commands.add_parser(f'prepare-{workload}',help=f'qualify and freeze a {workload} experiment')
        p.set_defaults(workload=workload, entry=prepare)
        p.add_argument('--exe',type=Path,default=REPO/'build_local/bin/ecm.exe')
        p.add_argument('--output',type=Path)
        p.add_argument('--device',type=int,action='append',choices=range(32),metavar='ORDINAL')
        p.add_argument('--batch',type=int,action='append',choices=range(1,513) if workload=='type20' else (1,2),metavar='N')
        p.add_argument('--p',type=int,default=19937 if workload=='type20' else 19561309)
        if workload=='type20':
            p.add_argument('--length',type=int,choices=(192,256,384,512,768,1024,1536,2048),default=1024)
            p.add_argument('--b1',type=int,default=4096)
            p.add_argument('--graph',type=int,choices=range(1,65),default=16,metavar='STEPS')
            p.add_argument('--naf',type=int,choices=range(2,13),default=6)
            p.add_argument('--sigma',type=int,default=20260922)
            p.add_argument('--memory-mib',type=int,help='Total Stage1 GPU budget in MiB (default 6000)')
            p.add_argument('--naf-memory-mb',type=int,default=0,help=argparse.SUPPRESS)
        else:
            p.add_argument('--plan',type=plan_option,action='append',metavar='TYPE[:LENGTH]')
            p.add_argument('--steps',type=int,default=8192,help='multiple of 16, per task')
            p.add_argument('--validation-b1',type=int,default=127)
            p.add_argument('--seed',type=int,default=881)
            p.add_argument('--probe',type=Path,help='use a previously built pm1_probe.exe')
    run = commands.add_parser('run',help='capture one phase or all three; completed jobs are reused')
    run.set_defaults(entry=execute)
    run.add_argument('run',type=Path)
    run.add_argument('--phase',choices=(*PHASES,'all'),required=True)
    run.add_argument('--repeats',type=int)
    run.add_argument('--timeout',type=int,default=300,help='per sample timeout in seconds')
    run.add_argument('--parallel-devices',action='store_true')
    run.add_argument('--nsys',type=Path)
    run.add_argument('--ncu',type=Path)
    report = commands.add_parser('report',help='verify and summarize existing evidence without a GPU')
    report.add_argument('run',type=Path)
    report.add_argument('--html',type=Path)
    report.add_argument('--timing-only',action='store_true')
    args = parser.parse_args()
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    # The matrix uses explicit physical GPU ordinals and intentionally freezes
    # the production/default Type 20 and PRPLL arithmetic route.
    for name in ('CUDA_VISIBLE_DEVICES','ECM_EXPERIMENT_EDWARDS_CRT_FUSION','ECM_EDWARDS_NTT_DICTIONARY'):
        os.environ.pop(name,None)
    try:
        if args.command=='report':
            from report import build
            build(args.run.resolve(strict=True),args.html,args.timing_only)
        else:
            if os.name!='nt':
                raise ValueError('Capture and preparation currently require Windows')
            if args.command=='prepare-pm1' and (args.p<2 or args.steps<=0 or args.steps%16 or args.validation_b1<2):
                raise ValueError('P−1 needs a supported exponent, B1 >= 2 and a positive multiple of 16 steps')
            if args.command=='prepare-type20':
                if args.p<2 or args.b1<2 or args.sigma<1 or not 0<=args.naf_memory_mb<=1048576:
                    raise ValueError('Invalid Type 20 exponent, B1, sigma or memory budget')
                if args.memory_mib is None:
                    args.memory_mib=max(1,args.naf_memory_mb*1000000//1048576) if args.naf_memory_mb else 6000
                if not 0<=args.memory_mib<=1048576:
                    raise ValueError('--memory-mib must be in [0,1048576]')
            if args.command=='run' and args.timeout<=0:
                raise ValueError('--timeout must be positive')
            args.entry(args)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1,f'{error}\n')


if __name__=='__main__':
    main()
