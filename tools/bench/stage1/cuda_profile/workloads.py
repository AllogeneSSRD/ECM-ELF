"""Production Type 20 and isolated P−1 PRPLL workload adapters."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'test/stage1'))


import hashlib
import json
import os
import random
import re
import shutil

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
PROBE_RANGE = 'PRPLL timed squares'
CRT_MODES = {'single': 'CRT_DUAL_STREAM=0', 'sync': 'CRT_DUAL_STREAM=1, CRT_DUAL_STREAM_ASYNC=0',
             'async': 'CRT_DUAL_STREAM=1, CRT_DUAL_STREAM_ASYNC=1'}


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def json_file(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def steady_kernels(plan):
    text = (plan/'plan.txt').read_text(encoding='utf-8')
    match = re.search(r'^phase step1 (\d+)\s*\n(.*?)(?=^phase |\Z)',text,re.M|re.S)
    if not match:
        raise ValueError(f'Missing PRPLL step1 schedule in {plan}')
    fields = match[2].split()
    offset, symbols = 0, []
    for _ in range(int(match[1])):
        header = fields[offset:offset+7]
        if len(header)!=7 or not header[0].isdecimal() or not header[-1].isdecimal():
            raise ValueError(f'Malformed PRPLL step1 launch in {plan}')
        symbols.append(header[1])
        offset += 7+2*int(header[-1])
    if not symbols or offset!=len(fields):
        raise ValueError(f'Unexpected PRPLL step1 argument count in {plan}')
    return symbols


def checked_fields(log, marker):
    lines = re.findall(re.escape(marker) + r' ([^\r\n]+)', log)
    if len(lines) != 1:
        raise ValueError(f'Expected one {marker} line, found {len(lines)}')
    return {key: quoted or plain for key, quoted, plain in re.findall(r'(\w+)=(?:"([^"]*)"|(\S+))', lines[0])}


def freeze(root, exe):
    directory = root/'bin'
    directory.mkdir()
    (directory/'.gitignore').write_text('*\n', encoding='ascii')
    shutil.copy2(exe, directory/'ecm.exe')
    for path in exe.parent.iterdir():
        if path.is_file() and (path.suffix.lower()=='.dll' or path.name.endswith('.dll.json')):
            shutil.copy2(path, directory/path.name)
    if not (directory/'ecm_cuda.dll').is_file():
        raise FileNotFoundError('Select ecm.exe from a build containing ecm_cuda.dll')
    return {f.relative_to(root).as_posix():sha(f) for f in directory.iterdir() if f.is_file() and f.name!='.gitignore'}


def pinned_type20(plan, shape, memory, p, b1, batch, naf, recipe):
    """Use an isolated tune row to request dispatch. Its synthetic rate is never reported."""
    budget = int(memory['budget_bytes'])
    owned = int(memory['owned_bytes'])
    peak = min(budget, max(owned, int(memory['observed_bytes'])))
    return dict(max_exp=int(shape['ntt_plan_max_exp']), length=int(plan['length']), iter_per_s=1000*batch,
                batch=batch, ntt_type='stage1_crt20', condition=0, bpw=int(plan['bpw']), tile=int(plan['tile_layers']),
                max_radix_bits=0, passes_forward=int(plan['forward_passes']), forward=plan['forward_layers'],
                inverse=plan['inverse_layers'], graph_bits=int(plan['graph_bits']), warp_tail=int(plan['warp_tail']),
                curve='edwards', naf_window=naf, dataflow=int(plan['dataflow']), ntt_memory_bytes=owned,
                benchmark_kind='stage1_naf_stratified', segments=(p+8191)//8192, carry_bits=64,
                uniform_digits=int(p % int(plan['length']) == 0), b1=b1, reference_bits=p, repeats=1, stddev_seconds=0,
                budget_bytes=budget, peak_bytes=peak, sample_target_ms=16, block_steps=16, timed_steps=16,
                median_ms=16, total_device_ms=16, naf_columns=16, sample_nonzero=2, sample_phase=2,
                sample_pool_steps=16, uses=recipe)


def type20_command(root, work, settings, case, b1, row=None):
    cfg = work/'ecm.toml'
    cfg.write_text(f'''config_version=4
[shared]
log_file=""
tune_file="tune.toml"
[stage1]
checkpoint_interval_seconds=0
ntt_curve_init="gmp"
target="gpu"
param="e"
gpu_algorithm="ntt"
stage1_gpu_device={case['device']}
ntt_convolution="20"
ntt_length={case['length']}
ntt_window_bits={settings['graph']}
edwards_naf_window_bits={settings['naf']}
handoff_mode="off"
exponent_cache_dir="off"
ntt_memory_mib={settings['memory_mib']}
naf_memory_mb={settings['naf_memory_mb']}
[stage2]
tune_runtime_enabled=false
''', encoding='utf-8')
    if row:
        (work/'tune.toml').write_text(f'''[profile]
format = 23
unit = "full_stage2"
[condition.0]
uuid_hex = "{case['uuid']}"
[ntt]
matrix = [
    {json.dumps(list(row))},
    {json.dumps(list(row.values()))},
]
''', encoding='utf-8')
    return ([root/'bin/ecm.exe', 'stage1', '--config', cfg, '--gpu-backend', 'cuda', '-d', case['device'], '--ckpt', 0,
             '--ntt-diagnostics', '-gpucurves', case['batch'], '-sigma', settings['sigma'], '-save', work/'points.save', b1, b1],
            f"2^{settings['p']}-1\n".encode('ascii'))


def prepare_type20(root, settings, devices, run):
    cases = []
    for dev in devices:
        for batch in settings['batches']:
            work = root/'qualification'/f"gpu{dev['ordinal']}-b{batch}"
            work.mkdir(parents=True)
            case = dict(device=dev['ordinal'], uuid=dev['uuid'], batch=batch, length=settings['length'])
            command, stdin = type20_command(root, work, settings, case, 128)
            run(command, work, 'app.log', stdin=stdin)
            log = (work/'app.log').read_text(encoding='utf-8', errors='replace')
            plan = checked_fields(log, 'stage1_ntt_plan:')
            execution = checked_fields(log, 'Stage1 execution:')
            memory = checked_fields(log, 'stage1_ntt_memory:')
            if execution['ntt_type']!='20' or int(plan['curves'])!=batch or int(plan['length'])!=settings['length']:
                raise ValueError(f'Qualification did not execute the requested Type 20 shape: {work}')
            for mode, recipe in CRT_MODES.items():
                if batch==1 and mode!='single':
                    continue
                row = pinned_type20(plan, execution, memory, settings['p'], settings['b1'], batch, settings['naf'], recipe)
                cases.append(dict(case, id=f"gpu{dev['ordinal']}-b{batch}-{mode}", variant=mode, row=row,
                                  qualification=work.relative_to(root).as_posix()))
    return cases, {}


def production_pm1(root, settings, dev, kind, length):
    # Reuse the tracked queue fixture and its Prime95 checksum/handoff checks.
    sys.path.insert(0, str(REPO/'test'))
    from test_pm1_stage1_crt import endpoint, run, setup

    work = root/'qualification'/f"gpu{dev['ordinal']}-type{kind}-n{length or 'auto'}"
    work.parent.mkdir(parents=True,exist_ok=True)
    p, b1 = settings['p'], settings['validation_b1']
    work, ticket = setup(work.parent, work.name, dev['ordinal'], p, b1, kind, length=length, graph=4)
    os.environ['ECM_PRPLL_KERNEL_CACHE_DIR'] = str(work/'cache')
    try:
        log = run(root/'bin/ecm.exe', work)
    finally:
        os.environ.pop('ECM_PRPLL_KERNEL_CACHE_DIR')
    plan = checked_fields(log, 'pm1_stage1_ntt:')
    if not plan['shape'].startswith(f'{kind}:') or 'switching from guarded' in log or int(plan['graph'])!=4:
        raise ValueError(f'Production used a fallback or unexpected plan: {work}')
    _, digest = endpoint(work, p, b1, ticket)
    files = list((work/'cache/prpll-plans').glob('*/plan.txt'))
    shapes = [f.parent for f in files if list(map(int, f.read_text().splitlines()[1].split()[:3])) ==
              [kind, p, int(plan['length'])]]
    if len(shapes)!=1:
        raise ValueError(f'Expected one generated plan for {work}, found {len(shapes)}')
    [directory] = shapes
    return dict(plan=directory.relative_to(root).as_posix(), production_digest=digest, requested_length=length,
                length=int(plan['length']), fft=(directory/'fft.txt').read_text().strip(),
                qualification=work.relative_to(root).as_posix(), kind=kind)


def prepare_pm1(root, settings, devices, probe, run):
    if probe:
        shutil.copy2(probe, root/'bin/pm1_probe.exe')
    else:
        run(['powershell.exe', '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
             '-File', HERE/'build_pm1_probe.ps1', '-Build', root/'build-probe'],
            root, 'build-probe.log', timeout=180)
        shutil.copy2(root/'build-probe/pm1_probe.exe', root/'bin/pm1_probe.exe')
    files = { 'bin/pm1_probe.exe':sha(root/'bin/pm1_probe.exe') }
    rng = random.Random(settings['seed'])
    p = settings['p']
    for lane in range(max(settings['batches'])):
        path = root/f'seed{lane}.bin'
        path.write_bytes((rng.getrandbits(p-2) | 1).to_bytes((p+7)//8, 'little'))
        files[path.name] = sha(path)
    cases, reference = [], None
    for dev in devices:
        for kind, length in settings['plans']:
            recipe = production_pm1(root, settings, dev, kind, length)
            reference = reference or recipe['production_digest']
            if recipe['production_digest']!=reference:
                raise ValueError(f"Different verified Prime95 endpoint in {recipe['qualification']}")
            for file in (root/recipe['plan']).iterdir():
                if file.is_file():
                    files[file.relative_to(root).as_posix()] = sha(file)
            for batch in settings['batches']:
                cases.append(dict(recipe, device=dev['ordinal'], uuid=dev['uuid'], batch=batch,
                                  id=f"gpu{dev['ordinal']}-type{kind}-n{length or 'auto'}-b{batch}",
                                  variant=f"{kind} / {recipe['length']}"))
    return cases, files


def make_command(root, work, spec, case, phase):
    settings = spec['settings']
    if spec['workload']=='type20':
        return type20_command(root, work, settings, case, settings['b1'], case['row'])
    steps = 3 if phase=='ncu' else settings['steps']
    mode = {'ncu':'step', 'nsys':'system', 'timing':'plain'}[phase]
    return ([root/'bin/pm1_probe.exe', root/case['plan'], root, work, case['device'], steps, case['batch'], mode], b'')


def result(work, spec, case, phase):
    log = (work/'app.log').read_text(encoding='utf-8', errors='replace')
    if spec['workload']=='type20':
        plan = checked_fields(log, 'stage1_ntt_plan:')
        shape = checked_fields(log, 'Stage1 execution:')
        timing = checked_fields(log, 'stage1_ntt_timing:')
        expected = dict(device=str(case['device']), p=str(spec['settings']['p']), curves=str(case['batch']),
                        length=str(case['length']), dataflow=str(case['row']['dataflow']), graph_bits=str(case['row']['graph_bits']),
                        uses=case['row']['uses'])
        if any(plan.get(k)!=v for k,v in expected.items()) or shape['ntt_type']!='20' or timing['stopped']!='0':
            raise ValueError(f'Unexpected Type 20 dispatch or stop in {work}: {plan}')
        points = (work/'points.save').read_text(encoding='utf-8').splitlines()
        sigmas = sorted(int(re.search(r'\bSIGMA=(\d+)',row)[1]) for row in points)
        first = spec['settings']['sigma']
        if sigmas!=list(range(first,first+case['batch'])):
            raise ValueError(f'Missing or unexpected curve data in {work}')
        digests = [hashlib.sha256('\n'.join(sorted(points)).encode()).hexdigest()]
        steps, ms = int(timing['columns']), float(timing['device_ms'])
    else:
        plan = checked_fields(log, 'pm1_probe:')
        steps = 3 if phase=='ncu' else spec['settings']['steps']
        expected = dict(device=str(case['device']), p=str(spec['settings']['p']), tasks=str(case['batch']),
                        length=str(case['length']), type=str(case['kind']), steps=str(steps), graph='16')
        if any(plan.get(k)!=v for k,v in expected.items()):
            raise ValueError(f'Unexpected P−1 probe dispatch in {work}: {plan}')
        files = [work/f'result{i}.bin' for i in range(case['batch'])]
        if any(f.stat().st_size!=(spec['settings']['p']+7)//8 for f in files):
            raise ValueError(f'Incomplete P−1 residue in {work}')
        digests, ms = [sha(f) for f in files], float(plan['device_ms'])
    if steps<=0 or ms<=0:
        raise ValueError(f'No completed work in {work}')
    return dict(plan=plan, digests=digests, steps=steps, device_ms=ms)
