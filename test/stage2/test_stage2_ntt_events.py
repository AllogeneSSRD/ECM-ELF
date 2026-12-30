"""Verify exact NTT allocation/free order against extracted production code.

Native FuseCtx, fuse planning/allocation and arena code run on opaque CPU handles.
Only GPU launches/queries are stubbed. This proves normal successful owned NTT
payload events and cap-refusal prefixes, not NTT arithmetic or full admission.
"""
from pathlib import Path

import argparse
import hashlib
import json
import re
import time

from stage2_probe import clean_env, run_logged, write_json
from stage2_native_source import NTT_FILES, block, arena_source, fuse_source, remove_table_launches

ROOT = Path(__file__).resolve().parents[2]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def replace_one(text, old, new):
    # Keep the full extracted function exact. For short C++ anchors, indentation
    # and pointer spacing may change while the operation must still occur once.
    pattern = re.escape(old)
    if '\n' not in old:
        tokens = re.findall(r'\w+|::|->|\S', old)
        pattern = r'(?<!\w)' + r'\s*'.join(map(re.escape, tokens))
    matches = list(re.finditer(pattern, text))
    if len(matches) != 1:
        raise ValueError('native annotation anchor is not unique: ' + old)
    match = matches[0]
    return text[:match.start()] + new + text[match.end():]


def extract():
    fuse = fuse_source()
    device = block(fuse, 'bool fuse_shape_device_supported()')
    # Deterministic CPU descriptor selection for the measured-policy branch.
    # This does not query or claim to emulate driver free memory.
    fuse = replace_one(fuse, device, 'bool fuse_shape_device_supported(){return true;}')
    fuse, removed = remove_table_launches(fuse)
    if removed != 6:
        raise ValueError('native fuse launch count changed')
    for field, site in [('tblF', 'NttBaseTileF'), ('tblI', 'NttBaseTileI'),
                        ('coarse_scratch', 'NttBaseScratch'), ('radix_scratch', 'NttBaseRadix')]:
        anchor='fuse_base_allocate(&c.'+field+','
        fuse=replace_one(fuse, anchor, 'native_site='+site+';native_index=0;'+anchor)
    for field, site in [('passF', 'NttTablePassF'), ('radF', 'NttTableRadF'),
                        ('passI', 'NttTablePassI'), ('radI', 'NttTableRadI')]:
        anchor='CK(cudaMalloc(&c.'+field+'[p],'
        fuse=replace_one(fuse, anchor, 'native_site='+site+';native_index=p;'+anchor)
    arena=arena_source()
    arena=replace_one(arena, 'auto allocate=[&](unsigned long long **p, int index) {',
        'auto allocate=[&](unsigned long long **p, int index) { native_site=NttMemorySite(NttWorkspaceA+index-1);native_index=0;')
    arena=replace_one(arena, 'auto allocate_legacy=[&](unsigned long long **p) {',
        'auto allocate_legacy=[&](unsigned long long **p) {native_site=p==&e.dA?NttKeyedA:p==&e.dB?NttKeyedB:NttKeyedQ;native_index=0;')
    arena=replace_one(arena, 'cudaMalloc((void**)&carry_scratch,need)',
        '(native_site=NttCarry,native_index=0,cudaMalloc((void**)&carry_scratch,need))')
    for field, site in [('small->dOut','NttDigitsOutput'), ('e.dOut','NttDigitsOutput'), ('e.dRes','NttDigitsResult')]:
        anchor='NttArena::try_malloc(&'+field+', '+('2 * nbatch' if field=='e.dRes' else 'out_slots * nbatch')+' * sizeof(unsigned long long))'
        arena=replace_one(arena, anchor, '(native_site='+site+',native_index=0,'+anchor+')')
    return fuse, arena, removed


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--vcvars', type=Path, default=Path(r'C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat'))
    args=ap.parse_args();out=args.output.resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('use a fresh output directory')
    out.mkdir(parents=True, exist_ok=True)
    (out/'.gitignore').write_text('*\n', encoding='ascii')
    header=ROOT/'src/common/stage2/planning/ntt_memory.h'
    template=Path(__file__).with_name('stage2_ntt_events_fixture.cpp')
    files=[*NTT_FILES, ROOT/'test/support/cpp_source.py', ROOT/'test/stage2/stage2_native_source.py', header, template, Path(__file__).resolve(),
           ROOT/'src/common/stage2/planning/requests.h',ROOT/'src/common/stage2/geometry.h']
    identities={str(p.relative_to(ROOT)):sha(p) for p in files}
    result=dict(complete=False, sources=identities, gpu_calls=0)
    try:
        start=time.monotonic();fuse,arena,removed=extract()
        text=template.read_text(encoding='utf-8').replace('// @NATIVE_FUSE@',fuse).replace('// @NATIVE_ARENA@',arena)
        cpp=out/'fixture.cpp'
        include='"../../src/common/stage2/planning/ntt_memory.h"'
        cpp.write_text(text.replace(include,'"'+header.as_posix()+'"'),encoding='utf-8')
        mutated=out/'wrong_release_order.h'
        bad=header.read_text(encoding='utf-8').replace('"requests.h"','"'+(ROOT/'src/common/stage2/planning/requests.h').as_posix()+'"')
        bad=replace_one(bad,'std::make_pair(a.index,a.site)<std::make_pair(b.index,b.site)',
                            'std::make_pair(a.index,a.site)>std::make_pair(b.index,b.site)')
        mutated.write_text(bad,encoding='utf-8')
        bad_cpp=out/'wrong_fixture.cpp';bad_cpp.write_text(text.replace(include,'"'+mutated.as_posix()+'"'),encoding='utf-8')
        command=out/'compile.cmd'
        lines=['@echo off','call "'+str(args.vcvars)+'" >nul 2>&1','if errorlevel 1 exit /b 1']
        for src,exe in [(cpp,out/'fixture.exe'),(bad_cpp,out/'wrong_fixture.exe')]:
            lines+=['cl /nologo /std:c++17 /EHsc /O2 /utf-8 "'+str(src)+'" /Fe:"'+str(exe)+'" /Fo:"'+str(src.with_suffix('.obj'))+'"','if errorlevel 1 exit /b 1']
        command.write_text('\n'.join(lines)+'\n',encoding='utf-8')
        env=clean_env('NTT_')
        compiled=run_logged(['cmd.exe','/d','/c',str(command)], out/'compile.log', timeout=180, env=env)
        if compiled.returncode:raise ValueError('CPU compilation failed; see compile.log')
        run=run_logged([str(out/'fixture.exe')], out/'fixture.log', timeout=120, env=env)
        if run.returncode:raise ValueError('CPU event proof failed; see fixture.log')
        result['fixture']=json.loads(run.stdout)
        if result['fixture']['bad'] or result['fixture']['gpu_calls']:raise ValueError('invalid CPU-only result')
        wrong=run_logged([str(out/'wrong_fixture.exe')], out/'wrong_fixture.log', timeout=120, env=env)
        if wrong.returncode!=1 or b'event_order_or_payload' not in wrong.stderr:raise ValueError('wrong free order was not rejected')
        if identities!={str(p.relative_to(ROOT)):sha(p) for p in files}:raise ValueError('source changed during proof')
        result.update(complete=True,elapsed_seconds=time.monotonic()-start,removed_gpu_launches=removed,
                      binary_sha256=sha(out/'fixture.exe'),generated_sha256=sha(cpp),
                      compile_log_sha256=sha(out/'compile.log'),fixture_log_sha256=sha(out/'fixture.log'),
                      mutated_header_sha256=sha(mutated),mutated_binary_sha256=sha(out/'wrong_fixture.exe'),
                      mutation_returncode=wrong.returncode,mutation_log_sha256=sha(out/'wrong_fixture.log'),
                      extraction_sha256=hashlib.sha256((fuse+arena).encode()).hexdigest())
    except Exception as exc:
        result['error']=str(exc);raise
    finally:
        write_json(out/'checks.json', result)
    print(json.dumps(result['fixture']))


if __name__=='__main__':main()
