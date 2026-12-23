#!/usr/bin/env python3
"""Check reset-window partial products against an independent integer Montgomery ladder."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'test/stage1'))

import argparse
import csv
from functools import lru_cache
import hashlib
import json
import math
import os
import struct
import subprocess

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tools/bench'))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tools/stat'))
from bench_stage1_prac_windows import sample
from ecm_prac_plan import prac_counts, prime_multiplicity, prime_window
from stage1_checkpoint_decode import batch, progressed
from test_cuda_prac import checkpoints, run, rows


def double(point, a24, n):
    x, z = point
    aa = (x + z)**2 % n; bb = (x - z)**2 % n; e = (aa - bb) % n
    return aa * bb % n, e * (bb + a24 * e) % n


def add(p, q, difference, n):
    u = (p[0] + p[1]) * (q[0] - q[1]) % n
    v = (p[0] - p[1]) * (q[0] + q[1]) % n
    return difference[1] * (u + v)**2 % n, difference[0] * (u - v)**2 % n


@lru_cache(maxsize=1024)
def multiply(sigma, scalar, n):
    u = (sigma*sigma - 5) % n; v = 4*sigma % n
    point = pow(u, 3, n), pow(v, 3, n)
    a24 = pow(v-u, 3, n) * (3*u+v) * pow(16*pow(u, 3, n)*v % n, -1, n) % n
    left, right = point, double(point, a24, n)
    for bit in bin(scalar)[3:]:
        summed = add(left, right, point, n)
        if bit == '0': left, right = double(left, a24, n), summed
        else: left, right = summed, double(right, a24, n)
    return left


def prime(p):
    return p >= 2 and (p == 2 or p % 2 != 0 and all(p % d for d in range(3, math.isqrt(p)+1, 2)))


def prac_cache_path(cache, b1, torsion, width=7):
    suffix = f"_b{b1}_t{torsion}_s{width}.bin"
    v2 = cache / ("prac_v2" + suffix)
    return v2 if v2.exists() or width != 7 else cache / ("prac_v1" + suffix)


@lru_cache(maxsize=64)
def prime_slice(b1, torsion, first, count):
    result = []
    for low in range(2, b1 + 1, 1 << 20):
        segment = prime_window(low, min(low + (1 << 20) - 1, b1))
        if b1 == 2 and torsion == 12:
            segment.append(3)
        if first < len(segment):
            result.extend(segment[first:first + count - len(result)])
            if len(result) == count:
                return result
        first = max(0, first - len(segment))
    raise ValueError("PRAC prime window extends past the sieve")


def cached_window(file, position, requested_count):
    with file.open('rb') as source:
        magic, b1, scalar_id, records, full_work, checksum, version, search, t, endian = struct.unpack('<6Q4I',source.read(64))
        assert magic == 0x31504e414c504345 and endian == 0x12345678
        assert version in (1, 2) and 1 <= search <= 50
        count = min(requested_count, records)
        first = 0 if position == 'prefix' else (records-count)//2 if position == 'middle' else records-count
        if version == 1:
            assert file.stat().st_size == 64 + 16*records
            source.seek(64 + 16*first)
            entries = [struct.unpack('<4I', source.read(16)) for _ in range(count)]
        else:
            assert file.stat().st_size == 120 + 4*records
            source.seek(120 + 4*first)
            seeds = struct.unpack(f'<{count}I', source.read(4*count))
            entries = []
            for p, seed in zip(prime_slice(b1, t, first, count), seeds, strict=True):
                repeats = max(1, prime_multiplicity(p, b1))
                if t == 12:
                    repeats += 2 if p == 2 else int(p == 3 and b1 >= 3)
                dbl, dadd = (1, 0) if p == 2 else prac_counts(p, seed)
                entries.append((p, seed, repeats, 5*dbl+6*dadd))
    return b1, t, full_work, first, entries


def product(cache, result):
    torsion = 12 if result['exponent'] == 'choose12' else 1
    file = prac_cache_path(cache, result["B1"], torsion, result["prac_search"])
    b1, t, full_work, first, entries = cached_window(file, result["position"], result["requested_count"])
    assert (b1, t, full_work) == (result["B1"], torsion, result["full_work"])
    assert (result["first"], result["count"]) == (first, len(entries))
    scalar = 1; work = 0
    for p, d, repeats, cost in entries:
        assert prime(p) and (p <= b1 or b1==2 and torsion==12 and p==3)
        power = p; expected = 1
        while power <= b1//p: power *= p; expected += 1
        if torsion==12: expected += 2 if p==2 else 1 if p==3 and b1>=3 else 0
        assert repeats == expected
        dbl, dadd = (1,0) if p==2 else prac_counts(p,d)
        assert cost == 5*dbl+6*dadd
        scalar *= p**repeats; work += cost*repeats
    assert work == result['work']
    assert (entries[0][0],entries[-1][0]) == (result['p_first'],result['p_last'])
    return scalar


def verify(cache, folder, result):
    scalar = product(cache,result); n = 2**result['bits']-1
    with (folder/'window_q.csv').open(encoding='ascii',newline='') as source:
        actual = list(csv.DictReader(source))
    assert len(actual) == result['curves']
    for i,row in enumerate(actual):
        assert row['kind']=='partial_product' and int(row['b1'])==result['B1']
        assert tuple(map(int,(row['first'],row['count'],row['work']))) == (result['first'],result['count'],result['work'])
        sigma = int(row['sigma']); assert sigma == result['sigma']+i
        x,z = int(row['x'],16),int(row['z'],16)
        assert 0 <= x < n and 0 <= z < n and (x or z), 'Noncanonical/degenerate GPU coordinates'
        ox,oz = multiply(sigma,scalar,n)
        assert (ox or oz) and x*oz%n == ox*z%n, f'Window Q mismatch: {folder}, sigma={sigma}'
    projected = result['full_work']*result['kernel_ms']/(result['work']*result['measured'])/1000/result['curves']
    # Both native fields print six decimals; a nanosecond rounding error is
    # amplified when a tiny gate window projects a production-size total W.
    tolerance = 0.5e-6 * result['full_work']/(result['work']*result['measured'])/1000/result['curves'] + 0.5e-6
    assert abs(projected-result['projected_s_per_curve']) <= tolerance + 1e-12
    return len(actual)


def assert_no_checkpoint_progress(folder):
    # The task driver may create a batch manifest that only reserves sigmas.
    for path in checkpoints(folder):
        assert path.suffix == ".ckpt" and not progressed(batch(path)[1]), path


def verify_checkpoint_rejected(exe, folder, cache, device, tpi, registers, variant, sigma):
    checkpoint, = checkpoints(folder)
    snapshot = checkpoint.read_bytes()
    try:
        sample(exe, folder, 4423, 1000, 8, device, tpi, registers, variant,
               "tail", 4, 0.001, 1, cache, True, sigma=sigma, exponent="choose12")
    except RuntimeError as error:
        assert "window sample cannot resume a production checkpoint" in str(error), error
    else:
        raise AssertionError("window accepted an in-progress production checkpoint")
    assert checkpoints(folder) == [checkpoint] and checkpoint.read_bytes() == snapshot
    assert not (folder / "window_q.csv").exists()


def rejected(exe, folder, cache, settings, message, device, bits=4423):
    folder.mkdir()
    env = dict(os.environ, ECM_GPU_STAGE1_ALGO='prac',ECM_PRAC_REG_TARGET='255',
        ECM_PRAC_VARIANT='baseline',ECM_STAGE1_TPI='0',ECM_PRAC_WINDOW='tail',
        ECM_PRAC_WINDOW_COUNT='4',ECM_PRAC_WINDOW_WARMUP='1',ECM_PRAC_WINDOW_DUMP='1',
        ECM_GPU_STAGE1_SAMPLE_SECONDS='0.001',ECM_PRAC_PLAN_CACHE=str(cache))
    for key in ('ECM_PRAC_WINDOW_CHUNK','ECM_PRAC_TARGET_MS','ECM_GPU_DUMP'):
        env.pop(key,None)
    env.update(settings)
    cmd = [str(exe),'--curve','mont','--target','gpu','-d',str(device),'--gpu-param','0','-sigma','0:26','-gpucurves','8',
        '--ckpt','0','--exp-cache',str(cache),'-savea','completed.save','1000','0']
    proc = subprocess.run(cmd,input=f'(2^{bits}-1)\n'.encode('ascii'),env=env,cwd=folder,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
    text=proc.stdout.decode('utf-8',errors='replace');(folder/'run.log').write_text(text,encoding='utf-8')
    assert proc.returncode==1 and message in text and 'PRAC_WINDOW_DONE' not in text, (
        f'{folder}: exit={proc.returncode}, expected rejection={message!r}; see run.log')
    assert_no_checkpoint_progress(folder)
    assert not (folder/'window_q.csv').exists()
    assert not rows(folder)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exe',type=Path,default=Path('build_dev/build_cuda_cmake/prac/ecm_cuda.exe'))
    p.add_argument('--cache',type=Path)
    p.add_argument('--device',type=int,default=1)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--production',action='store_true',help='Also verify 16-record B1=10m/260m subproducts using existing caches')
    p.add_argument('--outline-add',action='store_true',help='Also gate the shared xADD candidate at 4608/TPI16')
    p.add_argument('--single-add',action='store_true',help='Also gate the single inline xADD site at 4608/TPI16')
    p.add_argument('--single-compact',action='store_true',help='Also gate single inline xADD plus compact DBL at 4608/TPI16')
    p.add_argument('--single-compact-tpi32',action='store_true',help='Also gate explicit 4608/TPI32 single-compact; requires --single-compact')
    p.add_argument('--single-compact-reg128',action='store_true',help='Also gate 4608/TPI16 single-compact at register cap128; requires --single-compact')
    p.add_argument('--production-counts',type=int,nargs='+',default=[16],help='Production window lengths, each 1..32')
    p.add_argument('--production-chunks',type=int,nargs='+',default=[0],help='Per-launch record counts, 0 means unsplit')
    a=p.parse_args();exe=a.exe.resolve(strict=True);cache=(a.cache or exe.parent).resolve();root=a.output.resolve()
    if a.single_compact_tpi32 and not a.single_compact:p.error('--single-compact-tpi32 requires --single-compact')
    if a.single_compact_reg128 and not a.single_compact:p.error('--single-compact-reg128 requires --single-compact')
    if any(not 1 <= count <= 32 for count in a.production_counts):p.error('Production window counts must be 1..32')
    if any(not 0 <= chunk <= min(a.production_counts) for chunk in a.production_chunks):p.error('Chunks must be in 0..smallest production count')
    root.mkdir(parents=True,exist_ok=False);results=[]
    for n in (2203,4423,8191):
        configs=[('baseline',0,255)]
        if n in (2203,4423):configs += [('baseline',32,255)]
        if n==4423:configs += [('compact',16,255),('compact',16,168)]
        if n==4423 and a.outline_add:configs += [('outline-add',16,255),('outline-add',16,168)]
        if n==4423 and a.single_add:configs += [('single-add',16,255),('single-add',16,168)]
        if n==4423 and a.single_compact:configs += [('single-compact',16,255),('single-compact',16,168)]
        if n==4423 and a.single_compact_tpi32:configs += [('single-compact',32,255),('single-compact',32,168)]
        if n==4423 and a.single_compact_reg128:configs += [('single-compact',16,128)]
        for variant,tpi,registers in configs:
            for exponent in ('lcm','choose12'):
                for position in ('prefix','middle','tail'):
                    folder=root/f'n{n}_{variant}_t{tpi}_reg{registers}_{exponent}_{position}'
                    r=sample(exe,folder,n,1000,8,a.device,tpi,registers,variant,position,4,0.001,1,cache,True,exponent=exponent)
                    r['Q_compared']=verify(cache,folder,r);r['passed']=True;results.append(r)
    for b1,sigma,exponent in [(2,26,'choose12'),(10000,4611686018427511360,'choose12')]:
        for position in ('prefix','middle','tail'):
            folder=root/f'boundary_b{b1}_{position}'
            r=sample(exe,folder,4423,b1,8,a.device,16,168,'compact',position,16,0.001,1,cache,True,sigma=sigma,exponent=exponent)
            r['Q_compared']=verify(cache,folder,r);r['passed']=True;results.append(r)
    slicing_signatures={};bitwise_slice_checks=0
    if a.production:
        for b1 in (10000000,260000000):
            configs = [('baseline',16,255),('baseline',16,168),('compact',16,255),('compact',16,168)]
            if a.outline_add:configs += [('outline-add',16,255),('outline-add',16,168)]
            if a.single_add:configs += [('single-add',16,255),('single-add',16,168)]
            if a.single_compact:configs += [('single-compact',16,255),('single-compact',16,168)]
            if a.single_compact_tpi32:configs += [('single-compact',32,255),('single-compact',32,168)]
            if a.single_compact_reg128:configs += [('single-compact',16,128)]
            for variant,tpi,registers in configs:
                for count in a.production_counts:
                    for chunk in a.production_chunks:
                        for position in ('prefix','middle','tail'):
                            folder=root/f'production_b{b1}_{variant}_t{tpi}_reg{registers}_c{count}_chunk{chunk}_{position}'
                            r=sample(exe,folder,4423,b1,8,a.device,tpi,registers,variant,position,count,0.001,1,cache,True,chunk=chunk)
                            signature=hashlib.sha256((folder/'window_q.csv').read_bytes()).hexdigest()
                            key=(b1,variant,tpi,registers,count,position)
                            if key in slicing_signatures:
                                assert signature==slicing_signatures[key], 'Slicing changed projective output bytes'
                                bitwise_slice_checks+=1
                            else:slicing_signatures[key]=signature
                            r['Q_compared']=verify(cache,folder,r);r['passed']=True;results.append(r)
    # A window must refuse a production checkpoint without modifying it.
    # The baseline kernel can subsequently resume it at the same TPI.
    settings=('(2^4423-1)',1000,8,4611686018427511360,'choose12')
    checkpoint_variant='single-compact' if a.single_compact else 'single-add' if a.single_add else 'compact'
    checkpoint_registers=128 if a.single_compact_reg128 else 168
    folder=root/'checkpoint_isolation'
    text=run(exe,folder,*settings,'prac',a.device,sample=0.000001,tpi=16,registers=checkpoint_registers,variant=checkpoint_variant)
    assert 'sample limit reached' in text and len(checkpoints(folder)) == 1
    verify_checkpoint_rejected(exe, folder, cache, a.device, 16, checkpoint_registers, checkpoint_variant, settings[3])
    run(exe,root/'checkpoint_reference',*settings,'cpu',a.device)
    text=run(exe,folder,*settings,'prac',a.device,tpi=16,registers=255,variant='baseline')
    assert 'checkpoint resumed' in text and rows(folder)==rows(root/'checkpoint_reference')
    assert not checkpoints(folder)
    if a.single_compact_tpi32:
        folder=root/'checkpoint_isolation_tpi32'
        text=run(exe,folder,*settings,'prac',a.device,sample=0.000001,tpi=32,registers=168,variant='single-compact')
        assert 'sample limit reached' in text and len(checkpoints(folder)) == 1
        verify_checkpoint_rejected(exe, folder, cache, a.device, 32, 168, 'single-compact', settings[3])
        text=run(exe,folder,*settings,'prac',a.device,tpi=32,registers=255,variant='baseline')
        assert 'checkpoint resumed' in text and rows(folder)==rows(root/'checkpoint_reference')
        assert not checkpoints(folder)
    failures=[({'ECM_PRAC_WINDOW':'bad'},'must be prefix, middle or tail'),
              ({'ECM_PRAC_WINDOW_COUNT':'0'},'count must be 1..32'),
              ({'ECM_PRAC_WINDOW_COUNT':'-1'},'invalid ECM_PRAC_WINDOW_COUNT'),
              ({'ECM_GPU_STAGE1_SAMPLE_SECONDS':'nan'},'sample seconds must be finite'),
              ({'ECM_GPU_STAGE1_SAMPLE_SECONDS':'0'},'sample seconds must be finite'),
              ({'ECM_PRAC_WINDOW_CHUNK':'-1'},'invalid ECM_PRAC_WINDOW_CHUNK'),
              ({'ECM_PRAC_WINDOW_CHUNK':'5'},'chunk must not exceed selected count'),
              ({'ECM_PRAC_VARIANT':'compact','ECM_STAGE1_TPI':'32'},'policy is unavailable'),
              ({'ECM_PRAC_VARIANT':'compact','ECM_PRAC_REG_TARGET':'0'},'register policy 255 or 168'),
              ({'ECM_GPU_STAGE1_ALGO':'ladder'},'requires ECM_GPU_STAGE1_ALGO=prac')]
    if a.outline_add:
        failures += [({'ECM_PRAC_VARIANT':'outline-add','ECM_STAGE1_TPI':'32'},'policy is unavailable'),
                     ({'ECM_PRAC_VARIANT':'outline-add','ECM_PRAC_REG_TARGET':'0'},'register policy 255 or 168'),
                     ({'ECM_PRAC_VARIANT':'outline-add','ECM_GPU_STAGE1_ALGO':'resident'},'requires ECM_GPU_STAGE1_ALGO=prac')]
    if a.single_add:
        failures += [({'ECM_PRAC_VARIANT':'single-add','ECM_STAGE1_TPI':'32'},'policy is unavailable'),
                     ({'ECM_PRAC_VARIANT':'single-add','ECM_PRAC_REG_TARGET':'0'},'register policy 255 or 168'),
                     ({'ECM_PRAC_VARIANT':'single-add','ECM_GPU_STAGE1_ALGO':'resident'},'requires ECM_GPU_STAGE1_ALGO=prac')]
    if a.single_compact:
        failures += [({'ECM_PRAC_VARIANT':'single-compact','ECM_STAGE1_TPI':'8'},'ECM_STAGE1_TPI must be 0, 16 or 32'),
                     ({'ECM_PRAC_VARIANT':'single-compact','ECM_PRAC_REG_TARGET':'0'},'register policy 255 or 168'),
                     ({'ECM_PRAC_VARIANT':'single-compact','ECM_GPU_STAGE1_ALGO':'resident'},'requires ECM_GPU_STAGE1_ALGO=prac')]
    if a.single_compact_reg128:
        failures += [({'ECM_PRAC_REG_TARGET':'128','ECM_PRAC_VARIANT':variant},'128-register policy requires single-compact variant')
                     for variant in ('baseline','compact','outline-add','single-add')]
        failures += [({'ECM_PRAC_REG_TARGET':'128','ECM_PRAC_VARIANT':'single-compact','ECM_STAGE1_TPI':'32'},'policy is unavailable')]
    for i,(settings,message) in enumerate(failures):rejected(exe,root/f'reject{i}',cache,settings,message,a.device)
    unsupported_tier_cases=0
    for variant,enabled in [('single-add',a.single_add),('single-compact',a.single_compact)]:
        if enabled:
            for bits in (2203,8191):
                rejected(exe,root/f'reject_{variant}_n{bits}',cache,{'ECM_PRAC_VARIANT':variant},
                    'policy is unavailable',a.device,bits=bits)
                unsupported_tier_cases+=1
    if a.single_compact_tpi32:
        for bits in (2203,8191):
            rejected(exe,root/f'reject_single-compact_t32_n{bits}',cache,
                {'ECM_PRAC_VARIANT':'single-compact','ECM_STAGE1_TPI':'32'},'policy is unavailable',a.device,bits=bits)
            unsupported_tier_cases+=1
    if a.single_compact_reg128:
        for bits in (2203,8191):
            rejected(exe,root/f'reject_single-compact_reg128_n{bits}',cache,
                {'ECM_PRAC_VARIANT':'single-compact','ECM_PRAC_REG_TARGET':'128'},'policy is unavailable',a.device,bits=bits)
            unsupported_tier_cases+=1
    for result in results:
        assert_no_checkpoint_progress(Path(result["log"]).parent)
    report=dict(binary_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),results=results,
        window_Q_compared=sum(r['Q_compared'] for r in results),resume_Q_compared=16 if a.single_compact_tpi32 else 8,
        rejection_cases=len(failures)+unsupported_tier_cases+1+int(a.single_compact_tpi32),production_windows=a.production,
        production_counts=a.production_counts if a.production else [],
        production_chunks=a.production_chunks if a.production else [],
        bitwise_slice_checks=bitwise_slice_checks,outline_add=a.outline_add,single_add=a.single_add,
        single_compact=a.single_compact,
        single_compact_tpi32=a.single_compact_tpi32,
        single_compact_reg128=a.single_compact_reg128,checkpoint_registers=checkpoint_registers,
        checkpoint_variant=checkpoint_variant,cpu_oracle_cache=multiply.cache_info()._asdict(),passed=True)
    (root/'summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='results'}),flush=True)


if __name__=='__main__':main()
