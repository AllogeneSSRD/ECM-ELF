"""Exercise GUI self-hosted analysis from a relocated directory without helper EXEs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from portable_runtime import copy_tls_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    source, out = args.exe.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    portable = out / '中文-portable'
    portable.mkdir()
    exe = portable / 'ecm_gui_v2.exe'
    shutil.copy2(source, exe)
    copy_tls_runtime(source.parent, portable)
    (portable / 'resource/pari').mkdir(parents=True)
    for name in ('gmp-10.dll', 'resource/pari/libpari.dll'):
        shutil.copy2(source.parent / name, portable / name)
    shutil.copytree(source.parent / 'resource/pari/data', portable / 'resource/pari/data')
    assert not (portable / 'ecm_group_order_ui.exe').exists()
    assert not (portable / 'ecm_diagnostics_host.exe').exists()
    env = os.environ.copy()
    env['PATH'] = str(Path(os.environ['SystemRoot']) / 'System32')
    gp_only = out / 'gp-only'
    gp_only.mkdir()
    shutil.copy2(source, gp_only / exe.name)
    copy_tls_runtime(source.parent, gp_only)
    version = subprocess.run([gp_only / exe.name, '--version'], env=env, capture_output=True, timeout=10)
    assert version.returncode == 0 and b'ECM-ELF GUI v2' in version.stdout, version.stderr
    cases = [('small', '1009', '26', '996', '249'),
             ('user', '3436193553215096358758503', '1955774944',
              '3436193553215760556775100', '286349462767980046397925'),
             ('p192', '6277101735386680763835789423207666416083908700390324961279', '26',
              '6277101735386680763835789423165887359574653668381181441896', None)]
    results = []
    for name, prime, sigma, group, point in cases:
        request, response = out / (name + '.in.json'), out / (name + '.out.json')
        request.write_text(json.dumps(dict(factor=prime, sigma=sigma, profile=0, backend=2, gp='')), encoding='utf-8')
        run = subprocess.run([exe, '--group-order', request, response], cwd=out, env=env,
                             capture_output=True, timeout=12)
        (out / (name + '.log')).write_bytes(run.stdout + run.stderr)
        assert run.returncode == 0 and response.is_file(), (name, run.returncode, run.stderr)
        value = json.loads(response.read_text())
        assert value['status'] == 'complete' and value['native_engine'] == 'pari', value
        assert value['group_order'] == group and (point is None or value['point_order'] == point), value
        assert value['all_proven'] and value['point_minimality'], value
        results.append(name)
    # Isolate the embedded Elkies engine from both PARI runtimes and the CLI.
    local = out / '中文-elkies'
    local.mkdir()
    copy_tls_runtime(source.parent, local)
    shutil.copy2(source, local / exe.name)
    shutil.copy2(source.parent / 'gmp-10.dll', local)
    def elkies(name, prime, sigma, profile):
        request, response = out / (name + '.in.json'), out / (name + '.out.json')
        request.write_text(json.dumps(dict(factor=prime, sigma=sigma, profile=profile, backend=3, gp='')))
        subprocess.run([local / exe.name, '--group-order', request, response], cwd=out, env=env,
                       capture_output=True, check=True, timeout=30)
        v = json.loads(response.read_text())
        assert v['backend'] == v['native_engine'] == 'elkies' and not v['fallback'], v
        results.append(name)
        return v

    _, prime, sigma, group, point = cases[1]
    missing = elkies('missing-data', prime, sigma, 0)
    assert missing['status'] == 'resource_limit' and not missing['group_computed'] and 'sea0' in missing['reason']
    shutil.copytree(source.parent / 'resource/pari/data' / 'seadata', local / 'resource/pari/data' / 'seadata')
    v = elkies('elkies-user', prime, sigma, 0)
    assert v['status'] == 'complete' and v['group_computed'] and v['point_minimality'], v
    assert v['group_order'] == group and v['point_order'] == point and not v['all_proven'], v
    assert v['modulus_primality'] == 'probable', v
    # An unfinished decomposition must preserve the counted order and cofactor.
    fixture = Path(__file__).resolve().parents[2] / 'fixtures' / 'elkies_orders.json'
    for case in json.loads(fixture.read_text())['cases']:
        if case['bits'] not in (122, 256):
            continue
        v = elkies('elkies-' + str(case['bits']), case['prime'], case['sigma'], 1)
        assert v['group_computed'] and v['group_order'] == case['order'] and not v['all_proven'], v
        product = int(v['cofactor'])
        for f in v['group_factors']:
            product *= int(f['prime']) ** f['exponent']
        assert product == int(case['order']), v
        assert v['status'] in ('complete', 'partial', 'resource_limit'), v
        assert v['point_minimality'] == (v['status'] == 'complete'), v
    invalid = elkies('elkies-oversize', str(2**521-1), '26', 1)
    assert invalid['status'] == 'invalid_input' and not invalid['group_computed'], invalid
    (out / 'result.json').write_text(json.dumps(dict(passed=True, cases=results,
        gui_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(), helper_executables=False), indent=2) + '\n')
    print(json.dumps(dict(passed=True, cases=results, helper_executables=False)))


if __name__ == '__main__':
    main()
