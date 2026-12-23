"""Run one NTT probe and keep its normal and negative case logs together."""

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'test/support'))
from stage_cli import clean_env, fresh_dir, run_logged, sha256, write_json


def coop_outer(a, run):
    checks = {}
    resources = []
    for name, poison, code in (('gmp', '0', 0), ('fault', '1', 3)):
        r, text = run(name, timeout=240, extra={'NTT_FUSE_COOP_BAD': poison})
        checks[name + '_exit'] = r.returncode == code
        if name == 'gmp':
            checks['short_reduce_configured'] = (
                f'ntt_gl_reduce_mode: device={a.device} short={a.short_reduce}' in text
            )
            checks['GMP_DFT_DIT_all_widths_cache_eviction'] = bool(
                re.search(r'ntt_fuse_coop_check: cases=96 words=27131904 bad=0', text)
            )
            checks['same_arena_mode_switch'] = bool(
                re.search(r'ntt_fuse_coop_switch_check: calls=4 words=3145728 bad=0', text)
            )
            checks['leak_and_completion'] = f'ntt_coop_probe: device={a.device} bad=0' in text
            resources = [
                dict(re.findall(r'(\w+)=(\d+)', line)) for line in re.findall(r'ntt_coop_resources: (.*)', text)
            ]
            checks['all_kernel_resources'] = len(resources) == 8
            checks['no_local_spill'] = len(resources) == 8 and all(
                r['local'] == '0' and int(r['max_blocks']) > 0 for r in resources
            )
        else:
            checks['fault_compared'] = bool(re.search(r'ntt_fuse_coop_check: .*bad=[1-9]', text))
    r, text = run('policy', '--policy', timeout=30)
    checks['shape_policy_exit'] = r.returncode == 0
    checks['shape_policy_boundaries_overrides'] = bool(
        re.search(r'ntt_shape_policy_check: calls=88 supported=[01] bad=0', text)
    )
    r, text = run('gl_selftest', '--gl-selftest', timeout=60)
    checks['gl_selftest_exit'] = r.returncode == 0
    checks['gl_selftest_selected_mode'] = (
        f'ntt_gl_reduce_mode: device={a.device} short={a.short_reduce}' in text and '200000 device cases' in text
    )
    return dict(checks=checks, resources=resources)


def small_roots(a, run):
    checks, groups, resources = {}, [], []
    for mode, code in [('--check', 0), ('--fault', 3)]:
        r, text = run(mode[2:], mode)
        checks[mode + '_exit'] = r.returncode == code
        checks[mode + '_no_live'] = bool(re.search(r'small_root_memory: requested_peak_bytes=\d+ live_bytes=0', text))
        checks[mode + '_configured'] = f'ntt_gl_reduce_mode: device={a.device} short={a.short_reduce}' in text
        rows = [dict(re.findall(r'(\w+)=([^\s]+)', line)) for line in re.findall(r'small_root_check: (.*)', text)]
        if mode == '--check':
            groups = rows
            expected = {(str(m), g): (1, 98544) for m in (1, 2, 3) for g in ('primitive',)}
            expected[('1', 'fallback')] = (1, 2048)
            expected[('3', 'reduce128')] = (1, 100064)
            for m in (0, 1, 2, 3):
                for g in ('forward', 'inverse', 'roundtrip', 'readonly', 'guard'):
                    expected[(str(m), g)] = (160, 5440 if g == 'guard' else 705856)
            checks['groups_complete'] = len(rows) == len(expected) and len(
                {(r['method'], r['group']) for r in rows}
            ) == len(expected)
            for (method, group), (cases, words) in expected.items():
                found = [r for r in rows if (r['method'], r['group']) == (method, group)]
                checks[f'{method}_{group}'] = (
                    len(found) == 1
                    and found[0]['cases'] == str(cases)
                    and found[0]['words'] == str(words)
                    and found[0]['bad'] == '0'
                )
            checks['all_gates_zero'] = (
                'small_root_primitive_gate: fault=0 bad=0' in text and 'small_root_tile_gate: bad=0' in text
            )
            resources = [
                dict(re.findall(r'(\w+)=([^\s]+)', line)) for line in re.findall(r'small_root_resources: (.*)', text)
            ]
            checks['resources_complete'] = len(resources) == 8 and {
                (r['method'], r['inverse']) for r in resources
            } == {(str(m), str(i)) for m in range(4) for i in range(2)}
            checks['no_local_spill'] = len(resources) == 8 and all(
                r['local'] == '0' and int(r['max_blocks']) > 0 for r in resources
            )
        else:
            checks['fault_rejected'] = 'small_root_primitive_gate: fault=1 bad=1' in text
    return dict(checks=checks, groups=groups, resources=resources)


def tensor_goldilocks(a, run):
    checks, groups, resources, tile_resources = {}, {}, [], []
    for mode, code in [('--check', 0), ('--fault', 3), ('--tile-check', 0), ('--tile-fault', 3)]:
        r, text = run(mode[2:], mode)
        checks[mode + '_exit'] = r.returncode == code
        checks[mode + '_no_live_allocation'] = bool(
            re.search(r'tc_gold_memory: requested_peak_bytes=\d+ live_bytes=0', text)
        )
        checks[mode + '_immutable_exe'] = sha256(a.exe) == a.identity
        if mode == '--check':
            for row in re.findall(r'tc_gold_check: (.*)', text):
                item = dict(re.findall(r'(\w+)=([^\s]+)', row))
                groups[item['group']] = item
            expected = {
                'matrix_tc': (256, 204800),
                'matrix_cuda': (128, 102400),
                'transform_tc': (512, 409600),
                'transform_cuda': (512, 409600),
                'roundtrip_tc': (256, 204800),
                'roundtrip_cuda': (256, 204800),
            }
            for name, (cases, words) in expected.items():
                row = groups.get(name, {})
                checks[name + '_gmp'] = (
                    row.get('cases') == str(cases) and row.get('words') == str(words) and row.get('bad') == '0'
                )
            checks['132bit_carry_checked'] = all(
                groups.get(k, {}).get('top_words') == str(n) and int(groups.get(k, {}).get('nonzero_tops', '0')) > 0
                for k, n in [('matrix_tc', 204800), ('transform_tc', 409600)]
            )
            for row in re.findall(r'tc_gold_resources: (.*)', text):
                resources.append(dict(re.findall(r'(\w+)=([^\s]+)', row)))
            checks['resources_complete'] = (
                len(resources) == 16 and len({(r['kernel'], r['threads']) for r in resources}) == 16
            )
            checks['no_local_spill'] = len(resources) == 16 and all(
                r['local'] == '0' and int(r['max_blocks']) > 0 for r in resources
            )
            checks['all_math_zero'] = bool(re.search(r'tc_gold_gate: fault=0 injected=0 bad=0', text))
        elif mode == '--fault':
            checks['fault_compared_and_rejected'] = bool(
                re.search(r'tc_gold_check: group=matrix_tc .*bad=1\b', text)
            ) and bool(re.search(r'tc_gold_gate: fault=1 injected=1 bad=1', text))
        elif mode == '--tile-check':
            for row in re.findall(r'tc_gold_check: (.*)', text):
                item = dict(re.findall(r'(\w+)=([^\s]+)', row))
                groups[item['group']] = item
            expected = {
                'tile_forward_tc': (384, 2102016),
                'tile_inverse_tc': (384, 2102016),
                'tile_roundtrip_tc': (384, 2102016),
                'tile_forward_cuda': (128, 700672),
                'tile_inverse_cuda': (128, 700672),
                'tile_roundtrip_cuda': (128, 700672),
                'tile_B_readonly': (512, 2802688),
                'tile_stride_guards': (512, 17408),
            }
            for name, (cases, words) in expected.items():
                row = groups.get(name, {})
                checks[name + '_gmp'] = (
                    row.get('cases') == str(cases) and row.get('words') == str(words) and row.get('bad') == '0'
                )
            for row in re.findall(r'tc_gold_tile_resources: (.*)', text):
                tile_resources.append(dict(re.findall(r'(\w+)=([^\s]+)', row)))
            checks['tile_resources_complete'] = (
                len(tile_resources) == 8 and len({(r['kernel'], r['threads']) for r in tile_resources}) == 8
            )
            checks['tile_no_local_spill'] = len(tile_resources) == 8 and all(
                r['local'] == '0' and int(r['max_blocks']) > 0 for r in tile_resources
            )
            checks['all_tile_math_zero'] = bool(re.search(r'tc_gold_tile_gate: fault=0 injected=0 bad=0', text))
        else:
            checks['tile_fault_compared_and_rejected'] = bool(
                re.search(r'tc_gold_check: group=tile_forward_tc .*bad=1\b', text)
            ) and bool(re.search(r'tc_gold_tile_gate: fault=1 injected=1 bad=1', text))
    return dict(checks=checks, groups=groups, resources=resources, tile_resources=tile_resources)


CASES = {'coop-outer': coop_outer, 'small-roots': small_roots, 'tensor-goldilocks': tensor_goldilocks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', type=int, default=1)
    parser.add_argument('--short-reduce', type=int, choices=(0, 1))
    a = parser.parse_args()
    if not __debug__:
        parser.error('These checks require Python assertions')
    if a.case == 'tensor-goldilocks' and a.short_reduce is not None:
        parser.error('--short-reduce applies only to coop-outer and small-roots')
    out = fresh_dir(a.output, allow_empty=True)
    a.exe = a.exe.resolve()
    a.identity = sha256(a.exe)
    env = clean_env('NTT_')
    result = dict(exe=str(a.exe), sha256=a.identity, device=a.device)
    if a.case != 'tensor-goldilocks':
        a.short_reduce = a.short_reduce or 0
        env['NTT_GL_SHORT_REDUCE'] = str(a.short_reduce)
        result['short_reduce'] = a.short_reduce
    if a.case != 'coop-outer':
        result['manifest'] = json.loads((a.exe.parent / 'manifest.json').read_text(encoding='utf-8-sig'))
        result['script_sha256'] = sha256(__file__)

    def verify():
        assert sha256(a.exe) == a.identity, a.exe
        if 'manifest' in result:
            manifest = result['manifest']
            assert a.identity == manifest['sha256'].lower()
            for name, expected in manifest['sources'].items():
                assert sha256(ROOT / name) == expected.lower(), name

    def run(name, *args, timeout=180, extra=None):
        verify()
        proc = run_logged(
            [a.exe, a.device, *args],
            out / (name + '.log'),
            env=env | (extra or {}),
            merge=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=timeout,
        )
        verify()
        return proc, proc.stdout

    result.update(CASES[a.case](a, run))
    result['passed'] = sum(result['checks'].values())
    result['failed'] = sum(not value for value in result['checks'].values())
    write_json(out / 'summary.json', result)
    print(json.dumps(result, indent=2))
    return int(result['failed'] != 0)


if __name__ == '__main__':
    raise SystemExit(main())
