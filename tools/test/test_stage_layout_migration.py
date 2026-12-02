"""Verify exact Stage1/Stage2 relocation and unchanged include dependency edges."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from instance_refactor import audit_bytes, handoff_record, is_retired, verify_handoff
from source_layout import BACKEND_LAYOUT, CURRENT_INCLUDE_ROOTS, backend_path, current_source, frozen_source

ROOT = Path(__file__).resolve().parents[2]
INCLUDE = re.compile(r'(?m)^(\s*#\s*include\s*["<])([^">\r\n]+)([">])')
TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*.*?\*/|//[^\n]*|\s+|.', re.S)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tokens(text):
    return ''.join(m[0] for m in TOKEN.finditer(text)
                   if not m[0].isspace() and not m[0].startswith(('//', '/*')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    handoff = verify_handoff()
    manifest = json.loads((ROOT/'docs/development/STAGE_LAYOUT_MIGRATION_MANIFEST.json').read_text(encoding='utf-8'))
    baseline = manifest['baseline']
    moves = {item['source']: item['target'] for item in manifest['files']}
    assert len(moves) == len(set(moves.values())) == len(manifest['files']) == 112
    frozen_paths = set(subprocess.check_output(
        ['git', 'ls-tree', '-r', '--name-only', baseline], cwd=ROOT, text=True).splitlines())

    def resolve(owner, name, quoted, roots, exists):
        candidates = ([Path(owner).parent/name] if quoted else []) + [Path(p)/name for p in roots]
        for candidate in candidates:
            key = os.path.normpath(candidate).replace('\\', '/')
            if exists(key):
                return key
        return None

    def exists_at_handoff(path):
        return (ROOT/backend_path(path)).is_file() or handoff_record(path) is not None

    def exists_now(path):
        return (ROOT/path).is_file()

    paths = dict(moves)
    paths.update({item['source']: item['target'] for item in manifest['include_consumers']})
    checked, edges = {}, []
    for old, new in paths.items():
        live = backend_path(new)
        historical = handoff_record(new) is not None
        audit_path = new if historical else live
        audit_roots = manifest['include_roots'] if historical else CURRENT_INCLUDE_ROOTS
        audit_exists = exists_at_handoff if historical else exists_now
        before_bytes = subprocess.check_output(['git', 'show', baseline+':'+old], cwd=ROOT)
        after_bytes = audit_bytes(new)
        assert before_bytes.startswith(b'\xef\xbb\xbf') == after_bytes.startswith(b'\xef\xbb\xbf'), ('BOM changed', old)
        before, after = (data.decode('utf-8-sig').replace('\r\n','\n') for data in (before_bytes,after_bytes))
        if new == 'src/main.cpp':
            # Authorized display configuration adds exactly one include and one
            # assignment; historical relocation rules still cover everything else.
            addition='#include "ecm/stage1/progress.h"\n'
            policy='    ecm_stage1_gpu_progress::set_average_seconds(cfg.progress_average_seconds);\n'
            assert after.count(addition)==1 and after.count(policy)==1
            after=after.replace(addition,'').replace(policy,'')
        if new in ('tools/test/edwards_gpu_stage1_probe.cpp','tools/test/stage1_host_wait_probe.cu'):
            # The public GPU API no longer exposes host curve arithmetic.
            # Diagnostic oracles now declare that existing dependency directly.
            addition='#include "ecm/curve/edwards.h"\n'
            assert after.count(addition)==1 and addition not in before
            after=after.replace(addition,'')
        original, current = list(INCLUDE.finditer(before)), list(INCLUDE.finditer(after))
        assert len(original) == len(current), ('include count changed', old)
        restored = after
        for a, b in reversed(list(zip(original, current))):
            assert a[1].strip() == b[1].strip() and a[3] == b[3], ('include directive changed', old)
            quoted = a[1].rstrip().endswith('"')
            source = resolve(old, a[2], quoted, manifest['include_roots'], frozen_paths.__contains__)
            target = resolve(audit_path, b[2], quoted, audit_roots, audit_exists)
            if source is not None:
                expected = moves.get(source, source)
                if not historical:
                    expected = backend_path(expected)
                assert target == expected, ('include edge changed', old, a[2], b[2], expected, target)
                edges.append({'source': old, 'target': audit_path, 'before': source, 'after': target})
            else:
                assert a[2] == b[2], ('unresolved external include changed', old, a[2], b[2])
            restored = restored[:b.start(2)] + a[2] + restored[b.end(2):]
        assert tokens(before) == tokens(restored), ('tokens changed beyond include paths', old)
        checked[audit_path] = {'source': old, 'before_sha256': digest(before_bytes),
                        'after_sha256': digest(after_bytes), 'token_sha256': digest(tokens(before).encode()),
                        'audit_owner': 'bb95b740 handoff' if historical else 'working tree'}
    for old, new in moves.items():
        assert not (ROOT/old).exists() and exists_at_handoff(new), ('move incomplete', old, new)
    for old in ('src/ecm/edwards_stage1', 'src/ecm/montgomery_stage1',
                'src/ecm/application/cpu_stage2', 'src/ecm/application/cuda_stage2'):
        assert not (ROOT/old).exists(), ('old directory remains', old)
    previous_layout = json.loads(subprocess.check_output(
        ['git', 'show', baseline+':tools/test/main_flow_layout.json'], cwd=ROOT))
    previous = {**previous_layout['moved'], **previous_layout.get('current_overrides', {})}
    affected_aliases = 0
    for alias, target in previous.items():
        expected = moves.get(target, target)
        entry = handoff_record(expected)
        if entry and entry['target']:
            expected = entry['target']
        assert current_source(alias) == ROOT/backend_path(expected), ('alias changed identity', alias, expected)
        if target in moves:
            assert current_source(alias).is_file() or is_retired(current_source(alias)), ('moved alias is unresolved', alias)
            affected_aliases += 1
    for old, new in moves.items():
        entry = handoff_record(new)
        expected = entry['target'] if entry and entry['target'] else new
        assert current_source(old) == ROOT/backend_path(expected), ('migration alias missing', old, new)
    # The OpenCL engine absorbed an entry TU in an earlier refactor. Reverse
    # lookup must retain the original implementation owner instead of choosing
    # between merged aliases. A newer frozen revision has the intermediate name.
    domain = json.loads((ROOT/'docs/development/ECM_DOMAIN_REFACTOR_MANIFEST.json').read_text(encoding='utf-8'))
    opencl_engine = 'src/ecm/stage1/montgomery/opencl/engine.cpp'
    cuda_runtime = 'src/ecm/stage1/edwards/cuda/runtime.cpp'
    reverse_checks = [
        (domain['baseline'], backend_path(opencl_engine),
         'src/ecm/backend/opencl/stage1/montgomery/engine.cpp'),
        (baseline, backend_path(cuda_runtime),
         'src/ecm/edwards_stage1/cuda/runtime.cpp'),
        (BACKEND_LAYOUT['baseline'], backend_path(opencl_engine), opencl_engine),
        (BACKEND_LAYOUT['baseline'], backend_path(cuda_runtime), cuda_runtime),
    ]
    for revision, current, original in reverse_checks:
        frozen = subprocess.check_output(['git', 'show', revision+':'+original], cwd=ROOT).decode('utf-8-sig')
        assert frozen_source(revision, current) == frozen, ('reverse frozen identity changed', revision, current)
    result = {'complete': True, 'baseline': baseline, 'moved_files': len(moves),
              'unchanged_computation_files': sum(v['audit_owner'] == 'working tree' for v in checked.values()),
              'prior_migration_verified_files': len(checked),
              'historical_handoff_files': sum(v['audit_owner'] != 'working tree' for v in checked.values()),
              'instance_handoff': handoff, 'include_edges': len(edges),
              'business_exceptions': 0, 'affected_historical_aliases': affected_aliases,
              'approved_display_policy_setup': ['src/main.cpp: progress_average_seconds'],
              'approved_explicit_probe_includes': ['tools/test/edwards_gpu_stage1_probe.cpp: ecm/curve/edwards.h',
                                                    'tools/test/stage1_host_wait_probe.cu: ecm/curve/edwards.h'],
              'frozen_reverse_identity_checks': len(reverse_checks),
              'sources': checked, 'edges': edges}
    (args.output/'result.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k not in ('sources', 'edges')}))


if __name__ == '__main__':
    main()
