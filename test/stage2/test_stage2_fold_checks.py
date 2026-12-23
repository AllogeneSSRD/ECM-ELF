"""Run one Stage2 fold or resident-check scenario with merged UTF-8 logs."""
import json
import re

from stage2_probe import prepare, probe_parser, run_logged, sha256, write_json


def fold_device(invoke, checks):
    def run(name, n, flags, b2=12000, fail=False):
        proc = invoke(name, n, flags, b2, fail=fail)
        if fail:
            assert proc.returncode != 0 and 'device fold GMP mismatch' in proc.stdout, (name, proc.stdout[-1500:])
            checks.append({'name': name, 'exit': proc.returncode, 'poison_rejected': True})
            return
        leaf = re.search(r'descent_values:.*hash=(\d+)', proc.stdout)
        tail = re.search(r'stage2: algorithm=tree_gpu_batched .*?hits=(\d+) bad_factors=0 factors=([^ ]*) hit_primes=([^ ]*)', proc.stdout)
        fd = re.search(r'real_batched_folddevice: (.*)', proc.stdout)
        fields = dict(re.findall(r'(\w+)=([^ ]+)', fd[1]))
        checks.append({'name': name, 'exit': 0, 'leaf_hash': leaf[1], 'tail': tail.groups(), 'folddevice': fields})
        return proc.stdout, checks[-1]
    for bits, n in [('65', 2**65 - 59), ('127', 2**127 - 1), ('129', 2**128 + 1)]:
        control, c = run('host_' + bits, n, {'NTT_FOLD_DEVICE': '0'})
        text, d = run('device_' + bits, n, {'NTT_FOLD_DEVICE': '1', 'NTT_FOLD_DEVICE_CHECK': '1', 'NTT_FOLD_DEVICE_TEST': '1'})
        assert 'fold_device_fixture: cases=30' in text
        assert d['leaf_hash'] == c['leaf_hash'] and d['tail'] == c['tail']
        assert d['folddevice']['enabled'] == '1' and int(d['folddevice']['checked_words']) > 0

    n = 2**128 + 1
    text, c = run('frozen_host', n, {'NTT_FOLD_DEVICE': '0'}, b2=1000000)
    text, d = run('frozen_device', n, {'NTT_FOLD_DEVICE': '1', 'NTT_FOLD_DEVICE_CHECK': '1'}, b2=1000000)
    assert d['leaf_hash'] == c['leaf_hash'] and d['tail'] == c['tail']
    assert 'factors=59649589127497217' in text
    for name, flags, reason in [
        ('budget', {'NTT_FOLD_DEVICE_MAX_MB': '0'}, 'budget'),
        ('allocation', {'NTT_FOLD_DEVICE_ALLOC_FAIL': '1'}, 'allocation_fixture'),
        ('copied_pack', {'NTT_S4_PACK_DIRECT': '0'}, 'backend'),
            ('trace', {'NTT_S4_CARRY_TRACE': '1'}, 'backend')]:
        _, c = run('fallback_control_' + name, n, dict(flags, NTT_FOLD_DEVICE='0'))
        _, d = run('fallback_device_' + name, n, dict(flags, NTT_FOLD_DEVICE='1'))
        assert d['leaf_hash'] == c['leaf_hash'] and d['tail'] == c['tail']
        assert d['folddevice']['enabled'] == '0' and d['folddevice']['fallback'] == reason
    for window in ['0', '1']:
        _, c = run('window_host_' + window, n, {'NTT_FOLD_DEVICE': '0', 'NTT_S4_OUTPUT_WINDOW': window})
        _, d = run('window_device_' + window, n, {'NTT_FOLD_DEVICE': '1', 'NTT_S4_OUTPUT_WINDOW': window})
        assert d['leaf_hash'] == c['leaf_hash'] and d['tail'] == c['tail']
    run('poison', n, {'NTT_FOLD_DEVICE': '1', 'NTT_FOLD_DEVICE_CHECK': '1', 'NTT_FOLD_DEVICE_TEST_BAD': '1'}, fail=True)


def root_fold(invoke, checks):
    def run(name, n, flags, b2=12000, d=210, fail=False):
        r = invoke(name, n, flags, b2, d, fail=fail)
        if fail:
            assert r.returncode != 0 and 'root-to-fold word mismatch' in r.stdout, (name, r.stdout[-2000:])
            checks.append({'name': name, 'poison_rejected': True, 'exit': r.returncode})
            return
        shape = re.search(r'real_batched_shape: P=(\d+) giant_points=(\d+) num_poly_g=(\d+)', r.stdout)
        leaf = re.search(r'descent_values:.*hash=(\d+)', r.stdout)[1]
        tail = re.search(r'stage2: algorithm=tree_gpu_batched .*?hits=(\d+) bad_factors=0 factors=([^ ]*) hit_primes=([^ ]*)', r.stdout).groups()
        line = re.search(r'real_batched_rootfold: (.*)', r.stdout)[1]
        root = dict(re.findall(r'(\w+)=([^ ]+)', line))
        fd = dict(re.findall(r'(\w+)=([^ ]+)', re.search(r'real_batched_folddevice: (.*)', r.stdout)[1]))
        complete = re.search(r'real_batched_groot: .*root_hash_complete=(\d+)', r.stdout)[1]
        row = {'name': name, 'exit': 0, 'leaf': leaf, 'tail': tail, 'root': root,
               'fold': fd, 'fnv_complete': complete, 'shape': list(map(int, shape.groups()))}
        checks.append(row)
        return row

    def pair(name, n, flags=None, b2=12000, d=210, direct=True):
        flags = flags or {}
        control = run(name + '_host', n, dict(flags, NTT_GROOT_TO_FOLD='0'), b2, d)
        candidate = run(name + '_device', n, dict(flags, NTT_GROOT_TO_FOLD='1',
                        NTT_GROOT_TO_FOLD_CHECK='1', NTT_FOLD_DEVICE_CHECK='1') if direct else
                        dict(flags, NTT_GROOT_TO_FOLD='1'), b2, d)
        assert candidate['leaf'] == control['leaf'] and candidate['tail'] == control['tail'], name
        for field in ['digest_words', 'digest_sum', 'digest_xor', 'digest_kind']:
            assert candidate['root'][field] == control['root'][field], (name, field)
        assert candidate['root']['requested'] == '1', name
        if direct:
            W = (n.bit_length() + 63) // 64
            _, I, G = candidate['shape']
            words = (I + G) * W
            assert int(candidate['root']['trees']) == G and int(candidate['root']['words']) == words, name
            assert int(candidate['root']['digest_words']) == words, name
            assert int(candidate['root']['checked_words']) == 2 * words, name
            assert int(candidate['root']['avoided_h2d_bytes']) == 8 * words, name
            assert int(candidate['root']['avoided_d2h_bytes']) == 8 * words, name
            assert candidate['fnv_complete'] == '0' and control['fnv_complete'] == '1', name
        else:
            assert candidate['root']['trees'] == '0' and candidate['fnv_complete'] == '1', name
        return candidate

    for bits, n in [(65, 2**65 - 59), (127, 2**127 - 1), (129, 2**128 + 1), (8192, 2**8192 - 1)]:
        pair('bits_' + str(bits), n)
    pair('single_leaf_roots', 2**128 + 1, b2=1100, d=6)
    factor = pair('frozen_factor', 2**128 + 1, b2=1000000)
    assert factor['tail'][1] == '59649589127497217'
    for name, flags in [('window_full', {'NTT_S4_OUTPUT_WINDOW': '0'}),
                        ('blocking', {'NTT_S4_ASYNC': '0'}),
                        ('host_leaf', {'NTT_DEVICE_GLEAF': '0'})]:
        pair(name, 2**128 + 1, flags)
    for name, flags, b2 in [('fold_off', {'NTT_FOLD_DEVICE': '0'}, 12000),
                            ('budget', {'NTT_FOLD_DEVICE_MAX_MB': '0'}, 12000),
                            ('host_groot', {'NTT_GROOT_DEVICE': '0'}, 12000),
                            ('full_tree', {'NTT_S4_GROOT_ONLY': '0'}, 12000),
                            ('copy_pack', {'NTT_S4_PACK_DIRECT': '0'}, 12000),
                            ('trace', {'NTT_S4_CARRY_TRACE': '1'}, 12000),
                            ('whole_readback', {'NTT_S4_FINAL_READBACK': '1'}, 12000),
                            ('single_G', {}, 2000)]:
        pair(name, 2**128 + 1, flags, b2=b2, direct=False)
    run('poison', 2**128 + 1, {'NTT_GROOT_TO_FOLD': '1', 'NTT_GROOT_TO_FOLD_CHECK': '1',
        'NTT_GROOT_TO_FOLD_TEST_BAD': '1'}, fail=True)


def resident_checks(invoke, checks):
    def run(name, n, oracle, carry, flags=None, fail=None, b2=12000):
        options = dict(NTT_S4_ORACLE_ASYNC=str(oracle), NTT_S4_CARRY_BATCH=str(carry))
        options.update(flags or {})
        r = invoke(name, n, options, b2, fail=fail)
        if fail:
            assert r.returncode != 0 and fail in r.stdout, (name, r.stdout[-2500:])
            checks.append(dict(name=name, exit=r.returncode, fault_rejected=fail))
            return

        def fields(prefix):
            return dict(re.findall(r'(\w+)=([^ ]+)', re.search('^' + prefix + ': (.*)', r.stdout, re.M)[1]))
        o, c, root, fd = [fields(x) for x in ['s4_oracle_stats', 'real_batched_carrydefer',
                                              'real_batched_rootfold', 'real_batched_folddevice']]
        assert int(o['async']) == oracle and o['selected'] == o['compared'], name
        assert int(o['pending']) == int(o['fallbacks']) == 0, name
        assert int(o['queued']) == (int(o['selected']) if oracle else 0), name
        assert int(c['batch_enabled']) == carry and c['chunks_deferred'] == c['checked_chunks'], name
        assert int(c['chunks_deferred']) > 0, name
        assert int(c['finishes']) < int(c['checked_chunks']) if carry else c['finishes'] == c['checked_chunks'], name
        if int(fd['enabled']):
            assert int(root['trees']) > 0 and root['words'] == root['digest_words'], name
            assert int(root['avoided_h2d_bytes']) == int(root['avoided_d2h_bytes']) == 8 * int(root['words']), name
            assert 'root_hash_complete=0' in r.stdout, name
        else:
            assert int(root['trees']) == int(root['digest_words']) == 0 and 'root_hash_complete=1' in r.stdout, name
        row = dict(name=name, exit=0, oracle=o, carry=c, root=root, fold=fd,
                   leaf=re.search(r'descent_values:.*hash=(\d+)', r.stdout)[1],
                   tail=re.search(r'stage2: algorithm=tree_gpu_batched .*?hits=(\d+) bad_factors=0 factors=([^ ]*) hit_primes=([^ ]*)', r.stdout).groups())
        checks.append(row)
        return row

    def compare(control, candidate):
        assert candidate['leaf'] == control['leaf'] and candidate['tail'] == control['tail'], candidate['name']
        for field in ['samples', 'selected', 'signature']:
            assert candidate['oracle'][field] == control['oracle'][field], (candidate['name'], field)
        for field in ['digest_words', 'digest_sum', 'digest_xor', 'words', 'trees']:
            assert candidate['root'][field] == control['root'][field], (candidate['name'], field)
        assert candidate['carry']['checked_chunks'] == control['carry']['checked_chunks'], candidate['name']

    for bits in [65, 127, 129, 8192]:
        n = 2**128 + 1 if bits == 129 else 2**bits - 1
        control = run(f'n{bits}_00', n, 0, 0)
        for oracle, carry in [(1, 0), (0, 1), (1, 1)]:
            compare(control, run(f'n{bits}_{oracle}{carry}', n, oracle, carry))
    for name, flags in [('ring1', {'NTT_S4_ORACLE_RING': '1'}),
                        ('ring8_window0', {'NTT_S4_ORACLE_RING': '8', 'NTT_S4_OUTPUT_WINDOW': '0'}),
                        ('blocking_output', {'NTT_S4_ASYNC': '0'}),
                        ('host_fold_fallback', {'NTT_FOLD_DEVICE_MAX_MB': '0'})]:
        compare(run(name + '_00', 2**128 + 1, 0, 0, flags), run(name + '_11', 2**128 + 1, 1, 1, flags))
    run('poison_oracle', 2**127 - 1, 1, 1,
        {'NTT_S4_SAMPLE': '1', 'NTT_S4_CHECK_EVERY': '1', 'NTT_S4_ORACLE_TEST_BAD': '1'},
        fail='device reduction disagrees with GMP')
    run('poison_carry', 2**127 - 1, 1, 1, {'NTT_S4_CARRY_TEST_BAD': '1'}, fail='deferred carry check')


def main():
    cases = {'fold_device': fold_device, 'root_fold': root_fold, 'resident_checks': resident_checks}
    args = probe_parser(__doc__, cases).parse_args()
    env = prepare(args)
    env.update(NTT_FOLD_FLAT='1', NTT_GROOT_DEVICE='1', NTT_DEVICE_GLEAF='1', NTT_GFINV_BATCH='1',
               NTT_GFINV_SEG_EXACT='1', NTT_GIANT_SEED_DEVICE='1', NTT_SMALL_PRIME_REUSE='1',
               NTT_SCALED_DESCENT='1', NTT_S4_OUTPUT_WINDOW='1', NTT_S4_CHUNK_OUTPUT='1',
               NTT_S4_MERSENNE='1', NTT_NO_PROGRESS='1', NTT_NAME_MAX='1', NTT_S4_SAMPLE='96',
               NTT_S4_CHECK_EVERY='8')
    counters = ['gmp_selftest_bad', 'gmp_check_bad', 'bad_factors']
    if args.case != 'fold_device':
        env['NTT_FOLD_DEVICE'] = '1'
    if args.case == 'resident_checks':
        env.update(NTT_GROOT_TO_FOLD='1', NTT_S4_CHUNK_MAX='2')
        counters.append('slot_canonical_bad')

    def invoke(name, n, flags, b2, d=210, *, fail):
        command = [args.exe, '--real', '--n', n, '--sigma', '26', '--b1', '1000',
                   '--b2', b2, '--d', d, '--device', args.device]
        proc = run_logged(command, args.output / (name + '.log'), timeout=None,
                          env=env | flags, merge=True, encoding='utf-8', errors='replace')
        if not fail:
            assert proc.returncode == 0, (name, proc.stdout[-3000:])
            for key in counters:
                assert all(int(v) == 0 for v in re.findall(key + r'=(\d+)', proc.stdout)), (name, key)
        return proc

    checks = []
    cases[args.case](invoke, checks)
    summary = dict(exe=str(args.exe), sha256=sha256(args.exe), device=args.device,
                   checks=checks, passed=len(checks), failed=0)
    write_json(args.output / 'summary.json', summary)
    result = dict(passed=len(checks), failed=0)
    if args.case != 'resident_checks':
        result['sha256'] = summary['sha256']
    print(json.dumps(result))


if __name__ == '__main__':
    main()
