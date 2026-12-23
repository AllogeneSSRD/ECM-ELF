"""Check the fold_flat or gfinv_batch fixture, including its expected failure."""
import re

from stage2_probe import DEFAULT_EXE, checked_hex, first_fields, prepare, probe_parser, report, run_hex


def fold_flat(probe, rows):
    def run(name, n, b1=20, b2=1000, d=210, **settings):
        text, log = probe(name, n, b1, b2, d, settings)
        stat = first_fields(text, log)
        fold = stat('real_batched_foldflat')
        enabled = '1' if settings.get('NTT_FOLD_FLAT') == '1' and settings.get('NTT_S4_OFF') != '1' else '0'
        assert fold['enabled'] == enabled
        shape = stat('real_batched_shape')
        if enabled == '1':
            assert fold['folds'] == shape['loops']
            assert int(fold['muls']) >= int(fold['folds'])
            if int(shape['loops']):
                assert int(fold['sub_coeffs']) > 0 and int(fold['peak_bytes']) > 0
                assert stat('scaled_descent')['root_inverse_reused'] == '1'
        if settings.get('NTT_FOLD_FLAT_TEST') == '1':
            assert stat('fold_flat_fixture')['cases'] == '30'
            assert stat('fold_flat_fixture')['bad'] == '0'
            assert re.search(r'stage2_full_wall:.*clean=0', text)
        root, leaf, proj = (stat(x) for x in ('real_batched_groot', 'descent_values', 'real_batched_projective'))
        trace = stat('real_batched_carrytrace')
        stage = re.search(r'stage2:.*hits=(\d+) bad_factors=0 factors=(\S*) hit_primes=(\S*)', text)
        assert stage, (name, str(log))
        row = dict(case=name, log=str(log), fold=fold, projective=proj, root_hash=root['root_hash'],
                   root_words=root['root_words'], leaf_hash=leaf['hash'], leaves=leaf['leaves'],
                   words=leaf['words'], trace_words=trace['words'], trace_hash=trace['signature'],
                   hits=stage[1], factors=stage[2], hit_primes=stage[3])
        rows.append(row)
        print('PASS', name, flush=True)
        return row

    for label, n in (('composite', 15), ('129', (1 << 128) + 1), ('4423', (1 << 4423) - 1)):
        run('fixture_' + label, n, b1=2 if n == 15 else 20,
            NTT_FOLD_FLAT='1', NTT_FOLD_FLAT_TEST='1')

    for name, n, b1, b2, d, chain in (
        ('composite', 15, 2, 1000, 210, '0'),
        ('mixed', 35, 2, 1000, 210, '999999999'),
        ('frozen', (1 << 128) + 1, 1000, 1000000, 210, '999999999'),
        ('tail', (1 << 128) + 1, 1000, 400000, 2310, '0'),
        ('choose12', (1 << 4423) - 1, 20, 114000, 210, '0'),
            ('long', (1 << 5261) - 1, 20, 114000, 210, '0')):
        pair = [run(name + '_' + flat, n, b1, b2, d, NTT_FOLD_FLAT=flat,
                    NTT_GIANT_CHAIN_MIN=chain, NTT_S4_CARRY_TRACE='1',
                    NTT_GROOT_DEVICE_CHECK='1', NTT_STAGE1_EXTRA='12' if name == 'choose12' else '1')
                for flat in ('0', '1')]
        for k in ('root_hash', 'root_words', 'leaf_hash', 'leaves', 'words',
                  'trace_words', 'trace_hash', 'hits', 'factors', 'hit_primes', 'projective'):
            assert pair[0][k] == pair[1][k], (name, k, pair[0][k], pair[1][k])
        if name == 'frozen':
            assert pair[1]['factors'] == '59649589127497217'
            assert pair[1]['hit_primes'] == '114713'
            assert pair[1]['leaf_hash'] == '7706779146789021619'
        if name in ('composite', 'mixed'):
            assert int(pair[1]['projective']['affine_fallback_points']) > 0

    pair = [run('s4_off_' + flat, (1 << 128) + 1, 1000, 114000, 210, NTT_FOLD_FLAT=flat,
                NTT_S4_OFF='1', NTT_SCALED_DESCENT='0', NTT_GROOT_DEVICE='0') for flat in ('0', '1')]
    for k in ('root_hash', 'root_words', 'leaf_hash', 'leaves', 'words', 'hits', 'factors', 'hit_primes'):
        assert pair[0][k] == pair[1][k], ('s4_off', k)


def gfinv_batch(probe, rows):
    def run(name, n, b1=20, b2=1000, d=210, **settings):
        text, log = probe(name, n, b1, b2, d, settings)
        stat = first_fields(text, log)
        inverse = stat('real_batched_gfinv')
        assert inverse['enabled'] == settings.get('NTT_GFINV_BATCH', '0')
        if settings.get('NTT_GFINV_BATCH_TEST') == '1':
            f = stat('gfinv_fixture')
            assert f['cases'] == '90' and f['bad'] == '0'
            assert all(int(f[k]) > 0 for k in ('checks', 'nonunits', 'group_failures', 'cache_hits'))
            assert re.search(r'stage2_full_wall:.*clean=0', text)
        if inverse['enabled'] == '1' and int(inverse['requests']):
            assert int(inverse['groups']) > 0 and int(inverse['segments']) > 0
            assert int(inverse['good']) + int(inverse['nonunits']) == int(inverse['segments'])
            assert int(inverse['group_attempts']) + int(inverse['individual_attempts']) <= int(inverse['segments']) + int(inverse['groups'])
        root = stat('real_batched_groot')
        leaf = stat('descent_values')
        proj = stat('real_batched_projective')
        trace = stat('real_batched_carrytrace')
        stage = re.search(r'stage2:.*hits=(\d+) bad_factors=0 factors=(\S*) hit_primes=(\S*)', text)
        assert stage
        row = dict(case=name, log=str(log), inverse=inverse, projective=proj, root_hash=root['root_hash'],
                   leaf_hash=leaf['hash'], leaves=leaf['leaves'], words=leaf['words'], root_words=root['root_words'],
                   trace_words=trace['words'], trace_hash=trace['signature'], hits=stage[1], factors=stage[2], hit_primes=stage[3])
        rows.append(row)
        print('PASS', name, flush=True)
        return row

    for bits, n in ((64, (1 << 64) - 59), (129, (1 << 128) + 1), (5261, (1 << 5261) - 1)):
        run(f'fixture_{bits}', n, NTT_GFINV_BATCH='1', NTT_GFINV_BATCH_TEST='1')

    for name, n, b1, b2, d, chain in (
        ('composite', 15, 2, 1000, 210, '0'), ('mixed', 35, 2, 1000, 210, '999999999'),
        ('frozen', (1 << 128) + 1, 1000, 1000000, 210, '0'),
        ('tail', (1 << 128) + 1, 1000, 400000, 2310, '0'),
        ('ladder', (1 << 128) + 1, 20, 114000, 210, '999999999'),
            ('long', (1 << 5261) - 1, 20, 114000, 210, '0')):
        pair = []
        for batch in ('0', '1'):
            pair.append(run(name + '_' + batch, n, b1, b2, d, NTT_GFINV_BATCH=batch, NTT_GIANT_CHAIN_MIN=chain,
                            NTT_S4_CARRY_TRACE='1', NTT_GROOT_DEVICE_CHECK='1'))
        for k in ('root_hash', 'root_words', 'leaf_hash', 'leaves', 'words', 'trace_words', 'trace_hash', 'hits', 'factors', 'hit_primes', 'projective'):
            assert pair[0][k] == pair[1][k], (name, k, pair[0][k], pair[1][k])
        assert pair[0]['inverse']['requests'] == pair[1]['inverse']['requests']
        if name == 'frozen':
            assert pair[1]['factors'] == '59649589127497217' and pair[1]['hit_primes'] == '114713'
        if name in ('composite', 'mixed'):
            assert int(pair[1]['inverse']['nonunits']) > 0 and int(pair[1]['projective']['affine_fallback_points']) > 0


def main():
    cases = {'fold_flat': fold_flat, 'gfinv_batch': gfinv_batch}
    args = probe_parser(__doc__, cases, default_exe=DEFAULT_EXE).parse_args()
    env = prepare(args)
    env.update(NTT_S4_OLDTAIL='0', NTT_S4_PACK_DIRECT='1', NTT_S4_FLAT_DIRECT='1',
               NTT_S4_GROOT_ONLY='1', NTT_GROOT_DEVICE='1', NTT_GROOT_LEAF_STAGING='1',
               NTT_GROOT_COMPACT_RAW='1', NTT_SCALED_DESCENT='1', NTT_S4_OUTPUT_WINDOW='1',
               NTT_S4_CHUNK_OUTPUT='1', NTT_S4_CARRY_BATCH='0', NTT_S4_SAMPLE='96',
               NTT_S4_CHECK_EVERY='8', NTT_S4_ORACLE_ASYNC='1', NTT_NO_PROGRESS='1', NTT_NAME_MAX='1')

    if args.case == 'fold_flat':
        env['NTT_GFINV_BATCH'] = '1'
        fault = dict(NTT_FOLD_FLAT='1', NTT_FOLD_FLAT_TEST='1', NTT_FOLD_FLAT_TEST_BAD='1')
        reason = 'flat fold GMP mismatch'
    else:
        fault = dict(NTT_GFINV_BATCH='1', NTT_GFINV_BATCH_TEST='1', NTT_GFINV_BATCH_TEST_BAD='1')
        reason = 'segment inverse GMP mismatch'

    def probe(name, n, b1, b2, d, settings):
        return checked_hex(args, env | settings, name, n, b1, b2, d, timeout=240, canonical=True)

    rows = []
    cases[args.case](probe, rows)
    code, text, log = run_hex(args, env | fault, 'fixture_fault', 0xffffffffffffffc5, timeout=240)
    assert code != 0 and reason in text, (args.case, log)
    rows.append(dict(case='fixture_fault', fault_caught=True))
    print('PASS fixture_fault', flush=True)
    report(args, rows)


if __name__ == '__main__':
    main()
