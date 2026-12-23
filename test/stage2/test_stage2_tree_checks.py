"""Check tree-device or scaled GPU behavior using the selected binary."""
from datetime import datetime
import re

from stage2_probe import DEFAULT_EXE, ROOT, checked_hex, first_fields, prepare, probe_parser, report, run_hex


def groot_device(args, base, rows):
    base.update(NTT_S4_CARRY_BATCH='0', NTT_GROOT_LEAF_STAGING='1', NTT_GROOT_COMPACT_RAW='1',
                NTT_GROOT_LEAF_CHUNK='0', NTT_SCALED_DESCENT='1')

    def run(name, n, b1=20, b2=1000, d=210, **settings):
        text, log = checked_hex(args, base | settings, name, n, b1, b2, d, timeout=240, canonical=True)
        stat = first_fields(text, log)
        device = {k: int(v) for k, v in stat('real_batched_gdevice').items()}
        memory = {k: int(v) for k, v in stat('real_batched_gmemory').items()}
        assert len(memory) == 11
        assert memory['pinned_words'] + memory['pageable_words'] == device['leaf_words']
        assert memory['compact_raw'] == int(settings.get('NTT_GROOT_COMPACT_RAW', '1'))
        assert memory['leaf_staging'] == int(settings.get('NTT_GROOT_LEAF_STAGING', '1'))
        carry = {k: int(v) for k, v in stat('real_batched_carrydefer').items()} if settings.get('NTT_S4_OFF') != '1' else {}
        if carry:
            assert carry['batch_enabled'] == int(settings.get('NTT_S4_CARRY_BATCH', '0'))
            assert carry['chunks_deferred'] == carry['checked_chunks']
            if carry['chunks_deferred']:
                assert 0 < carry['finishes'] <= carry['checked_chunks']
                if carry['batch_enabled'] == 0:
                    assert carry['finishes'] == carry['checked_chunks'] and carry['max_group'] == 1
        root = stat('real_batched_groot')
        leaf = stat('descent_values')
        stage = re.search(r'stage2:.*hits=(\d+) bad_factors=0 factors=(\S*) hit_primes=(\S*)', text)
        assert stage, (name, str(log))
        eligible = settings.get('NTT_GROOT_DEVICE') == '1' and not any(
            settings.get(k) == v for k, v in (('NTT_S4_HOSTPACK', '1'), ('NTT_S4_PACK_DIRECT', '0'),
                                              ('NTT_S4_FINAL_READBACK', '1'), ('NTT_S4_GROOT_ONLY', '0'), ('NTT_S4_OFF', '1')))
        if eligible:
            assert device['trees'] > 0 and device['fallbacks'] == 0 and device['raw_peak_bytes'] > 0
            assert memory['rawA_peak_bytes'] + memory['rawB_peak_bytes'] == device['raw_peak_bytes']
            assert memory['rawA_peak_bytes'] >= memory['rawB_peak_bytes']
            if memory['leaf_staging'] and settings.get('NTT_S4_ASYNC') != '0':
                assert memory['pinned_trees'] > 0 and memory['pinned_words'] > 0
                if settings.get('NTT_GROOT_LEAF_CHUNK') == '3':
                    assert memory['pinned_slices'] > memory['pinned_trees']
            elif not memory['leaf_staging']:
                assert memory['pinned_trees'] == 0 and memory['legacy_trees'] > 0
            else:
                assert memory['leaf_fallbacks'] > 0 and memory['pinned_trees'] == 0
            assert device['pairs'] > 0 and device['metadata_words'] == 3 * device['pairs']
            if settings.get('NTT_S4_CARRY_TRACE') == '1':
                assert device['trace_words'] > 0
            else:
                assert device['resident_words'] > 0 and device['trace_words'] == 0
        elif settings.get('NTT_GROOT_DEVICE') == '1':
            assert device['trees'] == 0 and device['fallbacks'] > 0 and device['resident_words'] == 0
        if settings.get('NTT_GROOT_DEVICE_TEST') == '1':
            fixture = stat('gdevice_fixture')
            w = (n.bit_length() + 63) // 64
            assert int(fixture['cases']) == 48 and int(fixture['words']) == 3420 * w and fixture['bad'] == '0'
            assert int(fixture['checked_nodes']) == (9036 if eligible else 0)
            assert int(fixture['checked_words']) == (41272 * w if eligible else 0)
            assert re.search(r'stage2_full_wall:.*clean=0', text)
        if settings.get('NTT_S4_OFF') != '1':
            window = stat('real_batched_outputwindow')
            final = stat('real_batched_finalreadback')
            assert int(window['d2h_words']) + device['resident_words'] == int(final['copied_words']) + int(final['avoided_words'])
            trace = stat('real_batched_carrytrace')
        else:
            trace = dict(words='0', signature='unavailable_s4_off')
        row = dict(case=name, log=str(log), n_hex=format(n, 'x'), settings=settings, device=device, memory=memory, carry=carry,
                   root_words=root['root_words'], root_hash=root['root_hash'], leaves=leaf['leaves'], leaf_words=leaf['words'],
                   leaf_hash=leaf['hash'], hits=stage[1], factors=stage[2], hit_primes=stage[3],
                   trace_words=trace['words'], trace_hash=trace['signature'])
        rows.append(row)
        print('PASS', name, flush=True)
        return row

    if not args.carry_only:
        for bits, n in ((4, 15), (6, 35), (64, (1 << 64) - 59), (129, (1 << 128) + 1), (521, (1 << 521) - 1), (5261, (1 << 5261) - 1)):
            for window in ('0', '1'):
                run(f'fixture_{bits}_{window}', n, b1=2 if n < 64 else 20, NTT_GROOT_DEVICE='1',
                    NTT_GROOT_DEVICE_TEST='1', NTT_GROOT_DEVICE_CHECK='1', NTT_S4_OUTPUT_WINDOW=window)
        for bits, n in ((129, (1 << 128) + 1), (5261, (1 << 5261) - 1)):
            for mode in ('blocking', 'refused', 'trace'):
                run(f'fixture_{bits}_{mode}', n, NTT_GROOT_DEVICE='1', NTT_GROOT_DEVICE_TEST='1', NTT_GROOT_DEVICE_CHECK='1',
                    NTT_S4_OUTPUT_WINDOW='1', NTT_S4_ASYNC='0' if mode == 'blocking' else '1',
                    NTT_ARENA_CAP_KB='1' if mode == 'refused' else '', NTT_S4_CARRY_TRACE='1' if mode == 'trace' else '0')
        for mode, setting in (('host', dict(NTT_S4_HOSTPACK='1')), ('copied', dict(NTT_S4_PACK_DIRECT='0')),
                              ('readback', dict(NTT_S4_FINAL_READBACK='1')), ('full_tree', dict(NTT_S4_GROOT_ONLY='0')),
                              ('cpu', dict(NTT_S4_OFF='1', NTT_SCALED_DESCENT='0'))):
            run('fallback_' + mode, (1 << 128) + 1, NTT_GROOT_DEVICE='1', NTT_GROOT_DEVICE_TEST='0' if mode == 'full_tree' else '1',
                NTT_GROOT_DEVICE_CHECK='1', NTT_S4_OUTPUT_WINDOW='1', **setting)

        for name, n, b1, b2, d in (
            ('short', (1 << 64) - 59, 20, 1000, 210), ('single_tail', (1 << 128) + 1, 1000, 400000, 2310),
            ('frozen', (1 << 128) + 1, 1000, 1000000, 210), ('sharp', (1 << 128) + 1, 1000, 114000, 210),
                ('multi', (1 << 521) - 1, 1000, 1000000, 2310), ('long', (1 << 5261) - 1, 20, 114000, 210)):
            for window in ('0', '1'):
                a = run(f'{name}_{window}_host', n, b1, b2, d, NTT_GROOT_DEVICE='0', NTT_S4_OUTPUT_WINDOW=window, NTT_S4_CARRY_TRACE='1')
                b = run(f'{name}_{window}_device', n, b1, b2, d, NTT_GROOT_DEVICE='1', NTT_GROOT_DEVICE_CHECK='1',
                        NTT_S4_OUTPUT_WINDOW=window, NTT_S4_CARRY_TRACE='1')
                for k in ('root_words', 'root_hash', 'leaves', 'leaf_words', 'leaf_hash', 'hits', 'factors', 'hit_primes', 'trace_words', 'trace_hash'):
                    assert a[k] == b[k], (name, window, k, a[k], b[k])

        # Independently toggle both memory changes. Chunk=3 forces alternating pinned slots and
        # reuse while uploads are outstanding; n=1 also exercises the no-multiply endpoint fence.
        for bits, n in ((129, (1 << 128) + 1), (5261, (1 << 5261) - 1)):
            variants = []
            for compact in ('0', '1'):
                for staging in ('0', '1'):
                    variants.append(run(f'memory_fixture_{bits}_{compact}_{staging}', n, NTT_GROOT_DEVICE='1',
                                        NTT_GROOT_DEVICE_TEST='1', NTT_GROOT_DEVICE_CHECK='1', NTT_S4_OUTPUT_WINDOW='1',
                                        NTT_GROOT_COMPACT_RAW=compact, NTT_GROOT_LEAF_STAGING=staging, NTT_GROOT_LEAF_CHUNK='3'))
            for r in variants[1:]:
                for k in ('root_words', 'root_hash', 'leaf_words', 'leaf_hash', 'hits', 'factors', 'hit_primes'):
                    assert r[k] == variants[0][k], (bits, k)
            assert variants[2]['device']['raw_peak_bytes'] < variants[0]['device']['raw_peak_bytes']

        for bits, n, b1, b2 in ((129, (1 << 128) + 1, 1000, 1000000), (5261, (1 << 5261) - 1, 20, 114000)):
            variants = []
            for compact in ('0', '1'):
                variants.append(run(f'memory_real_{bits}_{compact}', n, b1, b2, 210, NTT_GROOT_DEVICE='1',
                                    NTT_GROOT_DEVICE_CHECK='1', NTT_S4_OUTPUT_WINDOW='1', NTT_S4_CARRY_TRACE='1',
                                    NTT_GROOT_COMPACT_RAW=compact, NTT_GROOT_LEAF_STAGING=compact, NTT_GROOT_LEAF_CHUNK='3'))
            for k in ('root_words', 'root_hash', 'leaf_words', 'leaf_hash', 'hits', 'factors', 'hit_primes', 'trace_words', 'trace_hash'):
                assert variants[0][k] == variants[1][k], (bits, k)

    # Resident coefficients, metadata and pinned leaf staging must survive accumulated chunks.
    for bits, n in ((129, (1 << 128) + 1), (5261, (1 << 5261) - 1)):
        for mode in ('normal', 'blocking', 'refused'):
            variants = []
            for batch in ('0', '1'):
                r = run(f'carry_fixture_{bits}_{mode}_{batch}', n, NTT_GROOT_DEVICE='1',
                        NTT_GROOT_DEVICE_TEST='1', NTT_GROOT_DEVICE_CHECK='1', NTT_S4_OUTPUT_WINDOW='1',
                        NTT_GROOT_LEAF_CHUNK='3', NTT_S4_CARRY_BATCH=batch,
                        NTT_S4_ASYNC='0' if mode == 'blocking' else '1', NTT_ARENA_CAP_KB='1' if mode == 'refused' else '')
                variants.append(r)
                if batch == '1' and mode != 'refused':
                    assert r['carry']['max_group'] > 1 and r['carry']['finishes'] < r['carry']['checked_chunks']
            for k in ('root_words', 'root_hash', 'leaf_words', 'leaf_hash', 'hits', 'factors', 'hit_primes'):
                assert variants[0][k] == variants[1][k], (bits, mode, k)
            assert variants[0]['carry']['checked_chunks'] == variants[1]['carry']['checked_chunks']

    for name, n, b1, b2, d in (('frozen', (1 << 128) + 1, 1000, 1000000, 210),
                               ('tail', (1 << 128) + 1, 1000, 400000, 2310), ('long', (1 << 5261) - 1, 20, 114000, 210)):
        for window in ('0', '1'):
            variants = []
            for batch in ('0', '1'):
                r = run(f'carry_real_{name}_{window}_{batch}', n, b1, b2, d, NTT_GROOT_DEVICE='1',
                        NTT_GROOT_DEVICE_CHECK='1', NTT_S4_OUTPUT_WINDOW=window, NTT_S4_CARRY_TRACE='1',
                        NTT_GROOT_LEAF_CHUNK='3', NTT_S4_CARRY_BATCH=batch)
                variants.append(r)
                if batch == '1':
                    assert r['carry']['max_group'] > 1
            for k in ('root_words', 'root_hash', 'leaf_words', 'leaf_hash', 'hits', 'factors', 'hit_primes', 'trace_words', 'trace_hash'):
                assert variants[0][k] == variants[1][k], (name, window, k)
            assert variants[0]['carry']['checked_chunks'] == variants[1]['carry']['checked_chunks']

    for name, settings, message in (
        ('frontier_fault', dict(NTT_GROOT_DEVICE_CHECK='1', NTT_GROOT_DEVICE_TEST_BAD='1'), 'resident GMP node mismatch'),
        ('carry_fault', dict(NTT_GROOT_DEVICE_TEST='1', NTT_S4_CARRY_TEST_BAD='1'), 'deferred carry check'),
        ('frontier_fault_batch', dict(NTT_GROOT_DEVICE_CHECK='1', NTT_GROOT_DEVICE_TEST_BAD='1', NTT_S4_CARRY_BATCH='1'), 'resident GMP node mismatch'),
            ('carry_fault_batch', dict(NTT_GROOT_DEVICE_TEST='1', NTT_S4_CARRY_TEST_BAD='1', NTT_S4_CARRY_BATCH='1'), 'deferred carry check')):
        if args.carry_only and not name.endswith('_batch'):
            continue
        env = base | dict(NTT_GROOT_DEVICE='1', NTT_S4_OUTPUT_WINDOW='1') | settings
        code, text, log = run_hex(args, env, name, 0xffffffffffffffc5, timeout=240)
        assert code != 0 and message in text and ('gdevice_fault:' in text if name.startswith('frontier_fault') else 'first resident interior' in text), (name, str(log))
        rows.append(dict(case=name, log=str(log), fault_caught=True))
        print('PASS', name, flush=True)

    report(args, rows,
           scope='Real S4 resident gather/scatter, independent GMP every small node, 48 root fixtures per fixture run; '
           'complete roots/leaves/returned coefficient fingerprints match host tree on actual Stage2, plus independent raw capacity/leaf staging toggles, forced staging reuse, resident carry accumulation and fatal frontier/carry faults. No speed claim.')


def scaled_gpu(args, base, rows):
    def run(name, n, bound=20, b2=1000, d=210, **settings):
        text, log = checked_hex(args, base | settings, name, n, bound, b2, d, timeout=180, canonical=True)
        leaves = re.search(r'descent_values: leaves=(\d+) words=(\d+) hash=(\d+)', text)
        stage = re.search(r'stage2:.*hits=(\d+) bad_factors=0 factors=(\S*) hit_primes=(\S*)', text)
        assert leaves and stage, (name, 'missing final output', str(log))
        row = dict(case=name, log=str(log), n_hex=format(n, 'x'), settings=settings,
                   leaves=int(leaves[1]), leaf_words=int(leaves[2]), leaf_hash=leaves[3],
                   hits=stage[1], factors=stage[2], hit_primes=stage[3])
        if settings.get('NTT_SCALED_TEST') == '1':
            fixture = re.search(r'scaled_fixture: cases=(\d+) states=(\d+) words=(\d+) leaves=(\d+) reused=(\d+) root_divisions=(\d+) bad=0', text)
            w = (n.bit_length() + 63) // 64
            assert fixture and tuple(map(int, fixture.groups())) == (150, 3180, 6330 * w, 1305, 120, 30), (name, 'fixture counts', str(log))
            assert re.search(r'stage2_full_wall:.*clean=0', text)
            row['fixture_states'] = 3180
            row['fixture_leaf_values'] = 1305
        if settings.get('NTT_SCALED_DESCENT') == '1':
            stat = re.search(r'scaled_descent: enabled=1 (.*)', text)
            assert stat, (name, 'candidate not taken')
            row['scaled'] = {k: int(v) for k, v in re.findall(r'(\w+)=(\d+)', stat[1])}
            if settings.get('NTT_SCALED_CHECK') == '1':
                assert row['scaled']['states'] == row['scaled']['checked_states']
                assert row['scaled']['words'] == row['scaled']['checked_words']
                assert row['scaled']['leaves'] == row['leaves']
        if settings.get('NTT_S4_DESCENT_CHECK') == '1':
            assert re.search(r'descent_check:.*mismatching_coefficients=0', text)
        rows.append(row)
        print('PASS', name, flush=True)
        return row

    # Per-node GMP long division and per-leaf Horner, all padding patterns and H degrees.
    for n in (15, 35):
        run(f'fixture_n{n}', n, bound=2, NTT_SCALED_TEST='1', NTT_SCALED_DESCENT='1',
            NTT_SCALED_CHECK='1', NTT_S4_OUTPUT_WINDOW='1')
    for bits, n in ((64, (1 << 64) - 59), (129, (1 << 128) + 1), (521, (1 << 521) - 1)):
        for mode in ('window_off', 'pinned', 'blocking', 'host', 'refused'):
            run(f'fixture_{bits}_{mode}', n, NTT_SCALED_TEST='1', NTT_SCALED_DESCENT='1',
                NTT_SCALED_CHECK='1', NTT_S4_OUTPUT_WINDOW='0' if mode == 'window_off' else '1',
                NTT_S4_ASYNC='0' if mode == 'blocking' else '1',
                NTT_S4_HOSTPACK='1' if mode == 'host' else '0',
                NTT_ARENA_CAP_KB='1' if mode == 'refused' else '')
    # Real Stage2 H, including projective G scaling, zero/short H, and cached root inverse.
    for name, n, bound, b2, d in (
        ('short', (1 << 64) - 59, 20, 1000, 210),
        ('root_degree', (1 << 64) - 59, 20, 4620, 210),  # imax = P: initial H has degree P
        ('frozen', (1 << 128) + 1, 1000, 1000000, 210),
        ('sharp', (1 << 128) + 1, 1000, 114000, 210),
        ('nonpower', (1 << 128) + 1, 1000, 400000, 2310),
            ('multi', (1 << 521) - 1, 1000, 1000000, 2310)):
        for window in ('0', '1'):
            control = run(f'{name}_{window}_division', n, bound, b2, d, NTT_SCALED_DESCENT='0', NTT_S4_OUTPUT_WINDOW=window)
            candidate = run(f'{name}_{window}_scaled', n, bound, b2, d, NTT_SCALED_DESCENT='1',
                            NTT_SCALED_CHECK='1', NTT_S4_DESCENT_CHECK='1', NTT_S4_OUTPUT_WINDOW=window)
            for key in ('leaves', 'leaf_words', 'leaf_hash', 'hits', 'factors', 'hit_primes'):
                assert control[key] == candidate[key], (name, window, key, control[key], candidate[key])
            if name == 'root_degree':
                assert candidate['scaled']['root_divisions'] == 1
            if name in ('frozen', 'multi'):
                assert candidate['scaled']['root_inverse_reused'] == 1
    report(args, rows,
           fixture_cases=sum(150 for row in rows if 'fixture_states' in row),
           fixture_states=sum(row.get('fixture_states', 0) for row in rows),
           fixture_leaf_values=sum(row.get('fixture_leaf_values', 0) for row in rows),
           scope='Actual S4 scaled GPU multiply; independent GMP every node and Horner every fixture leaf. '
           'Real complete leaf fingerprints, factors and hit primes match division; slow descent checked too. '
           'Includes full/windowed outputs, two-slice tail, pinned/blocking/host/fallback paths. No speed claim.')


def main():
    cases = {'groot_device': groot_device, 'scaled_gpu': scaled_gpu}
    parser = probe_parser(__doc__, cases, default_exe=DEFAULT_EXE, require_output=False)
    parser.add_argument('--carry-only', action='store_true', help='Run just the groot_device carry cases')
    args = parser.parse_args()
    if args.carry_only and args.case != 'groot_device':
        parser.error('--carry-only requires --case groot_device')
    if args.output is None:
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        args.output = ROOT / 'data/experiments/tests' / f'{args.case}-{stamp}'
    base = prepare(args)
    base.update(NTT_S4_ASYNC='1', NTT_S4_PACK_DIRECT='1', NTT_S4_FLAT_DIRECT='1',
                NTT_S4_GROOT_ONLY='1', NTT_ARENA_WORKSPACE_POOL='1', NTT_FUSE_COMPACT_SCRATCH='1',
                NTT_S4_CHUNK_OUTPUT='1', NTT_S4_CHUNK_MAX='2', NTT_S4_SAMPLE='96',
                NTT_S4_CHECK_EVERY='8', NTT_S4_ORACLE_ASYNC='1', NTT_S4_ORACLE_PACK='1',
                NTT_S4_OLDTAIL='0', NTT_NO_PROGRESS='1', NTT_NAME_MAX='1')

    cases[args.case](args, base, [])


if __name__ == '__main__':
    main()
