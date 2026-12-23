"""Run a device_seed or mersenne regression with separate logs per input."""
import math
import re

from stage2_probe import checked_hex, first_fields, prepare, probe_parser, reference, report, run_hex


def main():
    args = probe_parser(__doc__, ('device_seed', 'mersenne')).parse_args()
    base = prepare(args)
    out = args.output
    oracle = reference()
    base.update(NTT_S4_OLDTAIL='0', NTT_S4_PACK_DIRECT='1', NTT_S4_FLAT_DIRECT='1',
                NTT_GROOT_DEVICE='1', NTT_SCALED_DESCENT='1', NTT_S4_OUTPUT_WINDOW='1',
                NTT_S4_CHUNK_OUTPUT='1', NTT_GFINV_BATCH='1', NTT_FOLD_FLAT='1',
                NTT_NO_PROGRESS='1', NTT_NAME_MAX='1', NTT_GIANT_CHAIN_MIN='0',
                NTT_GFINV_SEG_EXACT='1', NTT_GFINV_SEG_CHECK='1',
                NTT_S4_CARRY_TRACE='1', NTT_GROOT_DEVICE_CHECK='1')
    rows = []

    if args.case == 'mersenne':
        base['NTT_GIANT_SEED_DEVICE'] = '1'

    def invoke(name, n, b1=20, b2=1000, d=210, **settings):
        return run_hex(args, base | settings, name, n, b1, b2, d, timeout=300)

    def run(name, n, b1=20, b2=1000, d=210, **settings):
        if args.case == 'mersenne':
            settings.setdefault('NTT_GIANT_SEED_DEVICE', '1')
        text, log = checked_hex(args, base | settings, name, n, b1, b2, d, timeout=300)
        stat = first_fields(text, log)
        seed = stat('real_giant_seed')
        proj = stat('real_batched_projective')
        chain = stat('real_giant_chain')
        leaf = stat('descent_values')
        root = stat('real_batched_groot')
        trace = stat('real_batched_carrytrace')
        stage = re.search(r'stage2:.*hits=(\d+) bad_factors=0 factors=(\S*) hit_primes=(\S*)', text)
        assert stage
        assert seed['enabled'] == settings.get('NTT_GIANT_SEED_DEVICE', '0')
        assert seed['exact_segments'] == settings.get('NTT_GFINV_SEG_EXACT', '1')
        if int(chain['chunks']):
            assert int(seed['segments']) > 0
            if settings.get('NTT_GFINV_SEG_CHECK', '1') == '1':
                assert seed['segments'] == seed['segment_checks']
            if seed['enabled'] == '1':
                assert seed['chunks'] == chain['chunks'] and seed['points'] == chain['seed_points']
                w = (n.bit_length() + 63) // 64
                assert int(seed['avoided_d2h_bytes']) == int(seed['avoided_h2d_bytes']) == 16 * w * int(seed['points'])
                assert int(seed['avoided_cpu_modmuls']) == int(seed['avoided_montmuls']) == 2 * int(seed['points'])
                if settings.get('NTT_GIANT_SEED_CHECK') == '1':
                    assert int(seed['checked_words']) == 2 * w * int(seed['points'])
        else:
            assert seed['chunks'] == seed['points'] == '0'
        if settings.get('NTT_GFINV_SEG_TEST') == '1':
            f = stat('segment_product_fixture')
            assert f['cases'] == '91' and f['bad'] == '0' and int(f['checks']) > 0
            assert int(f['legacy_different']) > 0
        assert re.search(r'stage2_full_wall:.*clean=0', text)
        row = dict(case=name, seed=seed, projective=proj, root_hash=root['root_hash'],
                   root_words=root['root_words'], leaf_hash=leaf['hash'], leaves=leaf['leaves'],
                   words=leaf['words'], trace_words=trace['words'], trace_hash=trace['signature'],
                   hits=stage[1], factors=stage[2], hit_primes=stage[3], log=str(log))
        rows.append(row)
        print('PASS', name, flush=True)
        return row

    def fnv(values, w):
        h = 1469598103934665603
        for v in values:
            for j in range(w):
                h = ((h ^ ((v >> (64 * j)) & ((1 << 64) - 1))) * 1099511628211) & ((1 << 64) - 1)
        return str(h)

    def independent_values(n, b1, b2, d, extra):
        # Ordinary affine Python oracle; does not use GPU segment products or the tree algorithm.
        q = oracle.stage1(26, b1, n, torsion=extra)['x']
        _, a24, _, _ = oracle.suyama_curve(26, n)

        def affine(k):
            x, z = oracle.ladder(k, q, 1, a24, n)
            assert math.gcd(z, n) == 1, ('unit-only oracle case has nonunit Z', k)
            return x * pow(z, -1, n) % n
        baby = [affine(j) for j in range(1, d // 2 + 1) if math.gcd(j, d) == 1]
        values = [1] * len(baby)
        for i in range(1, b2 // d + 3):
            u = affine(i * d)
            values = [v * (x - u) % n for v, x in zip(values, baby)]
        return values

    if args.case == 'device_seed':
        for bits, n in ((64, (1 << 64) - 59), (129, (1 << 128) + 1),
                        (4423, (1 << 4423) - 1), (5261, (1 << 5261) - 1)):
            run('fixture_' + str(bits), n, NTT_GFINV_SEG_TEST='1', NTT_GIANT_SEED_DEVICE='1',
                NTT_GIANT_SEED_CHECK='1')

        for name, n, b1, b2, d, extra, independent in (
            ('unit64', (1 << 64) - 59, 20, 40000, 210, 1, True),
            ('unit127', (1 << 127) - 1, 20, 13230, 210, 12, True),  # 65-point tail: one-point chain/segment
            ('frozen', (1 << 128) + 1, 1000, 1000000, 210, 1, True),
            ('tail', (1 << 128) + 1, 1000, 400000, 2310, 1, False),
            ('composite', 15, 2, 1000, 210, 1, False),
            ('mixed', 35, 2, 1000, 210, 1, False),
            ('choose12', (1 << 4423) - 1, 20, 114000, 210, 12, True),
                ('wide', (1 << 5261) - 1, 20, 114000, 210, 1, True)):
            pair = [run(name + '_' + mode, n, b1, b2, d, NTT_GIANT_SEED_DEVICE=mode,
                        NTT_GIANT_SEED_CHECK='1' if mode == '1' else '0', NTT_STAGE1_EXTRA=str(extra))
                    for mode in ('0', '1')]
            for key in ('root_hash', 'root_words', 'leaf_hash', 'leaves', 'words', 'trace_words',
                        'trace_hash', 'hits', 'factors', 'hit_primes', 'projective'):
                assert pair[0][key] == pair[1][key], (name, key)
            if name == 'frozen':
                assert pair[1]['factors'] == '59649589127497217' and pair[1]['hit_primes'] == '114713'
                assert pair[1]['leaf_hash'] == '7706779146789021619'
            if independent:
                assert int(pair[1]['projective']['affine_fallback_points']) == 0
                vals = independent_values(n, b1, b2, d, extra)
                expected = fnv(vals, (n.bit_length() + 63) // 64)
                assert pair[1]['leaf_hash'] == expected, (name, 'independent monic leaf hash', pair[1]['leaf_hash'], expected)
                rows.append(dict(case=name + '_independent_monic', leaf_hash=expected, leaf_count=len(vals)))
                print('PASS', name + '_independent_monic', flush=True)
                if name == 'unit127':
                    legacy = run(name + '_legacy_scale', n, b1, b2, d, NTT_GIANT_SEED_DEVICE='1',
                                 NTT_GIANT_SEED_CHECK='1', NTT_GFINV_SEG_EXACT='0', NTT_GFINV_SEG_CHECK='0',
                                 NTT_STAGE1_EXTRA=str(extra))
                    w = (n.bit_length() + 63) // 64
                    points = b2 // d + 2
                    scale = pow(pow(2, 64 * w, n), points - (points + 15) // 16, n)
                    assert legacy['leaf_hash'] == fnv([v * scale % n for v in vals], w)
                    assert legacy['leaf_hash'] != expected
                    assert legacy['factors'] == pair[1]['factors']
                    rows.append(dict(case=name + '_legacy_unit_relation', exponent=points - (points + 15) // 16))
                    print('PASS', name + '_legacy_unit_relation', flush=True)

        # Device option on a forced ladder chunk must be a harmless fallback.
        pair = [run('ladder_fallback_' + mode, (1 << 127) - 1, NTT_GIANT_SEED_DEVICE=mode,
                    NTT_GIANT_CHAIN_MIN='999999999') for mode in ('0', '1')]
        assert pair[0]['leaf_hash'] == pair[1]['leaf_hash'] and pair[1]['seed']['chunks'] == '0'

        for name, settings, reason in (
            ('fixture_fault', dict(NTT_GFINV_SEG_TEST='1', NTT_GFINV_SEG_TEST_BAD='1'), 'segment fixture GMP mismatch'),
                ('legacy_rejected', dict(NTT_GFINV_SEG_EXACT='0'), 'segment product GMP mismatch')):
            rc, text, log = invoke(name, (1 << 64) - 59, **settings)
            assert rc != 0 and reason in text, (name, rc, str(log))
            rows.append(dict(case=name, fault_caught=True, log=str(log)))
            print('PASS', name, flush=True)
    else:
        run('primitive_all_widths', (1 << 127) - 1, NTT_S4_MERSENNE='1', NTT_S4_MERSENNE_TEST='1',
            NTT_S4_OUTPUT_WINDOW_TEST='1', NTT_S4_FLAT_TEST='1')
        fixture = (out / 'primitive_all_widths.log').read_text(encoding='utf-8')
        assert re.search(r's4_mersenne_check: cases=912 words=\d+ folds=\d+ bad=0', fixture)
        assert re.search(r's4_output_window_check:.*canonical_cases=2 bad=0', fixture)
        rows.append(dict(case='complete_primitive_GMP', passed=True))
        for name, n, b1, b2, d, extra, independent in (
            ('mers63', (1 << 63) - 1, 20, 1000, 210, 1, False),
            ('mers64', (1 << 64) - 1, 20, 1000, 210, 1, False),
            ('mers65', (1 << 65) - 1, 20, 1000, 210, 1, False),
            ('mers127', (1 << 127) - 1, 20, 13230, 210, 12, True),
            ('mers128', (1 << 128) - 1, 20, 1000, 210, 1, False),
            ('mers521', (1 << 521) - 1, 20, 13230, 210, 1, True),
            ('mers4423', (1 << 4423) - 1, 20, 114000, 210, 12, True),
            ('mers5261', (1 << 5261) - 1, 20, 114000, 210, 1, True),
            ('mers8191', (1 << 8191) - 1, 20, 1000, 210, 1, False),
            ('mers8192', (1 << 8192) - 1, 20, 1000, 210, 1, False),
            ('frozen', (1 << 128) + 1, 1000, 1000000, 210, 1, True),
                ('near_mers', (1 << 64) - 59, 20, 40000, 210, 1, True)):
            pair = [run(name + '_' + mode, n, b1, b2, d, NTT_S4_MERSENNE=mode, NTT_STAGE1_EXTRA=str(extra)) for mode in ('0', '1')]
            for key in ('root_hash', 'root_words', 'leaf_hash', 'leaves', 'words', 'trace_words', 'trace_hash', 'hits', 'factors', 'hit_primes', 'projective'):
                assert pair[0][key] == pair[1][key], (name, key)
            eligible = n > 1 and ((n + 1) & n) == 0
            for mode in ('0', '1'):
                text = (out / (name + '_' + mode + '.log')).read_text(encoding='utf-8')
                assert f's4_mersenne_mode: requested={mode} eligible={int(eligible)} bits={n.bit_length() if mode == "1" and eligible else 0} enabled={int(mode == "1" and eligible)}' in text
                assert 's4_reduce_mode: algorithm=' + ('mersenne' if mode == '1' and eligible else 'division') in text
            if independent:
                assert pair[1]['leaf_hash'] == fnv(independent_values(n, b1, b2, d, extra), (n.bit_length() + 63) // 64)
                rows.append(dict(case=name + '_independent_monic', passed=True))
            if name == 'frozen':
                assert pair[1]['factors'] == '59649589127497217' and pair[1]['hit_primes'] == '114713'
                assert pair[1]['leaf_hash'] == '7706779146789021619'
        # OLDTAIL explicitly retains its original arithmetic even when eligible/requested.
        run('montgomery_fallback', (1 << 127) - 1, NTT_S4_MERSENNE='1', NTT_S4_OLDTAIL='1')
        text = (out / 'montgomery_fallback.log').read_text(encoding='utf-8')
        assert 'algorithm=montgomery' in text and 'bits=127 enabled=0' in text
        # S4-disabled reference continues to work with the option present.
        fallback = []
        for mode in ('0', '1'):
            rc, text, log = invoke('s4_off_' + mode, (1 << 127) - 1, NTT_S4_MERSENNE=mode, NTT_S4_OFF='1',
                                   NTT_SCALED_DESCENT='0')
            assert rc == 0 and 's4_reduce_mode:' not in text
            leaf = re.search(r'descent_values: leaves=(\d+) words=(\d+) hash=(\d+)', text)
            assert leaf
            fallback.append(leaf.groups())
            rows.append(dict(case='s4_off_' + mode, passed=True))
        assert fallback[0] == fallback[1]
        rc, text, log = invoke('primitive_poison', (1 << 127) - 1, NTT_S4_MERSENNE='1', NTT_S4_MERSENNE_TEST='1', NTT_S4_MERSENNE_TEST_BAD='1')
        assert rc != 0 and 'Mersenne remainder GMP mismatch' in text
        rows.append(dict(case='primitive_poison', fault_caught=True))

    report(args, rows)


if __name__ == '__main__':
    main()
