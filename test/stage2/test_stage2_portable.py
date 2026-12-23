"""Native portable-grid, scalar summary, incremental update and Stage1 CSV checks."""
import argparse
import json
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
from stage2_tune_tables import summaries

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools/bench'))
from format_stage2_tune import format_rows
from stage2_d_catalog import candidates


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--vcvars', type=Path, default=Path(
        r'C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat'))
    a = ap.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'.gitignore').write_text('*\n', encoding='ascii')
    gmp = ROOT/'third_party/gmp-zen3/dist'
    exe = out/'fixture.exe'
    cmd = out/'compile.cmd'
    cmd.write_text('@echo off\ncall "'+str(a.vcvars)+'" >nul 2>&1\nif errorlevel 1 exit /b 1\n'
        'cl /nologo /std:c++17 /EHsc /O2 /utf-8 /I"'+str(ROOT/'include')+'" /I"'+str(ROOT/'src')+'" /I"'+str(gmp/'include')+'" "'+
        str(ROOT/'test/stage2/stage2_portable_fixture.cpp')+'" /Fe:"'+str(exe)+'" /Fo:"'+
        str(out/'fixture.obj')+'" /link /LIBPATH:"'+str(gmp/'lib')+'" gmp.lib\n', encoding='utf-8')
    proc = subprocess.run(['cmd', '/c', str(cmd)], capture_output=True, text=True, errors='replace', timeout=60)
    (out/'compile.log').write_text(proc.stdout+proc.stderr, encoding='utf-8')
    if proc.returncode:
        raise RuntimeError(proc.stdout+proc.stderr)
    for dll in (gmp/'bin').glob('*.dll'):
        shutil.copy2(dll, out/dll.name)
    def run(*args):
        return subprocess.check_output([str(exe), *map(str, args)], text=True)
    assert run('--short-batch') == 'true'
    assert run('--stage1-observation-merge') == 'true'
    assert run('--auto-b2-time-range') == 'true'
    assert run('--local-search') == 'true'
    length_profile = out / 'ntt_lengths.toml'
    length_profile.write_text('''[profile]
format = 13
unit = "full_stage2"
[condition.0]
uuid_hex = "fixture"
[ntt.0]
matrix = [
    ["length", "batch", "mean_seconds", "stddev_seconds", "repeats", "verified", "measurement_ids"],
    [2048, 1, 0.01, 0, 1, 1, "4:test"],
    [1024, 1, 0.01, 0, 1, 1, "4:test"],
]
''', encoding='utf-8')
    compact = run('--roundtrip', length_profile)
    profile = tomllib.loads(compact)
    columns, *rows = profile['ntt']['matrix']
    length_column = columns.index('length')
    assert profile['profile']['format'] == 21
    assert [row[length_column] for row in rows] == ['1K', '2K']
    assert [row['length'] for row in summaries(profile, 'ntt')] == [1024, 2048]
    opencl = ('[ntt.opencl]\nformat = 1\nmatrix = [\n'
              '    ["device_key", "reference_bits", "iter_per_s"],\n'
              '    ["a1", 521, 12.5],\n]\n')
    # A cleared matrix still has its column names. Leave other sections intact.
    prefix = '[profile]\nformat = 26\nunit = "full_stage2"\n[condition.0]\nuuid_hex = "fixture"\n'
    header = 'matrix = [\n    ' + json.dumps(columns) + ',\n'
    empty = '[ntt]\n' + header + '# measurements cleared\n]\n'
    param3 = '[param3.opencl]\nformat = 1\nmatrix = [\n    ["kernel_key"],\n    ["abc"],\n]\n'
    for section in (param3, param3.replace('format = 1', 'format = 2').replace(
            '["kernel_key"]', '["kernel_key", "scalar_multiplier", "active_ns", "spread_ns"]').replace(
            '["abc"]', '["abc", 12, 1000, 15]')):
        length_profile.write_text(prefix + empty + opencl + section, encoding='utf-8-sig')
        kept = tomllib.loads(run('--roundtrip', length_profile))
        assert kept['ntt'] == tomllib.loads(opencl)['ntt']
        assert kept['param3'] == tomllib.loads(section)['param3']
    length_profile.write_text(compact + '\n[width.512]\nmatrix = [\n["mean_seconds"],\n]\n', encoding='utf-8')
    assert tomllib.loads(run('--roundtrip', length_profile)) == profile
    for body, line, reason in (
        ('[pm1.stage1]\n', 6, 'missing matrix'),
        ('matrix = [\n]\n', 8, 'missing column header'),
        ('matrix = [\n[],\n]\n', 8, 'invalid tune matrix header'),
        ('matrix = [\n[""],\n]\n', 8, 'invalid tune field name'),
        (header + ']\nmatrix = [\n', 10, 'duplicate tune matrix'),
        (header, 7, 'missing closing'),
        (header + '[stage2_parallel]\n', 7, 'missing closing'),
        ('matrix = [\n["length", "length"],\n]\n', 8, 'duplicate tune column: length'),
        ('matrix = [\n["length", "batch"],\n[1024],\n]\n', 9, 'expected 2, got 1'),
        ('matrix = [\n["length"],\n[1024],\n]\n', 9, 'missing ECM tune field: ntt_type'),
        (header + '[1],\n]\n', 9, f'expected {len(columns)}, got 1'),
    ):
        length_profile.write_text(prefix + '[ntt]\n' + body, encoding='utf-8-sig')
        result = subprocess.run([exe, '--roundtrip', length_profile], capture_output=True, text=True)
        assert result.returncode and f'{length_profile.name}:{line} [ntt]' in result.stderr, result.stderr
        assert reason in result.stderr, result.stderr
    length_profile.write_text(compact + '\n' + opencl, encoding='utf-8')
    mixed = tomllib.loads(run('--roundtrip', length_profile))
    assert mixed['ntt']['opencl'] == tomllib.loads(opencl)['ntt']['opencl']
    assert mixed['ntt']['matrix'] == profile['ntt']['matrix']
    length_profile.write_text(compact.replace('"1K"', '"1k"'), encoding='utf-8')
    assert run('--roundtrip', length_profile) == compact
    condition_column = columns.index('condition')
    dangling_row = rows[0].copy()
    dangling_row[condition_column] = 99
    matrix = ''.join(f'    {json.dumps(row)},\n' for row in (columns, dangling_row, *rows[1:]))
    length_profile.write_text(compact.split('[ntt]', 1)[0] + '[ntt]\nmatrix = [\n' + matrix + ']\n', encoding='utf-8')
    recovered_ntt = summaries(tomllib.loads(run('--roundtrip', length_profile)), 'ntt')
    assert [(row['length'], row['condition']) for row in recovered_ntt] == [(1024, 0), (2048, 0)]
    note = '    # User note\n'
    reversed_rows = re.sub(r'(?m)^( *\[.*"1K".*\n)( *\[.*"2K".*\n)', r'\2' + note + r'\1', compact)
    formatted, changed = format_rows(reversed_rows)
    assert changed == 1 and note in formatted and tomllib.loads(formatted) == profile
    for invalid in ('0K', '1.5K', '18014398509481984K'):
        length_profile.write_text(compact.replace('"1K"', json.dumps(invalid)), encoding='utf-8')
        assert subprocess.run([str(exe), '--roundtrip', str(length_profile)], capture_output=True).returncode

    expected_ds = [d for d, _ in candidates()]
    preset = [(3,4096,3,10,2),(4,3072,3,10,2),(5,2048,4,10,2),
              (5,2048,4,10,2),(5,2048,6,5,3),(8,1536,6,5,3),
              (8,1536,6,5,3),(10,1024,8,5,3),(15,1024,8,5,5),(15,1024,8,5,5)]
    for level, (count,step,bc,ratio,reps) in enumerate(preset, 1):
        grid = json.loads(run('--grid', level))
        assert grid['widths'] == [512]+[step*i for i in range(1,count+1)]
        assert grid['ds'] == expected_ds
        assert grid['repeats'] == reps and len(grid['b2s']) == bc
        assert grid['b2s'][-1] == 2600000000000
        assert all(high//ratio == low for low, high in zip(grid['b2s'], grid['b2s'][1:]))
    base = '''[profile]
format = 8
unit = "full_stage2"
algorithm_revision = 1
revision = 0
[condition.0]
program_version = "0.37.1"
uuid_hex = "0123456789abcdef0123456789abcdef"
sm_major = 8
sm_minor = 9
cuda_runtime = 13030
cuda_driver = 13030
gl_fixed_mode = 3
outer_unroll_u = 0
add_sub_mask = 1
env_condition_tag = "baseline"
[width.512]
condition = 0
arithmetic_bits = 512
carrier_exponent = 0
modulus_kind = "generic"
b1 = 20
b2 = 26000000000
d = 30030
p = 2880
fold_resident = 1
frontier_resident = 1
execution_path = "resident"
source = "measured"
repeats = 2
clean = 1
bad = 0
hits = 0
selftest_cases = 1
checked = 1
matrix = [
    ["mean_seconds", "stddev_seconds"],
    [2, 0.1],
]
'''
    version=re.search(r'inline constexpr char version\[\] = "([^"]+)"', (ROOT/'include/ecm/platform/program_version.h').read_text())[1]
    base=base.replace('program_version = "0.37.1"', f'program_version = "{version}"')
    original = out/'base.toml'
    original.write_text(base, encoding='utf-8')
    assert run('--exact-shape',original)=='true'
    assert run('--fit-model',original)=='true'
    assert summaries(tomllib.loads(run('--roundtrip', original)))[0]['mean_seconds'] == 2
    for value in [1, 2, 3]:
        other = out/f'new_{value}.toml'
        other.write_text(base.replace('[2, 0.1]', f'[{value}, 0.1]'), encoding='utf-8')
        result = tomllib.loads(run('--update', original, other))
        assert summaries(result)[0]['mean_seconds'] == (2+value)/2
    other = out/'other_condition.toml'
    other.write_text(base.replace('0123456789abcdef0123456789abcdef','1123456789abcdef0123456789abcdef'), encoding='utf-8')
    result = tomllib.loads(run('--update', original, other))
    assert len(result['condition']) == 2 and len(summaries(result)) == 2
    assert run('--matches',original,original,'')=='true'
    assert run('--matches',original,other,'')=='false'
    default_ignore='gpu,driver,cuda,backend,environment'
    assert run('--matches',original,other,default_ignore)=='true'
    # Arena/owner limits and inactive defaults do not describe a measured
    # execution path. Strict matching must still distinguish S4 arithmetic.
    changed = out/'changed_limits.toml'
    def with_policy(values):
        changed.write_text(base.replace('[width.512]', values + '\n[width.512]'), encoding='utf-8')
    with_policy('arena_mb = 6400\nenv_arena_cap_kb = 6553600\nfold_mb = 960\n'
                'env_fold_device_max_mb = 960\nbatch_mb = 64\nenv_s4_batch_mb = 64\n'
                'env_giant_chain_block = 64\nenv_host_event_wait = 0\nenv_s4_timing_fifo = 1')
    assert run('--matches',original,changed,'')=='true'
    reduced = tomllib.loads(run('--merge',original,changed))
    assert len(reduced['condition']) == len(summaries(reduced)) == 1
    assert 'arena_mb' not in reduced['condition']['0'] and 'env_s4_batch_mb' not in reduced['condition']['0']
    with_policy('batch_mb = 128\nenv_s4_batch_mb = 128')
    adjusted = tomllib.loads(run('--merge',original,changed))
    assert len(adjusted['condition']) == len(summaries(adjusted)) == 2
    assert adjusted['condition']['1']['env_s4_batch_mb'] == 128 and 'batch_mb' not in adjusted['condition']['1']
    with_policy('env_s4_weighted = 1')
    assert run('--matches',original,changed,default_ignore)=='false'
    with_policy('env_unrecognized_experiment = 1')
    assert run('--matches',original,changed,'')=='false'
    dangling = out/'dangling_condition.toml'
    dangling.write_text(base.replace('condition = 0','condition = 99'), encoding='utf-8')
    assert summaries(tomllib.loads(run('--roundtrip', dangling))) == summaries(tomllib.loads(run('--roundtrip', original)))
    assert run('--matches', dangling, original, '') == 'true'
    without_default = out/'without_default_condition.toml'
    without_default.write_text(base.replace('[condition.0]', '[condition.7]').replace('condition = 0', 'condition = 99'), encoding='utf-8')
    recovered = tomllib.loads(run('--roundtrip', without_default))
    # The dangling row keeps its anonymous identity. Unreferenced GPU entries are pruned.
    assert recovered['condition'] == {'0': {}}
    assert summaries(recovered)[0]['condition'] == 0
    assert run('--matches', without_default, original, default_ignore) == 'false'
    without_conditions = out/'without_conditions.toml'
    without_conditions.write_text(base.split('[condition.0]', 1)[0] + '[width.512]' + base.split('[width.512]', 1)[1], encoding='utf-8')
    recovered = tomllib.loads(run('--roundtrip', without_conditions))
    assert recovered['condition'] == {'0': {}} and summaries(recovered)[0]['condition'] == 0
    full_conditions = out/'full_conditions.toml'
    full_conditions.write_text(base.split('[condition.0]', 1)[0] + ''.join(
        f'[condition.{i}]\nuuid_hex = "{i:032x}"\n' for i in range(1, 257)
    ) + '[width.512]' + base.split('[width.512]', 1)[1], encoding='utf-8')
    full_roundtrip = run('--roundtrip', full_conditions)
    assert tomllib.loads(full_roundtrip)['condition'] == {'0': {}}
    full_conditions.write_text(full_roundtrip, encoding='utf-8')
    assert run('--roundtrip', full_conditions) == full_roundtrip
    altered=out/'altered_environment.toml'
    altered.write_text(base.replace('13030','12060').replace('gl_fixed_mode = 3','gl_fixed_mode = 1')
                       .replace('"baseline"','"different"'),encoding='utf-8')
    assert run('--matches',original,altered,default_ignore)=='true'
    assert run('--matches',original,altered,'gpu')=='false'
    assert subprocess.run([str(exe),'--matches',str(original),str(altered),'unknown'],capture_output=True).returncode!=0
    modeled = out/'model.toml'
    modeled.write_text(base.replace('source = "measured"','source = "model"').replace('[2, 0.1]','[0.1, 0.1]'), encoding='utf-8')
    assert summaries(tomllib.loads(run('--update', original, modeled)))[0]['mean_seconds'] == 2
    corruptions = [base+'seconds = [2,2]\n', base.replace('clean = 1','clean = 0'),
                   base.replace('p = 2880','p = 2881'), base+'validation_max_relative_error = 0\n',
                   base.replace('condition = 0','condition = "invalid"')]
    for i, text in enumerate(corruptions):
        bad = out/f'bad_{i}.toml'
        bad.write_text(text, encoding='utf-8')
        assert subprocess.run([str(exe),'--roundtrip',str(bad)], capture_output=True).returncode != 0
    csv = out/'stage1.csv'
    csv.write_text('container_bits,b1,mhz,tpi,curves,seconds_per_curve\n'
                   '1792,110e6,2000,8,768,9.5\n'
                   '2560,110e6,2000,16,384,19.6\n'
                   '3072,110e6,2000,16,384,26.6\n'
                   '3584,110e6,2000,16,384,\n'
                   '8192,110e6,2000,16,384,140.4\n', encoding='utf-8')
    exact = json.loads(run('--csv', csv, 1786, 110e6, 2000))
    assert abs(exact['seconds']-9.5) < 1e-12 and exact['container_bits'] == 1792
    upper = json.loads(run('--csv', csv, 8186, 110e6, 2000))
    next_tier = json.loads(run('--csv', csv, 8192, 110e6, 2000))
    assert upper['container_bits'] == 8192 and upper['tpi'] == 16
    assert next_tier['container_bits'] == 9216 and next_tier['tpi'] == 32
    scaled = json.loads(run('--csv', csv, 1786, 220e6, 1000))
    assert abs(scaled['seconds']-38) < 1e-10  # already seconds per curve; no batch division.
    interpolated = json.loads(run('--csv', csv, 3500, 110e6, 2000))
    assert interpolated['source'] == 'interpolated' and interpolated['container_bits'] == 3584
    large = json.loads(run('--csv', csv, 15360, 110e6, 2000))
    assert large['crosses_tpi'] and large['source'] == 'extrapolated' and large['tpi'] == 32
    assert abs(large['seconds']-561.6) < 1e-9
    across_b1=json.loads(run('--predict',original,512,10000000,26000000000))
    across_width=json.loads(run('--predict',original,4423,10000000,2600000000000))
    assert across_b1['seconds']>0 and across_width['seconds']>across_b1['seconds']
    assert not across_width['validated'] and across_width['rank']>across_width['seconds']
    legacy_result=[]
    for legacy in [ROOT/'data/experiments/ecm_tune_n318_prod_20261010/stage2.toml',
                   ROOT/'data/experiments/ntt_phase_tune_20261010/supplement/ntt_0.toml',
                   ROOT/'data/experiments/stage2_portable_tune_20261010/gpu_06/resident.toml']:
        if legacy.is_file():
            p=subprocess.run([str(exe),'--roundtrip',str(legacy)],capture_output=True,text=True)
            assert p.returncode!=0 and 'unsupported tune format' in p.stderr
            legacy_result.append(str(legacy))
    for count in range(1,15):
        for center in range(count):
            assert json.loads(run('--neighbors',center,count))==list(range(max(0,center-1),min(count,center+2)))
    # Compact tables must preserve all named scalar values through native reload.
    compact=run('--roundtrip',original)
    packed=out/'compact.toml';packed.write_text(compact,encoding='utf-8')
    assert summaries(tomllib.loads(run('--roundtrip',packed)))==summaries(tomllib.loads(compact))
    # All parameters remain in one matrix, including optional-field differences.
    from stage2_tune_matrix import write_profile
    import copy
    doc=tomllib.loads(compact);seed=summaries(doc)[0]
    expanded=[]
    for i in range(20):
        record=copy.deepcopy(seed);record['b2']+=i;record['mean_seconds']=2+i/100
        if i%2:record['giant_chain_min']=32768
        expanded.append(record)
    many=out/'many.toml';many.write_text(write_profile(list(doc['condition'].values()),expanded),encoding='utf-8')
    many_compact=run('--roundtrip',many)
    many_packed=out/'many_compact.toml';many_packed.write_text(many_compact,encoding='utf-8')
    assert len(summaries(tomllib.loads(many_compact)))==20
    assert set(tomllib.loads(many_compact)['width']['512'])=={'matrix'}
    assert summaries(tomllib.loads(run('--roundtrip',many_packed)))==summaries(tomllib.loads(many_compact))
    # Older files can leave per-table constants alongside the cleared header.
    cleared = out/'cleared.toml'
    cleared.write_text(base.replace('    [2, 0.1],', ''), encoding='utf-8')
    assert 'width' not in tomllib.loads(run('--roundtrip', cleared))
    cleared.write_text(base + empty, encoding='utf-8')
    restored = run('--roundtrip', cleared)
    assert '# measurements cleared' in restored
    assert tomllib.loads(restored) == tomllib.loads(run('--roundtrip', original))
    # Validation runs after parsing and must still identify the original row.
    invalid = base.replace('p = 2880', 'p = 2881') + empty
    cleared.write_text(invalid, encoding='utf-8')
    result = subprocess.run([exe, '--roundtrip', cleared], capture_output=True, text=True)
    row_number = invalid[:invalid.index('[2, 0.1]')].count('\n') + 1
    assert result.returncode and f'cleared.toml:{row_number} [width.512]' in result.stderr, result.stderr
    table_bad=[
        base.replace('[2, 0.1]', '[2]'),
        base.replace('"stddev_seconds"', '"mean_seconds"'),
        base.replace('[width.512]', '[width.513]'),
        base.replace('    [2, 0.1],', '    [2, 0.1],\n    [2, 0.1],'),
        base.replace('    [2, 0.1],', '    [2, [0.1]],'),
        base.rsplit(']', 1)[0],  # truncated after a complete data row
    ]
    for i,text in enumerate(table_bad):
        damaged=out/f'bad_table_{i}.toml';damaged.write_text(text,encoding='utf-8')
        assert subprocess.run([str(exe),'--roundtrip',str(damaged)],capture_output=True).returncode!=0
    report = dict(passed=True, local_search=True, nonnegative_fit=True, exact_route=True, grid_levels=10, update_cases=5, corrupt_profiles=len(corruptions),
                  csv=dict(exact=exact,scaled=scaled,interpolated=interpolated,extrapolated=large),
                  predictions=dict(across_b1=across_b1,across_width=across_width),legacy_rejected=legacy_result,table_rejections=len(table_bad),neighbor_cases=105,
                  compact_rows=20,compact_bytes=len(many_compact.encode('utf-8')),expanded_bytes=len(many.read_bytes()),
                  container_boundary=dict(upper=upper,next=next_tier))
    (out/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
