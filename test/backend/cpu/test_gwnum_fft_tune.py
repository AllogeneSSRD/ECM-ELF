"""Exercise Windows GWNUM FFT tuning syntax with the unified executable."""

import argparse
from pathlib import Path
import re
import subprocess
import tomllib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    exe = args.exe.resolve(strict=True)
    out = args.output.resolve()
    out.mkdir(parents=True)
    for entry in ((), ('stage2',)):
        case = out / (entry[0] if entry else 'top_level')
        case.mkdir()
        config = case / 'ecm.toml'
        config.write_text('''config_version = 4
[shared]
tune_file = "default.toml"
cpu_affinity = "none"
[worker.3]
device = "cpu"
tune_file = "selected.toml"
cpu_affinity = "auto"
''', encoding='ascii')

        def run(name, spec, *, trailing_quote=False, error=None):
            args = [str(exe), *entry, '--config', str(config), '-tune']
            if trailing_quote:
                command = subprocess.list2cmdline(args) + f' {spec}" --worker 3'
            else:
                command = [*args, spec, '--worker', '3']
            result = subprocess.run(command, cwd=case, capture_output=True, text=True, timeout=90)
            output = result.stdout + result.stderr
            (case / f'{name}.log').write_text(output, encoding='utf-8')
            if error:
                assert result.returncode != 0 and error in output, output
            else:
                assert result.returncode == 0, output
            return output

        timing = 'threads=1,time=0.01,repeat=1'
        fixed = run('length_trailing_quote', f'gwnum,length=4K,{timing}', trailing_quote=True)
        assert 'GWNUM FFT 4096 exponent 69633' in fixed, fixed
        upper = run('round_up_exponent', f'gwnum,exp=19000-25000,{timing}')
        last_length, last_exponent = map(int, re.findall(r'GWNUM FFT (\d+) exponent (\d+)', upper)[-1])
        assert 17 * last_length + 1 >= 25000 and last_exponent >= 25000, upper
        ranged = run('exponent_range', f'gwnum,exp=5000-50000,{timing}')
        lengths = {int(size): int(exp) for size, exp in re.findall(r'GWNUM FFT (\d+) exponent (\d+)', ranged)}
        assert len(lengths) > 1 and min(lengths.values()) >= 5000 and lengths[max(lengths)] >= 50000, ranged
        assert last_length == min(size for size in lengths if 17 * size + 1 >= 25000), upper
        merged = run('range_trailing_quote', f'gwnum,exp=5000-50000,{timing}', trailing_quote=True)
        assert re.findall(r'GWNUM FFT (\d+) exponent (\d+)', merged) == re.findall(
            r'GWNUM FFT (\d+) exponent (\d+)', ranged), merged
        single = run('single_exponent', f'gwnum,length=4K,exp=65001,{timing}')
        assert 'GWNUM FFT 4096 exponent 65001' in single, single
        run('reversed_range', f'gwnum,exp=50000-5000,{timing}', error='GWNUM tune exponent range')
        run('range_with_length', f'gwnum,exp=5000-50000,length=4K,{timing}', error='without length')
        assert not (case / 'default.toml').exists()
        table = tomllib.loads((case / 'selected.toml').read_text(encoding='utf-8-sig'))['cpu_gwnum_fft']
        columns, *rows = table['matrix']
        assert set(lengths.items()) <= {(row[columns.index('fft_length')], row[columns.index('exponent')])
                                        for row in rows}
    print('PASS GWNUM FFT tune quoting, worker selection, exponent range and exact length', flush=True)


if __name__ == '__main__':
    main()
