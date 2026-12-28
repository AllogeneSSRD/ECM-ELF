"""Run registered ECM-ELF tests. See test/README.md for the scope of each group."""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'data/experiments/tests'
GROUPS = ('quick', 'standard', 'release')
PYTHON = (sys.executable, '-B')
PS = ('powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File')


@dataclass(frozen=True)
class Case:
    name: str
    group: str
    command: tuple
    requires: tuple = ()
    unittest: bool = False


# Only register commands with known arguments, side effects and isolation rules.
# Commands run in their own directory. {out} is a fresh, absent child path.
CASES = (
    Case('support.runner', 'quick', PYTHON + ('{root}/test/support/test_runner.py',), unittest=True),
    Case('architecture.boundaries', 'quick', PYTHON + (
        '{root}/test/architecture/test_main_flow_boundaries.py', '--output', '{out}')),
    Case('io.config.metadata', 'quick', PYTHON + (
        '{root}/test/io/test_ecm_config_bool_domains.py',), unittest=True),
    Case('io.config.migration', 'quick', PYTHON + (
        '{root}/test/io/test_ecm_config_migration.py',), unittest=True),
    Case('io.generated', 'quick', PYTHON + ('{root}/tools/gen/generate_ecm_config.py', '--check')),
    Case('gui.v2.state', 'quick', PYTHON + ('{root}/tools/gen/generate_gui_v2_state.py', '--check')),
    Case('gui.v2.localization', 'quick', PYTHON + (
        '{root}/tools/gen/generate_gui_v2_localization.py', '--check')),
    Case('gui.v3.assets', 'quick', PYTHON + (
        '{root}/test/gui/v3/test_assets.py', '--output', '{out}')),
    Case('application.cli', 'standard', PYTHON + (
        '{root}/test/application/test_stage_cli.py', '--smoke', '--bundle', '{bin}',
        '--output', '{out}'), ('windows', 'bin')),
    Case('gui.v2.prebuild', 'standard', PYTHON + (
        '{root}/test/gui/v2/test_gui_v2_prebuild.py',), ('windows', 'powershell'), True),
    Case('io.toml', 'standard', PS + ('{root}/test/io/test_ecm_toml.ps1', '-Build', '{build}'),
         ('windows', 'powershell', 'msvc')),
    Case('primenet.simulation', 'standard', PYTHON + (
        '{root}/test/primenet/test_primenet.py', '--exe', '{exe}'), ('bin',), True),
    Case('architecture.cuda', 'standard', PYTHON + (
        '{root}/test/backend/cuda/test_cuda_boundaries.py',), ('cmake',), True),
    Case('build.directories', 'standard', PS + (
        '{root}/test/build/test_build_directory.ps1', '-Output', '{out}'),
         ('windows', 'powershell', 'git')),
    Case('build.local.reuse', 'standard', PYTHON + (
        '{root}/test/build/test_local_build_output.py',), ('windows', 'powershell'), True),
    Case('build.defaults', 'manual', PS + (
        '{root}/test/build/test_build_output_defaults.ps1',), ('windows', 'powershell')),
    Case('build.cuda.identity', 'manual', PS + (
        '{root}/test/build/test_cuda_build_identity.ps1', '-Output', '{out}'),
         ('windows', 'powershell', 'cmake')),
    Case('packaging.contracts', 'standard', PYTHON + (
        '-m', 'unittest', 'discover', '-s', '{root}/test/packaging', '-p', 'test_*.py'),
         ('windows', 'powershell', 'git', 'cmake'), True),
    Case('packaging.bundle', 'release', PYTHON + (
        '{root}/test/packaging/test_release_bundle.py', '--release', '{release}',
        '--manifest', '{manifest}', '--static-only', '--output', '{out}'), ('package',)),
    Case('build.linux.identity', 'manual', PYTHON + (
        '{root}/test/build/test_linux_release_identity.py',), ('linux', 'cmake', 'make'), True),
    Case('io.worktodo.sections', 'manual', ('{native}/worktodo_sections_test.exe', '{root}/config/worktodo.example.txt'),
         ('windows', 'native-bin')),
    Case('gui.legacy.generator', 'manual', ('{native}/ecm_gui_gen_test.exe',),
         ('windows', 'native-bin')),
    Case('gui.legacy.log', 'manual', ('{native}/ecm_gui_log_parse_test.exe',),
         ('windows', 'native-bin')),
    Case('gui.legacy.results', 'manual', ('{native}/ecm_gui_results_test.exe', '{out}'),
         ('windows', 'native-bin')),
    Case('gui.legacy.controller', 'manual', ('{native}/ecm_gui_controller_test.exe', '{out}'),
         ('windows', 'native-bin')),
    Case('gui.v2.simulation', 'manual', (
        '{gui}/ecm_gui_v2_app_test.exe', '{out}', '{gui}/ecm_gui_v2_fake_worker.exe'),
         ('windows', 'gui-bin')),
    Case('gui.v2.desktop', 'manual', PYTHON + (
        '{root}/test/gui/v2/run_all.py', '--exe', '{gui}/ecm_gui_v2.exe',
        '--out', '{out}', '--no-pause'), ('windows', 'gui-bin', 'desktop')),
    Case('gui.v2.web', 'manual', (
        '{gui}/ecm_gui_v2_app_test.exe', '--worker-web', '{out}'), ('windows', 'gui-bin')),
    Case('gui.v3.service', 'manual', ('node', '{root}/test/gui/v3/browser.cjs',
        '{gui}/ecm_gui_v3.exe', '{out}', '--service', '{bin}'),
         ('windows', 'gui-v3-bin', 'gui-fake-worker', 'node', 'desktop')),
    Case('gui.v3.workflow', 'manual', ('node', '{root}/test/gui/v3/browser.cjs',
        '{gui}/ecm_gui_v3.exe', '{out}', '--workflow', '{bin}'),
         ('windows', 'gui-v3-bin', 'gui-fake-worker', 'node', 'desktop')),
    Case('gui.v3.desktop', 'manual', ('node', '{root}/test/gui/v3/browser.cjs',
        '{gui}/ecm_gui_v3.exe', '{out}', '--desktop'), ('windows', 'gui-v3-bin', 'node', 'desktop')),
    Case('gui.v3.window', 'manual', PYTHON + (
        '{root}/test/gui/v3/test_window.py', '--exe', '{gui}/ecm_gui_v3.exe', '--output', '{out}', '--drag'),
         ('windows', 'gui-v3-bin', 'desktop')),
    Case('gui.v3.browser', 'manual', ('node', '{root}/test/gui/v3/browser.cjs',
        '{gui}/ecm_gui_v3.exe', '{out}'), ('windows', 'gui-v3-bin', 'node', 'desktop')),
)


def select(names, requires=None, *, listing=False):
    chosen = {}
    for name in names:
        if name in GROUPS:
            groups = GROUPS[:GROUPS.index(name) + 1]
            matches = [case for case in CASES if case.group in groups]
        elif name == 'native':
            matches = [case for case in CASES if 'native-bin' in case.requires]
        else:
            matches = [case for case in CASES if case.name == name or
                       (case.name.startswith(name + '.') and (listing or case.group in GROUPS[:2]))]
        if not matches:
            raise ValueError(f'Unknown group or test: {name}')
        for case in matches:
            if not requires or requires in case.requires:
                chosen[case.name] = case
    return list(chosen.values())


def unavailable(case, paths):
    for requirement in case.requires:
        if requirement == 'windows' and os.name != 'nt':
            return 'Windows required'
        if requirement == 'linux' and sys.platform != 'linux':
            return 'Linux required'
        if requirement in ('powershell', 'git', 'cmake', 'make', 'node') and not shutil.which(requirement):
            return f'Missing program: {requirement}'
        if requirement == 'msvc' and not any(Path('C:/').glob(
                'Program Files*/Microsoft Visual Studio/*/*/VC/Auxiliary/Build/vcvars64.bat')):
            return 'Missing Visual Studio x64 C++ toolchain'
        if requirement == 'bin' and not paths['exe'].is_file():
            return f"Missing executable: {paths['exe']} (set --bin)"
        if requirement == 'bin' and os.name == 'nt':
            for name in ('gmp-10.dll', 'gwnum.dll'):
                if not (paths['bin']/name).is_file():
                    return f'Missing {name} (set --bin)'
        if requirement == 'native-bin' and not Path(case.command[0].format(**paths)).is_file():
            return f'Missing {Path(case.command[0]).name} (set --native-bin)'
        if requirement == 'gui-v3-bin' and not (paths['gui'] / 'ecm_gui_v3.exe').is_file():
            return 'Missing ecm_gui_v3.exe (set --gui-bin)'
        if requirement == 'gui-fake-worker' and not (paths['bin'] / 'ecm_gui_v2_fake_worker.exe').is_file():
            return 'Missing ecm_gui_v2_fake_worker.exe (set --bin)'
        if requirement == 'gui-bin':
            names = ['ecm_gui_v2_fake_worker.exe', 'ecm_gui_v2_app_test.exe']
            if 'desktop' in case.requires:
                names += ['ecm_gui_v2.exe', 'ecm_gui_v2_state_test.exe', 'ecm_gui_v2_owner_probe.exe']
            for name in names:
                if not (paths['gui'] / name).is_file():
                    return f'Missing {name} (set --gui-bin)'
        if requirement == 'package':
            if not paths['release'] or not paths['release'].is_dir():
                return 'Missing --release-dir'
            if not paths['manifest'] or not paths['manifest'].is_file():
                return 'Missing --manifest'
            identity = json.loads(paths['manifest'].read_text(encoding='utf-8-sig'))
            if not isinstance(identity, dict) or not identity.get('profiles'):
                raise ValueError('Invalid release manifest or empty profile list')
            version = (ROOT/'include/ecm/platform/program_version.h').read_text(encoding='utf-8')
            current = re.search(r'version\[\]\s*=\s*"([0-9.]+)"', version)
            if not current or identity.get('version') != current[1]:
                return 'Release manifest does not match current program version'
            if not any(paths['release'].glob('ecm-elf-*-win-x64.zip')):
                return 'Missing release ZIPs in --release-dir'
    return ''


def invoke(command, work, timeout):
    # The original exit code and unmodified stdout/stderr remain available.
    env = os.environ.copy()
    env.pop('PYTHONOPTIMIZE', None)
    if os.name == 'nt':
        # Don't pass PowerShell 7 module paths to Windows PowerShell.
        env['PSMODULEPATH'] = str(Path(env['SYSTEMROOT']) / 'System32/WindowsPowerShell/v1.0/Modules')
    env.update(TMP=str(work), TEMP=str(work), TMPDIR=str(work), PYTHONDONTWRITEBYTECODE='1')
    with (work/'stdout.log').open('wb') as out, (work/'stderr.log').open('wb') as err:
        proc = subprocess.Popen(command, cwd=work, stdin=subprocess.DEVNULL, stdout=out,
                                stderr=err, env=env, start_new_session=os.name != 'nt')
        try:
            return proc.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            if proc.poll() is None:
                if os.name == 'nt':
                    subprocess.run(['taskkill.exe', '/PID', str(proc.pid), '/T', '/F'],
                                   stdout=err, stderr=err, timeout=30)
                else:
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)
            raise


def run_case(case, work, paths, args):
    if args.offline and 'network' in case.requires:
        return 'SKIP', 'Excluded by --offline'
    if args.headless and 'desktop' in case.requires:
        return 'SKIP', 'Excluded by --headless'
    if 'desktop' in case.requires and case.name not in args.targets:
        return 'SKIP', f'Explicitly select {case.name} to open windows'
    reason = unavailable(case, paths)
    if reason:
        return 'BLOCKED', reason
    if 'msvc' in case.requires:
        for path in (ROOT/'build_local', ROOT/'build_local/tests', paths['build']):
            path.mkdir(exist_ok=True)
            ignore = path/'.gitignore'
            if not ignore.exists():
                ignore.write_bytes(b'*\n')
    command = [word.format(out=work/'result', **paths) for word in case.command]
    if case.unittest:
        command += ['-v']
        if args.match:
            command += ['-k', args.match]
    code = invoke(command, work, args.timeout)
    if case.unittest and code == 5:
        return 'ERROR', 'No unittest cases ran'
    if code:
        return 'FAIL', f'Exit {code}'
    if case.unittest:
        log = (work/'stderr.log').read_text(encoding='utf-8', errors='replace')
        count = re.search(r'^Ran (\d+) tests? in ', log, re.M)
        if not count or count[1] == '0':
            return 'ERROR', 'No unittest cases ran'
        if re.search(r'^OK \(.*skipped=', log, re.M):
            return 'SKIP', 'One or more unittest cases skipped'
        return 'PASS', f'{count[1]} tests'
    if 'package' in case.requires:
        report = json.loads((work/'result/result.json').read_text(encoding='utf-8'))
        if not report.get('complete') or not report.get('profiles'):
            return 'FAIL', 'No release profiles verified'
    return 'PASS', ''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('targets', nargs='*', help='quick (default), standard, release, native, domain or test ID')
    parser.add_argument('--list', action='store_true', help='List registered tasks without running them')
    parser.add_argument('--failed', action='store_true', help='Retry all incomplete tasks from the last run')
    parser.add_argument('--match', help='unittest -k pattern for a single task')
    parser.add_argument('--requires', help='Filter by one requirement')
    parser.add_argument('--offline', action='store_true', help='Skip tasks marked as requiring a network')
    parser.add_argument('--headless', action='store_true', help='Skip tasks requiring desktop interaction')
    parser.add_argument('--timeout', type=int, default=600, help='Seconds per task')
    parser.add_argument('--bin', type=Path, default=ROOT/'build_local/bin',
                        help='Installed host directory (defaults to build_local/bin)')
    parser.add_argument('--gui-bin', type=Path, help='GUI v2 helpers or GUI v3 host directory (defaults to --bin)')
    parser.add_argument('--native-bin', type=Path, default=ROOT/'build_local/test-system',
                        help='Native test directory (defaults to build_local/test-system)')
    parser.add_argument('--release-dir', type=Path, help='Release directories and ZIP archive location')
    parser.add_argument('--manifest', type=Path, help='Corresponding package-manifest.json')
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('--timeout must be positive')
    names = args.targets or ['quick']
    if args.failed:
        if args.targets:
            parser.error('--failed cannot be combined with targets')
        last = max(REPORTS.glob('*/summary.json'), key=lambda p: p.stat().st_mtime_ns, default=None)
        if not last:
            parser.error('No previous report')
        report = json.loads(last.read_text(encoding='utf-8'))
        names = [row['name'] for row in report['results'] if row['status'] != 'PASS']
        args.match = args.match or report.get('match')
        if not names:
            print('No failed or incomplete tests')
            return 0
    elif args.list and not args.targets:
        names = [case.name for case in CASES]
    try:
        cases = select(names, args.requires, listing=args.list)
    except ValueError as exc:
        parser.error(str(exc))
    if not cases:
        parser.error('No tests selected')
    if args.match and (len(cases) != 1 or not cases[0].unittest):
        parser.error('--match requires one unittest task')
    if args.list:
        for case in cases:
            print(f'{case.name:28} {case.group:10} {" ".join(case.requires)}'.rstrip())
        return 0
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-')
    REPORTS.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=stamp, dir=REPORTS))
    paths = dict(root=ROOT, bin=args.bin.resolve(), native=args.native_bin.resolve(),
                 exe=args.bin.resolve()/('ecm.exe' if os.name == 'nt' else 'ecm'),
                 build=ROOT/'build_local/tests'/folder.name, gui=(args.gui_bin or args.bin).resolve(),
                 release=args.release_dir and args.release_dir.resolve(),
                 manifest=args.manifest and args.manifest.resolve())
    print(f'Report: {folder}', flush=True)
    results = []
    for case in cases:
        start = time.monotonic()
        work = folder/case.name
        work.mkdir()
        try:
            status, reason = run_case(case, work, paths, args)
        except subprocess.TimeoutExpired:
            status, reason = 'TIMEOUT', f'{args.timeout}s'
        except (OSError, ValueError) as exc:
            status, reason = 'ERROR', str(exc)
        seconds = round(time.monotonic()-start, 2)
        results.append(dict(name=case.name, status=status, seconds=seconds, detail=reason))
        print(f'{status:8} {case.name} ({seconds}s) {reason}'.rstrip(), flush=True)
    passed = sum(row['status'] == 'PASS' for row in results)
    summary = dict(targets=names, match=args.match, requires=args.requires, offline=args.offline,
                   headless=args.headless, timeout=args.timeout, python=sys.version, platform=sys.platform,
                   paths={k: str(v) for k, v in paths.items() if v},
                   results=results, passed=passed, total=len(results))
    (folder/'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f'{passed}/{len(results)} passed')
    return int(passed != len(results))


if __name__ == '__main__':
    sys.exit(main())
