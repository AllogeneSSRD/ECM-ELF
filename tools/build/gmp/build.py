"""Build the stock Windows x64 Fat GMP SDK from a verified upstream release."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT = ROOT / 'third_party/gmp-fat/dist'
ARCHIVE = 'gmp-6.3.0.tar.xz'
SHA512 = ('e85a0dab5195889948a3462189f0e0598d331d3457612e2d3350799dba2e2443'
          '16d256f8161df5219538eb003e4b5343f989aaa00f96321559063ed8c8f29fd2')
RECIPE = ('build.py', 'configure.sh', 'windows.patch', 'exports.def', 'VCPKG-LICENSE.txt')
PRODUCTS = ('include/gmp.h', 'lib/gmp.lib', 'bin/gmp-10.dll')
NOTICES = ('COPYING.LESSERv3', 'COPYINGv3', 'COPYINGv2', 'README')
MANIFEST = 'share/gmp/fat.json'


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def identity(prefix):
    share = prefix / 'share/gmp'
    if hashlib.sha512((share / ARCHIVE).read_bytes()).hexdigest() != SHA512:
        raise ValueError('Incorrect GMP 6.3.0 source archive')
    return dict(profile='windows-x64-fat-msvc-clang', version='6.3.0', source_sha512=SHA512,
                recipe={name: digest(HERE / name) for name in RECIPE},
                files={name: digest(prefix / name) for name in PRODUCTS},
                notices={name: digest(share / name) for name in NOTICES})


def verify(prefix):
    if json.loads((prefix / MANIFEST).read_text(encoding='utf-8')) != identity(prefix):
        raise ValueError(f'Fat GMP inputs changed in {prefix}. Rebuild with tools/build/gmp/build.py --rebuild')


def compile_library(src, obj, msys):
    """Use the configured translation units, including the generated Fat entry points."""
    mpn = obj / 'mpn'
    flags = ['/nologo', '/O2', '/MD', '/Gy', '/utf-8', '/c', '/DHAVE_CONFIG_H',
             '/D__GMP_WITHIN_GMP', '/DNDEBUG', '/DDLL_EXPORT', '/DPIC', '/I', obj, '/I', src]
    objects = []

    def assemble(file):
        asm = file.with_suffix('.s')
        with asm.open('wb') as out:
            subprocess.run([msys / 'usr/bin/m4.exe', '-DPIC', '-DDLL_EXPORT',
                            '-DOPERATION_' + file.stem, file.name], cwd=mpn, stdout=out, check=True)
        subprocess.run(['clang.exe', '--target=x86_64-pc-windows-msvc', '-c', asm.name,
                        '-o', file.stem + '.obj'], cwd=mpn, check=True)
        return file.with_suffix('.obj')

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        asm_objects = pool.map(assemble, sorted(mpn.glob('*.asm')))
        for name in ('', 'mpz', 'mpn', 'mpq', 'mpf', 'printf', 'scanf', 'rand'):
            target = obj / 'objs' / (name or 'base')
            target.mkdir(parents=True)
            make = (obj / name / 'Makefile').read_text(encoding='utf-8').replace('\\\n', ' ')
            if name == 'mpn':
                units = sorted(mpn.glob('*.c'))
                expected = re.search(r'(?m)^OFILES = (.+)', make)[1].replace('$U', '').split()
                actual = {f.stem for f in units + list(mpn.glob('*.asm'))}
                if actual != {Path(x).stem for x in expected} | {'fib_table', 'mp_bases'}:
                    raise ValueError('Configured GMP units do not match the generated sources')
            else:
                names = re.search(r'(?m)^am_lib\w+_la_OBJECTS = (.+)', make)[1].split()
                if not name:
                    names.append(re.search(r'(?m)^TAL_OBJECT = (.+)', make)[1])
                units = [src / name / (Path(x).stem + '.c') for x in names]
            for unit in units:
                # GMP selects operations at compile time, even when sharing a source file.
                define = f'#define OPERATION_{unit.stem} 1\n' if name == 'mpn' else ''
                (target / unit.name).write_text(define + f'#include "{unit.as_posix()}"\n', encoding='utf-8')
                objects.append(target / unit.with_suffix('.obj').name)
            subprocess.run(['cl.exe', '/MP8', *flags, '/I', src / name, '/I', mpn,
                            *(u.name for u in units)], cwd=target, check=True)
        objects.extend(asm_objects)
    (obj / 'link.rsp').write_text('\n'.join(str(p.relative_to(obj)) for p in objects), encoding='ascii')
    subprocess.run(['link.exe', '/nologo', '/DLL', '/MACHINE:X64', '/OPT:REF', '/OPT:ICF',
                    '/DEF:' + str(HERE / 'exports.def'), '/OUT:gmp-10.dll', '/IMPLIB:gmp.lib',
                    '/MAP:gmp.map', '@link.rsp'], cwd=obj, check=True)


def build(prefix, archive, msys):
    if hashlib.sha512(archive.read_bytes()).hexdigest() != SHA512:
        raise ValueError(f'GMP source SHA512 mismatch: {archive}')
    prefix.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='build-', dir=prefix.parent))
    (work / '.gitignore').write_bytes(b'*\n')
    print('Fat GMP workspace:', work, flush=True)
    src, obj, tmp = work / 'src', work / 'obj', work / 'tmp'
    obj.mkdir()
    tmp.mkdir()
    with tarfile.open(archive) as tar:
        tar.extractall(work, filter='data')
    (work / 'gmp-6.3.0').rename(src)
    os.environ.update(TEMP=str(tmp), TMP=str(tmp), HOME=str(tmp), GIT_CEILING_DIRECTORIES=str(work))
    os.environ['PATH'] += os.pathsep + str(msys / 'usr/share/automake-1.16') + os.pathsep + str(msys / 'usr/bin')
    subprocess.run(['git.exe', '-c', 'core.autocrlf=false', 'apply', '--no-index',
                    '--whitespace=nowarn', HERE / 'windows.patch'], cwd=src, check=True)
    shutil.copyfile(HERE / 'configure.sh', work / 'configure.sh')
    subprocess.run([msys / 'usr/bin/bash.exe', '--noprofile', '--norc', '../configure.sh'], cwd=obj, check=True)
    compile_library(src, obj, msys)
    stage = work / 'dist'
    for name in PRODUCTS:
        (stage / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(obj / Path(name).name, stage / name)
    share = stage / 'share/gmp'
    share.mkdir(parents=True)
    for name in NOTICES:
        shutil.copyfile(src / name, share / name)
    shutil.copyfile(archive, share / ARCHIVE)
    (stage / MANIFEST).write_text(json.dumps(identity(stage), indent=2), encoding='utf-8')
    verify(stage)
    previous = work / 'previous'
    if prefix.exists():
        prefix.rename(previous)
    try:
        stage.rename(prefix)
    except OSError:
        if previous.exists():
            previous.rename(prefix)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prefix', type=Path, default=DEFAULT)
    p.add_argument('--archive', type=Path)
    p.add_argument('--msys', type=Path, default=os.environ.get('MSYS_ROOT'))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--rebuild', action='store_true')
    mode.add_argument('--verify', action='store_true')
    args = p.parse_args()
    prefix = args.prefix.resolve()
    if args.verify or (prefix.exists() and not args.rebuild):
        verify(prefix)
        return
    if prefix.exists() and not (prefix / MANIFEST).is_file():
        p.error('Refusing to replace an unrelated prefix')
    roots = [Path(os.environ[key]) for key in ('VCPKG_ROOT', 'VCPKG_INSTALLATION_ROOT') if os.getenv(key)]
    roots.append(ROOT.parent / 'vcpkg')
    archives = [ROOT / 'third_party/gmp' / ARCHIVE, prefix / 'share/gmp' / ARCHIVE]
    archives.extend(r / 'downloads' / ARCHIVE for r in roots)
    archive = args.archive or next((f for f in archives if f.is_file()), None)
    msys = args.msys or next((d for r in roots for d in sorted((r / 'downloads/tools/msys2').glob('*'))
                              if (d / 'usr/bin/autoreconf-2.71').is_file()), None)
    if not archive or not msys:
        p.error('Provide --archive gmp-6.3.0.tar.xz and --msys <MSYS2 root with autotools 2.71>')
    for tool in ['cl.exe', 'link.exe', 'clang.exe', 'git.exe']:
        if not shutil.which(tool):
            p.error(f'Missing {tool}. Run in x64 Native Tools with Visual Studio LLVM.')
    build(prefix, archive.resolve(), msys.resolve())
    print('Fat GMP installed:', prefix)


if __name__ == '__main__':
    main()
