"""Check complete release directories/ZIPs and relocate them away from the SDK.

Runtime smoke uses only a private copy and empty queues. It
does not start compute workers, change clocks or touch the user's configuration.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tomllib
import zipfile

ROOT=Path(__file__).resolve().parents[2]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def verify(folder,expected):
    actual={p.relative_to(folder).as_posix():sha(p) for p in folder.rglob('*') if p.is_file()}
    if actual!=expected:raise ValueError('Release payload hash/membership mismatch')


def unified_payload(files):
    executables={name for name in files if name.lower().endswith('.exe')}
    assert executables=={'ecm.exe','ecm_gui_v2.exe','ecm_diagnostics_host.exe'}, executables
    required={'ecm_cuda.dll','ecm_opencl.dll','gwnum.dll','licenses/GWNUM-GIMPS.txt','licenses/PRPLL-GPL-3.0.txt'}
    assert required<=files.keys(), ('Missing unified payload',required-files.keys())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--static-only',action='store_true')
    args=parser.parse_args();root=args.release.resolve();manifest=read(args.manifest)
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    report=dict(complete=False,manifest_sha256=sha(args.manifest),collector_sha256=sha(__file__),profiles={},limitations=['Same Windows installation and graphics driver; not a clean OS or old-driver qualification'])
    def persist():(out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    stage2 = ('ecm_stage2.exe' if manifest['schema'] >= 4
              else 'ecm_cuda_stage2.exe')
    unified=manifest['schema']>=5
    # Earlier archives predate the resource directory and retain their own checks.
    relocated = 'resource_layout' in manifest
    kernels = 'resource/opencl/' if relocated else 'opencl_resources/'
    assets = 'resource/gui/assets' if relocated else 'assets'
    for profile,identity in manifest['profiles'].items():
        assert profile in ('cu11.8','cu12.6')
        if manifest['schema']>=2:
            directory=f'ecm-elf-{manifest["version"]}-{profile}'
            assert identity['directory']==directory
            assert identity['archive']==f'{directory}-win-x64.zip'
        else:directory=profile
        folder=root/directory;files=identity['files_sha256'];verify(folder,files)
        if unified:
            assert manifest['layout']=='backend-dll-v1'
            unified_payload(files)
        else:
            assert 'ecm_cuda.exe' in files and stage2 in files
        for name in ('ecm_gui_v2.exe','ecm_diagnostics_host.exe','gmp-10.dll','ecm.toml','worktodo.txt','source/release-source.zip'):
            assert name in files,('missing required payload',profile,name)
        layout = manifest.get('resource_layout', {})
        if 'ecm.example.toml' in layout.get('example_files', {}):
            assert files['ecm.readme.toml'] == sha(ROOT/'config/ecm.readme.toml')
            assert files['example/ecm.example.toml'] == sha(ROOT/'config/ecm.toml.example')
            assert 'ecm.toml.example' not in files and 'ecm.example.toml' not in files
        else:
            assert 'ecm.toml.example' in files, ('missing legacy example', profile)
        if 'example' in layout:
            assert manifest['resource_layout']['example'] == 'example'
            assert not any(name.startswith('resource/config/') for name in files)
            assert files['example/worktodo.txt'] == sha(ROOT/'config/worktodo.example.txt')
            assert not any(line.strip() and not line.lstrip().startswith(('#',';'))
                           for line in (folder/'worktodo.txt').read_text(encoding='utf-8-sig').splitlines())
            for hardware in ('cpu','gpu'):
                preset = f'example/ecm.{hardware}.toml'
                assert preset in files, ('missing workflow preset',profile,preset)
                config = tomllib.loads((folder/preset).read_text(encoding='utf-8'))
                assert config['shared']['worker_count'] == 1 and set(config['worker']) == {'1'}
                assert config['primenet'] == {'enabled':False} and not config['worker']['1']['autostart']
                assert config['stage1']['hardware'] == config['stage2']['hardware'] == hardware
            default = 'cpu' if unified else 'gpu'
            assert files['ecm.toml'] == sha(ROOT/f'config/ecm.{default}.default'), profile
        if manifest['schema']>=3:
            for name in ('ecm.exe','libcrypto-3-x64.dll','libssl-3-x64.dll','licenses/OpenSSL.txt'):assert name in files,('missing OpenCL payload',profile,name)
            assert any(name.startswith(kernels) for name in files),'Missing OpenCL resources'
            if not unified:assert identity['components']['opencl']['executable_sha256']==files['ecm.exe']
        if relocated:
            assert any(n.startswith('localization/v2/') for n in files)
            assert not any(n.startswith(('opencl_resources/', 'xdna/', 'assets/', 'pari-data/', 'resource/localization/'))
                           or n in ('pari-provenance.json', 'libpari.dll') for n in files)
            if unified:
                required = {'resource/pari/libpari.dll', 'resource/pari/data/seadata/sea0',
                            'resource/pari/provenance.json', 'resource/xdna/stage1/montgomery/worker.py'}
                assert required <= files.keys(), required - files.keys()
        assert sha(folder/'gmp-10.dll')==manifest['gmp_sha256']
        with zipfile.ZipFile(folder/'source/release-source.zip') as sources:
            assert not any(name.startswith('test/') and any(part.startswith('_') for part in Path(name).parts[1:-1]) for name in sources.namelist()),'Private test output inside source archive'
            assert 'tools/build/build_release.ps1' in sources.namelist()
            assert '.gitignore' in sources.namelist()
            if 'gmp_identity_sha256' in manifest:
                raw = sources.read('build-dependencies/gmp/fat.json')
                assert hashlib.sha256(raw).hexdigest() == manifest['gmp_identity_sha256']
                fat = json.loads(raw)
                assert fat['profile'] == 'windows-x64-fat-msvc-clang'
                assert fat['files']['bin/gmp-10.dll'] == manifest['gmp_sha256']
                archive_name = f"third_party/gmp/gmp-{fat['version']}.tar.xz"
                assert hashlib.sha512(sources.read(archive_name)).hexdigest() == fat['source_sha512']
                required = {'build.py','configure.sh','windows.patch','exports.def','VCPKG-LICENSE.txt'}
                assert required == fat['recipe'].keys()
                for name,digest in fat['recipe'].items():
                    member = 'tools/build/gmp/' + name
                    assert sources.namelist().count(member) == 1
                    assert hashlib.sha256(sources.read(member)).hexdigest() == digest
                for name,notice in [('GMP-LGPL-3.0.txt','COPYING.LESSERv3'),('GMP-GPL-3.0.txt','COPYINGv3')]:
                    assert files['licenses/'+name] == fat['notices'][notice]
                assert files['licenses/GMP-vcpkg-MIT.txt'] == fat['recipe']['VCPKG-LICENSE.txt']
            if unified:
                for original, packaged in (('third_party/prpll/LICENSE','licenses/PRPLL-GPL-3.0.txt'),
                                           ('.refactor/p95v3106b01.source/license.txt','licenses/GWNUM-GIMPS.txt')):
                    assert hashlib.sha256(sources.read(original)).hexdigest()==files[packaged]
        assert set(p.name for p in (folder/assets).iterdir())=={'pet_ely.png','pet_ely.json','CLASSIC-ELY-NOTICE.md','ELYTerminal-LICENSE.txt'}
        assert not any('manifest' in Path(name).name.lower() and name.endswith('.json') for name in files)
        archive=root/identity['archive'] if manifest['schema']>=2 else root/f'{root.name}-{profile}-win-x64.zip'
        assert sha(archive)==identity['archive_sha256']
        assert archive.with_suffix('.zip.sha256').read_text().split()[0]==sha(archive)
        with zipfile.ZipFile(archive) as value:
            assert set(value.namelist())=={directory+'/'+name for name in files}
            for name,digest in files.items():assert hashlib.sha256(value.read(directory+'/'+name)).hexdigest()==digest
        # Negative identity checks operate on expected metadata only, never on
        # the release directory or installed dependencies.
        bad=dict(files);bad['gmp-10.dll']='0'*64
        try:verify(folder,bad)
        except ValueError:pass
        else:raise AssertionError('Substituted GMP identity accepted')
        bad=dict(files);bad.pop('ecm_cuda.dll' if unified else stage2)
        try:verify(folder,bad)
        except ValueError:pass
        else:raise AssertionError('Incomplete worker membership accepted')
        record=dict(files=len(files),archive_sha256=sha(archive),negative_gmp_and_worker_checks=True)
        if not args.static_only:
            relocated=out/('portable space 中文 '+profile);shutil.copytree(folder,relocated)
            cwd=out/('unrelated '+profile);cwd.mkdir()
            env={k:v for k,v in os.environ.items() if not k.startswith(('ECM_','NTT_','CUDA_','VK_'))}
            env['PATH']=str(Path(os.environ['SystemRoot'])/'System32');env.pop('VULKAN_SDK',None)
            if unified:
                workers=[('ecm.exe','stage1','--version'),('ecm.exe','stage2','--target','cpu','--version')]
            else:
                names=('ecm.exe','ecm_cuda.exe',stage2) if manifest['schema']>=3 else ('ecm_cuda.exe',stage2)
                workers=[(name,'--version') for name in names]
            for worker,*options in workers:
                command=[str(relocated/worker),*options]
                proc=subprocess.run(command,cwd=cwd,env=env,capture_output=True,timeout=20)
                stdout=proc.stdout.decode(errors='replace')
                assert proc.returncode==0 and manifest['version'] in stdout,(profile,command,proc.returncode,proc.stderr)
                if unified and options[0]=='stage2':
                    assert 'GWNUM=31.6' in stdout,(profile,'CPU Stage2 GWNUM probe',stdout)
            request=cwd/'request.json';response=cwd/'response.json'
            request.write_text(json.dumps(dict(factor='1009',sigma='26',profile=0,backend=3,gp='')))
            proc=subprocess.run([str(relocated/'ecm_gui_v2.exe'),'--group-order',str(request),str(response)],cwd=cwd,env=env,capture_output=True,timeout=20)
            assert proc.returncode==0,(profile,'GMP helper',proc.stderr)
            order=read(response)
            assert order['status']=='complete' and order['backend']=='gmp' and order['group_computed'] and order['point_minimality'],order
            config=relocated/'ecm.toml';before=tomllib.loads(config.read_text(encoding='utf-8-sig'))
            queue=sha(relocated/'worktodo.txt')
            log=cwd/'gui.log';startup=subprocess.STARTUPINFO();startup.dwFlags=subprocess.STARTF_USESHOWWINDOW;startup.wShowWindow=0
            proc=subprocess.run([str(relocated/'ecm_gui_v2.exe'),'--frames','12','--no-nvml','--no-pet','--diagnostics',str(log)],cwd=cwd,env=env,startupinfo=startup,capture_output=True,timeout=30)
            assert proc.returncode==0,(profile,'GUI',proc.stderr)
            text=log.read_text(encoding='utf-8')
            assert 'frame: 1' in text and 'worker_processes=0' in text and 'config='+str(config) in text,text[-2000:]
            after=tomllib.loads(config.read_text(encoding='utf-8-sig'))
            gui_before,gui_after=before.pop('gui',{}),after.pop('gui',{})
            worker_before=before.get('worker',{}).get('1',{})
            worker_after=after.get('worker',{}).get('1',{})
            # The default worker persists its detected device name on first launch.
            if not worker_before.get('name') and 'name' in worker_after:
                detected_name=worker_after.pop('name')
                assert isinstance(detected_name,str) and detected_name.strip()
                if 'name' in worker_before:worker_after['name']=worker_before['name']
            assert before==after, (profile,'GUI changed worker configuration')
            assert sha(relocated/'worktodo.txt')==queue, (profile,'GUI changed worktodo')
            assert all(gui_before.get(key)==gui_after.get(key) for key in ('stage1_exe','stage2_exe'))
            record.update(relocated=str(relocated),path_only_system32=True,helper_status=order['status'],gui_no_workers=True)
        report['profiles'][profile]=record;persist();print('PASS bundle',profile,flush=True)
    report['complete']=True;persist()


if __name__=='__main__':main()
