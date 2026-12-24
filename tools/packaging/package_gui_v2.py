"""Produce an independent GUI-only candidate; never overwrite an output directory."""
import argparse,hashlib,json,re,shutil,subprocess,zipfile
from pathlib import Path
from gmp_payload import distribution
ROOT=Path(__file__).resolve().parents[2]
LAYOUT=json.loads((ROOT/'config/resource_layout.json').read_text(encoding='utf-8'))
CONFIG_REFERENCES=('ECM_TOML_REFERENCE.en.md','ECM_TOML_REFERENCE.zh-CN.md')
def main():
    p=argparse.ArgumentParser();p.add_argument('--exe',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();exe=a.exe.resolve();out=a.out.resolve()
    assert not out.exists(),'Use a fresh package output directory'
    banner=subprocess.check_output([str(exe),'--version']).decode();match=re.search(r'\b\d+\.\d+\.\d+\b',banner);assert match,banner
    version=match[0];package=out/f'ECM-ELF-GUI-v2-{version}';package.mkdir(parents=True)
    shutil.copy2(exe,package/'ecm_gui_v2.exe')
    assets=package/LAYOUT['gui_assets']
    assets.mkdir(parents=True)
    source_assets=ROOT/'assets/gui_v2'
    for name in ['pet_ely.png','pet_ely.json','CLASSIC-ELY-NOTICE.md','ELYTerminal-LICENSE.txt']:
        shutil.copy2(source_assets/name,assets/name)
    skin_catalog=json.loads((source_assets/'skins/manifest.json').read_text(encoding='utf-8'))
    for skin in skin_catalog['skins']:
        atlas=source_assets/skin['atlas']
        for source in (atlas,atlas.with_suffix('.json')):
            shutil.copy2(source,assets/source.name)
    shutil.copy2(source_assets/'skins/README.md',assets/'ELY-skins-NOTICE.md')
    build_identity=exe.with_name('gui_v2_build_manifest.json');identity=json.loads(build_identity.read_text(encoding='utf-8-sig'))
    assert identity['exe_sha256']==hashlib.sha256(exe.read_bytes()).hexdigest(),'Build manifest does not match executable'
    assert identity.get('group_order_embedded'),'Build must include self-hosted Group Order analysis'
    for name,key in [('ecm_diagnostics_host.exe','diagnostics_host_sha256'),('gmp-10.dll','group_order_runtime_sha256')]:
        dependency=exe.with_name(name)
        assert hashlib.sha256(dependency.read_bytes()).hexdigest()==identity[key],f'Build manifest does not match {name}'
        shutil.copy2(dependency,package/name)
    shutil.copy2(build_identity,package/'build-manifest.json')
    pari_source=exe.parent/LAYOUT['pari']
    pari_target=package/LAYOUT['pari']
    pari=pari_source/'libpari.dll'
    local_pari=pari.is_file()
    assert local_pari==identity.get('native_pari_enabled',False),'Build identity does not match the local PARI runtime'
    if local_pari:
        pari_target.mkdir(parents=True)
        assert hashlib.sha256(pari.read_bytes()).hexdigest()==identity['native_pari_sha256']
        provenance=json.loads((pari_source/'provenance.json').read_text())
        assert hashlib.sha256(pari.read_bytes()).hexdigest()==provenance['sha256']['runtime/libpari.dll']
        shutil.copy2(pari,pari_target/'libpari.dll');shutil.copy2(pari_source/'provenance.json',pari_target/'provenance.json')
        shutil.copytree(pari_source/'data',pari_target/'data')
        for key,digest in provenance['sha256'].items():
            if key.startswith('data/'):
                assert hashlib.sha256((pari_target/'data'/key[5:]).read_bytes()).hexdigest()==digest,key
    languages=Path(LAYOUT['localization'])/'v2'
    shutil.copytree(exe.parent/languages,package/languages)
    licenses=package/'licenses';licenses.mkdir()
    for name in ('libssl-3-x64.dll','libcrypto-3-x64.dll','licenses/OpenSSL.txt'):
        dependency=exe.parent/name
        assert hashlib.sha256(dependency.read_bytes()).hexdigest()==identity['worker_tls_files_sha256'][name],f'Build manifest does not match {name}'
        shutil.copy2(dependency,package/name)
    sources={
        'ECM-ELF-LICENSE.txt':'LICENSE',
        'ImGui-MIT.txt':'third_party/imgui/LICENSE.txt','Volk-MIT.txt':'third_party/gui_v2_vulkan/volk/LICENSE.md',
        'Vulkan-Headers-LICENSE.md':'third_party/gui_v2_vulkan/LICENSE.md','Vulkan-Headers-Apache-2.0.txt':'third_party/gui_v2_vulkan/LICENSES/Apache-2.0.txt',
        'Vulkan-Headers-MIT.txt':'third_party/gui_v2_vulkan/LICENSES/MIT.txt','Ely-Pet-MIT.txt':'third_party/gui_v2_pet/LICENSE',
        'Ely-Pet-NOTICE.md':'third_party/gui_v2_pet/README.md','Ely-Design-NOTICE.md':'src/gui/v2/ui/NOTICE.md',
        'Vulkan-provenance.json':'third_party/gui_v2_vulkan/provenance.json','Vulkan-NOTICE.md':'third_party/gui_v2_vulkan/README.md',
        'acquire-before-use.patch':'third_party/imgui_vulkan/acquire-before-use.patch',
        'GMP-NOTICE.md':'src/gui/v2/GROUP_ORDER_DEPENDENCY.md'}
    for name,source in sources.items():shutil.copy2(ROOT/source,licenses/name)
    if local_pari:
        shutil.copy2(ROOT/'third_party/pari-2.17.3/COPYING',licenses/'PARI-GPL-2.0.txt')
        shutil.copy2(ROOT/'src/gui/v2/GROUP_ORDER_DEPENDENCY.md',licenses/'PARI-NOTICE.md')
    (package/'docs').mkdir();shutil.copy2(ROOT/'docs/usage/GUI_V2.md',package/'docs/GUI_V2.md')
    shutil.copy2(ROOT/'config/ecm.readme.toml',package/'ecm.readme.toml')
    (package/LAYOUT['example']).mkdir(parents=True,exist_ok=True)
    for name, source in LAYOUT['example_files'].items():
        shutil.copy2(ROOT/source,package/LAYOUT['example']/name)
    for filename in CONFIG_REFERENCES:
        shutil.copy2(ROOT/'docs'/filename,package/filename)
    # Keep the standalone target rebuildable alongside the binary, without private
    # ignored workflow/evidence files or the large compute SDK dependencies.
    roots=['src/gui/v2','src/gui/shared','src/gui/legacy',
           'src/platform/generated','src/io','include/ecm','third_party/imgui',
           'third_party/imgui_vulkan','third_party/gui_v2_vulkan','third_party/gui_v2_pet',
           'assets/gui_v2','test/gui/legacy','test/gui/v2','tools/gen','tools/build','config',
           'LICENSE','docs/usage/GUI_V2.md']
    tracked=subprocess.check_output(['git','ls-files','-z','--',*roots],cwd=ROOT).decode().split('\0')
    deleted=subprocess.check_output(['git','ls-files','--deleted','-z','--',*roots],cwd=ROOT).decode().split('\0')
    selected=set(tracked)-set(deleted)-{""}
    # Include newly moved GUI test sources before the migration is committed.
    # Keep runtime logs, scratch directories and ignored files out of the archive.
    pending=subprocess.check_output(['git','ls-files','-z','--others','--exclude-standard',
        '--','test/gui'],cwd=ROOT).decode().split('\0')
    selected.update(n for n in pending if Path(n).suffix in {'.cpp','.h','.py','.ps1','.cjs','.bat','.json'}
                    and not any(p.startswith('_') for p in Path(n).parts[1:-1]))
    selected.update(f'docs/{filename}' for filename in CONFIG_REFERENCES)
    selected.update(LAYOUT['example_files'].values())
    selected.update(('config/ecm.cpu.default', 'config/ecm.gpu.default', 'config/ecm.readme.toml'))
    # This is a local working-tree snapshot, not an export of HEAD. Include the
    # exact frozen build inputs even when optional art is deliberately ignored.
    selected.update(identity['source_catalog_sha256'])
    gmp_sources,gmp_licenses=distribution(identity['gmp_root'])
    if hashlib.sha256((Path(identity['gmp_root'])/'bin/gmp-10.dll').read_bytes()).hexdigest()!=identity['group_order_runtime_sha256']:
        raise ValueError('GUI Fat GMP runtime differs from its source prefix')
    for path,name in gmp_licenses:shutil.copy2(path,licenses/name)
    for name,digest in identity['source_catalog_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,f'Build input changed after compilation: {name}'
    # The original pinned core is intentionally an ignored local dependency in
    # this repository; include only its public source/header/license files.
    for folder in [ROOT/'third_party/imgui',ROOT/'third_party/imgui/backends']:
        for path in folder.iterdir():
            if path.is_file() and (path.suffix in ['.h','.cpp'] or path.name=='LICENSE.txt'):
                selected.add(path.relative_to(ROOT).as_posix())
    selected.update(['config/resource_layout.json','tools/build/internal/resource_layout.cmake','src/gui/v2/app.manifest','tools/packaging/package_gui_v2.py','test/diagnostics/diagnostics_probe.cpp',
                     'tools/build/package_gui_v2.ps1','tools/packaging/diagnostics_runtime.py','tools/build/internal/build_diagnostics.ps1','test/gui/v2/test_package.py','test/gui/v2/portable_runtime.py','test/gui/v2/test_host.py'])
    # test_pm1_progress imports the Stage1 fixture and its process helpers.
    selected.update(['test/stage1/test_pm1_stage1_extend.py', 'test/stage1/stage1_worker.py',
                     'test/support/stage_cli.py'])
    selected.update(['test/gui/v2/group_order_test.cpp','test/gui/v2/test_group_order.py','test/gui/v2/test_workspace_policy.py',
                     'test/gui/v2/test_native_order.py','test/gui/v2/test_embedded_order.py','tools/build/internal/prepare_gui_v2_pari.py',
                     'test/gui/v2/native_order_timeout_fixture.cpp',
                     'test/gui/v2/test_group_order_backend.py','test/gui/v2/pet_behavior_test.cpp',
                     'test/gui/v2/test_pet_runtime.py','test/build/native/build_pet_behavior.ps1',
                     'test/diagnostics/group_order_probe.cpp'])
    selected.update(['.gitattributes','config/gui_v2_pet_skins.generated.json',
                     'config/gui_v2_localization_aliases.json','config/gui_v2_localization.generated.json','tools/gen/generate_gui_v2_localization.py',
                     'test/gui/v2/language_probe.py','test/gui/v2/test_localization_files.py',
                     'assets/gui_v2/CLASSIC-ELY-NOTICE.md','assets/gui_v2/ELYTerminal-LICENSE.txt',
                     'tools/gen/generate_gui_v2_pet_skins.py','tools/gen/render_ely_skins_preview.py',
                     'test/gui/v2/test_pet_skins.py','test/gui/v2/test_web_assets.cjs',
                     'test/gui/v2/test_startup_dispatch.py','test/gui/v2/test_presentation.py','test/gui/v2/test_font_exit.py','test/gui/v2/test_font_offsets.py','test/gui/v2/test_settings_window.py','test/gui/v2/test_table_typography.py','test/gui/v2/test_gpu_page.py','test/gui/v2/test_navigation.py','docs/web/ely-skins-20261022.html',
                     'docs/development/ELY_SKINS_DRAFT.md'])
    source_dir=package/'source';source_dir.mkdir();source_archive=source_dir/f'ECM-ELF-GUI-v2-{version}-source.zip'
    with zipfile.ZipFile(source_archive,'w',zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(selected):archive.write(ROOT/name,'ECM-ELF-GUI-v2-source/'+name)
        for path,name in gmp_sources:
            if name not in selected:archive.write(path,'ECM-ELF-GUI-v2-source/'+name)
        archive.writestr('ECM-ELF-GUI-v2-source/SOURCE_IDENTITY.json',json.dumps(identity,indent=2))
    readme=f'''ECM-ELF GUI v2 {version} - independent Windows x64 candidate

Run ecm_gui_v2.exe and choose a workflow in Settings, or:
  ecm_gui_v2.exe --config "D:\\workflow\\ecm.toml"

Requirements: Windows 10/11 x64, Direct3D 11 driver (system WARP fallback),
Microsoft Visual C++ x64 runtime matching the MSVC build. No development SDK,
validation layer, Electron or browser runtime is required.

OpenSSL libraries and their license are included for optional Worker HTTPS.
An enabled Worker web service defaults to HTTP. See docs/GUI_V2.md for browser
access and HTTPS certificate configuration.

This GUI-only package contains no compute worker and never replaces ecm_gui.exe.
Group Order Factor defaults to the shared PARI DLL engine, with external GP
as fallback. Analysis and PARI requests run in cancellable child instances of
ecm_gui_v2.exe, using gmp-10.dll, resource/pari/libpari.dll and resource/pari/data/ without gp.exe
or a configured GP path. The original GMP algorithm is explicit-only. Native analysis has a five-second process deadline
and preserves atomic checkpoints on timeout. PARI source archive, configured
headers and matching data are in source/; license and identity are in licenses/
and resource/pari/provenance.json. The external GP executable is optional and installed
separately. This local
Fat GMP selects the implementation at runtime on Windows x64.
Its corresponding source and build configuration are in source/, and licenses
and dependency identity are in licenses/ and build-manifest.json.
Install updated Stage1/Stage2 workers separately, with their original dependencies
and complete GPU tiers. Do NOT ship the small-tier acceptance workers as a release.
Workers must report ECM_QUEUE_OWNER=1 for --gui-queue-protocol. An unchanged old
GUI participates in mutual exclusion only when it uses those updated workers.

Pet is optional and off by default. Enable in Settings or pass --pet.
Choose ELY skin in Settings, or --pet --pet-skin miss_pink_elf,
--pet --pet-skin herrscher_of_human_ego, or --pet --pet-skin hi_love_elf.
Skin PNGs are external files in resource/gui/assets/ beside the executable, not embedded.
Copy or replace a registered atlas and restart; see docs/GUI_V2.md for format.
Additional unregistered names/IDs still require a rebuilt skin registry.
GUI preferences and worker paths are stored in the [gui] section of the selected ecm.toml.
UI translations are external UTF-8 XML files under localization/v2/.
Edit english.xml/chineseSimplified.xml and use Language > Reload localization.
The options.*.xml files are generated from the configuration schema.
Use --diagnostics to choose a writable log path if the current directory is read-only.
See ecm.readme.toml for all options and example/ecm.example.toml for a commented template.
Copy example/ecm.cpu.toml or example/ecm.gpu.toml to ecm.toml
for a new workflow with one worker. Copy selected lines from example/worktodo.txt
to your own queue. Keep existing workflows when upgrading.

System fonts, Vulkan loader/driver and Microsoft runtime are not redistributed.
Licenses and exact dependency provenance are included under licenses/.
The source/ archive contains the standalone GUI target, matching dependencies,
asset source and build scripts. Extract it and run tools/build/build_gui_v2.bat
inside ECM-ELF-GUI-v2-source to rebuild. Fat GMP requires MSVC, Clang, Git, Python and MSYS2 autotools.
This local snapshot includes uncommitted work and deliberately untracked art;
the source_head field identifies only the base Git commit. Nothing is uploaded.
See docs/GUI_V2.md for controls and boundaries. Candidate qualification is local;
different physical DPI/real IME/controlled co-load/total VRAM and a separate clean
machine are not implied by a clean-directory smoke test.

DX11 is the default renderer and does not load a Vulkan runtime. This candidate's
bounded RTX 4070 Ti dual-screen drag/resize/minimize test had no user-observed
freeze. This is not a long-term or cross-device stability guarantee.
Use --renderer vulkan only for explicit diagnosis; that optional path requires
Vulkan 1.1 and has an unresolved desktop-image freeze during panel dragging.
Clean Vulkan validation and CPU timings do not qualify actual desktop refresh.
'''
    (package/'README.txt').write_text(readme,encoding='utf-8')
    files={p.relative_to(package).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(package.rglob('*')) if p.is_file()}
    manifest=dict(kind='independent-gui-only-candidate',resource_layout=LAYOUT,version=version,source_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip(),source_has_uncommitted_changes=bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT)),includes_local_untracked_assets=True,files_sha256=files,worker_protocol_required=1,development_sdk_required=False,default_renderer='dx11',optional_renderer='vulkan',pet_skins=['classic']+[skin['id'] for skin in skin_catalog['skins']],system_requirements=['Windows x64','Direct3D 11 driver or system WARP','MSVC x64 runtime','Windows x64 Fat GMP 6.3.0'],optional_vulkan_requirement='Vulkan 1.1 loader/graphics/present/swapchain; desktop freeze unresolved',contains_compute_workers=False,group_order_embedded=True,pari_gp_redistributed=False,native_pari_library=local_pari,native_modulus_bits=192 if local_pari else None,native_deadline_ms=5000)
    (package/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');archive=out/(package.name+'.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(package.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(out))
    result=dict(package=str(package),archive=str(archive),archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=len(files)+1,exe_sha256=files['ecm_gui_v2.exe']);(out/'package-result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
