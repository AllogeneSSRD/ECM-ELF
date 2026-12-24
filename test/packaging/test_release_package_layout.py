"""Exercise release assembly, ZIP roots and BAT dispatch without CUDA builds."""
import json
from collections import Counter
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/packaging'))
import package_release as packaging


class ReleaseLayout(unittest.TestCase):
    stage1_labels=('edwards_2560','mont0_2560','mont2_2560','mont3_2560',
                   'prac_standard_2560_tpi16','prac_alternate_2560_tpi32')
    nvrtc_files={
        'cu11.8': ('nvrtc64_112_0.dll','nvrtc-builtins64_118.dll'),
        'cu12.6': ('nvrtc64_120_0.dll','nvrtc-builtins64_126.dll'),
    }

    def setUp(self):
        base=ROOT/'build_release_contract_tests';base.mkdir(exist_ok=True)
        (base/'.gitignore').write_text('*\n',encoding='ascii')
        self.temp=tempfile.TemporaryDirectory(prefix='package space ',dir=base)
        self.root=Path(self.temp.name);self.repo=self.root/'repo'
        self.build=self.root/'build_dev';self.out=self.root/'release'
        self.gui=self.build/'gui-v2-release';self.gmp=self.root/'gmp'
        self.opencl=self.build/'opencl-release'
        self.put(self.build/'.gitignore','*\n')
        self.cache_forces=[]

    def tearDown(self):self.temp.cleanup()

    def put(self,path,value='fixture\n'):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(value,encoding='utf-8');return path

    def test_packaging_imports_real_stage2_catalog(self):
        # Exercise the production import/call boundary: assembly fixtures mock
        # this seam and cannot detect a reverted generator API.
        catalog=packaging.stage2_catalog()
        self.assertEqual(len(catalog),234)
        self.assertEqual(len({m['label'] for m in catalog}),234)
        self.assertEqual(sum(m['label'].startswith('arithmetic_') for m in catalog),152)
        self.assertEqual(sum(m['label'].startswith('ntt_') for m in catalog),82)

    def test_stage1_release_membership_matches_cmake_generator(self):
        output=self.root/'stage1-catalog'
        self.put(output/'.gitignore','*\n')
        subprocess.run(['cmake',f'-DECM_STAGE1_MODULES_OUTPUT={output}',
                        '-DECM_CUDA_FULL_BUILD=ON','-DECM_CUDA_ENABLE_PRAC=ON',
                        '-DCMAKE_CUDA_COMPILER_VERSION=13.3','-P',
                        str(ROOT/'tools/build/internal/cuda_modules.cmake')],check=True)
        modules=packaging.read(output/'cuda_modules/stage1/modules.json')['modules']
        expected=packaging.stage1_module_labels(ROOT/'src/cuda/dispatch/tiers.def')
        self.assertEqual(Counter(m['label'] for m in modules),expected)
        self.assertTrue(any(m['family']=='prac_constants' for m in modules))

    def test_catalog_failure_precedes_payload_work(self):
        plan=dict(build_root=str(self.build),out=str(self.out),gui=str(self.gui),gmp=str(self.gmp),profiles=['cu11.8'])
        with patch.object(packaging,'stage2_catalog',side_effect=RuntimeError('catalog unavailable')),\
             patch.object(packaging,'gui_identity') as gui:
            with self.assertRaisesRegex(RuntimeError,'catalog unavailable'):packaging.main(plan)
            gui.assert_not_called()

    def fixture(self,layout='grouped'):
        self.layout=layout
        self.put(self.repo/'include/ecm/platform/program_version.h','inline constexpr char version[] = "0.52.1";')
        self.put(self.repo/'src/cuda/dispatch/tiers.def',
                 'ECM_CUDA_TIER(2560,16,2,1,0,2560,128,128)\nECM_CUDA_PRAC_VARIANT(2560,32,alternate)\n')
        for name in ['.gitignore','CMakeLists.txt','LICENSE','docs/ECM_TOML_REFERENCE.en.md',
                     'docs/ECM_TOML_REFERENCE.zh-CN.md','tools/diag/ensure_bom.ps1',
                     'config/ecm.toml.example','assets/gui_v2/pet_ely.png','assets/gui_v2/pet_ely.json',
                     'assets/gui_v2/CLASSIC-ELY-NOTICE.md','assets/gui_v2/ELYTerminal-LICENSE.txt',
                     'third_party/imgui/LICENSE.txt','third_party/gui_v2_pet/LICENSE',
                     'third_party/gui_v2_vulkan/volk/LICENSE.md','third_party/gui_v2_vulkan/LICENSE.md',
                     'tools/build/build_release.ps1']:
            self.put(self.repo/name)
        for name in ('ecm.cpu.toml','ecm.gpu.toml','ecm.toml.example','ecm.readme.toml','ecm.cpu.default','ecm.gpu.default','worktodo.example.txt'):
            shutil.copyfile(ROOT/'config'/name, self.repo/'config'/name)
        self.put(self.gmp/'bin/gmp-10.dll')
        for name in ('ecm.h.in','COPYING','COPYING.LIB'):
            self.put(self.repo/'.refactor/gmp-ecm'/name)
        for name in ['ecm.exe','ecm_opencl_stage2.exe','gmp-10.dll','libcrypto-3-x64.dll','libssl-3-x64.dll','resource/opencl/test.cl','licenses/OpenSSL.txt']:
            self.put(self.opencl/name)
        self.opencl_files={p.relative_to(self.opencl).as_posix():packaging.sha(p) for p in self.opencl.rglob('*') if p.is_file()}
        self.put(self.opencl/'build_manifest.json','{}')
        for name in ['ecm_gui_v2.exe','gmp-10.dll','ecm_diagnostics_host.exe','localization/v2/en.xml']:
            self.put(self.gui/name)
        for name in packaging.GUI_TLS_FILES:
            self.put(self.gui/name)
        self.gui_tls={name:packaging.sha(self.gui/name) for name in packaging.GUI_TLS_FILES}
        self.put(self.gui/'diagnostics_build_manifest.json',json.dumps(dict(sources_sha256={},files_sha256={'ecm_diagnostics_host.exe':packaging.sha(self.gui/'ecm_diagnostics_host.exe')})))
        for profile,(ptx,sass) in packaging.TARGETS.items():
            for stage,exe in [('stage1','ecm_cuda.exe'),('stage2','ecm_stage2.exe')]:
                leaf=self.build/profile/stage;binary=self.put(leaf/exe);self.put(leaf/'gmp-10.dll')
                manifest=dict(role='release',ptx_architecture=ptx,source_hashes={},cuda_root=str(self.root/'cuda'),sha256=packaging.sha(binary))
                if stage=='stage1':
                    manifest.update(architectures=sass,tiers='',enable_prac=True)
                    for name in self.nvrtc_files[profile]:self.put(leaf/name,name)
                else:manifest.update(architecture='sm_'+sass,engine='production',gl_fixed_mode=3,add_sub_mask=1,outer_unroll_u=0,kernel_layout=layout,module_directory=('isolated' if layout=='isolated' else ''))
                path=self.put(leaf/'manifest.json',json.dumps(manifest))
                self.put(self.build/'components'/f'{profile}.{stage}.json',json.dumps(dict(build=str(leaf),manifest=str(path),exe=str(binary))))

    def shared_stage2_modules(self):
        modules=[dict(label=label,entries=[f'.entry _Z{len(kernel)}{kernel}ILi{width}ELi{shape}EEv()'
                      for kernel,shapes in kernels.items() for width,shape in shapes])
                 for label,kernels in packaging.COOP_KERNELS.items()]
        modules.append(dict(label='two_axis',entries=[f'.entry _ZN15stage2_two_axis{len(kernel)}{kernel}{suffix}v()'
                            for kernel,suffixes in packaging.TWO_AXIS_KERNELS.items() for suffix in suffixes]))
        return modules

    def inspect(self,cuda,leaf,stage,report,cache=None):
        self.cache_forces.append(cache.force)
        ptx=packaging.TARGETS[leaf.parent.name][0]
        if stage=='stage1':
            modules=[dict(label=label) for label in self.stage1_labels]
        elif self.layout=='isolated':
            modules=[dict(label=m['label'],entries=[f'.entry _Z{len(m["kernel"])}{m["kernel"]}ILi4EEv()']) for m in self.catalog()]
        else:
            modules=[dict(label=label,entries=[f'.entry _Z{len(m["kernel"])}{m["kernel"]}ILi4EEv()' for m in self.catalog() if m['label'].startswith(group+'_')])
                     for label,group in [('arithmetic_kernels','arithmetic'),('transform_kernels','ntt')]]
            modules[1]['entries'].append('.entry _ZN12ecm_cuda_ntt16pfa5_convolutionEPy(')
        if stage=='stage2':modules.extend(self.shared_stage2_modules())
        for module in modules:module['ptx_targets']=['.target sm_'+ptx]
        self.put(report,json.dumps(dict(modules=modules)))
        return packaging.sha(report)

    def catalog(self):
        return [dict(label='arithmetic_test_4',kernel='s2g_test_kernel'),dict(label='ntt_test_4',kernel='tile_kernel')]

    def assemble(self,profiles,reinspect=False):
        plan=dict(build_root=str(self.build),out=str(self.out),gui=str(self.gui),gmp=str(self.gmp),profiles=profiles,stage2_kernel_layout=self.layout,reinspect_cuda=reinspect)
        with patch.object(packaging,'ROOT',self.repo),patch.object(packaging,'gui_identity',return_value=dict(worker_tls_files_sha256=self.gui_tls)),\
             patch.object(packaging,'verify_opencl',return_value=dict(files_sha256=self.opencl_files)),\
             patch.object(packaging,'distribution',return_value=([],[])),\
             patch.object(packaging,'libecm_sources',side_effect=lambda root: sorted(root.iterdir())),\
             patch.object(packaging,'source_paths',return_value=[self.repo/'tools/build/build_release.ps1']),\
             patch.object(packaging,'images',return_value={}),\
             patch.object(packaging,'stage2_catalog',side_effect=self.catalog),\
             patch.object(packaging,'inspect_modules',side_effect=self.inspect),\
             patch.object(packaging.subprocess,'check_output',return_value=b'ECM-ELF 0.52.1'):
            packaging.main(plan)
        report=self.root/('report-'+ '-'.join(profiles))
        result=subprocess.run([sys.executable,str(ROOT/'test/packaging/test_release_bundle.py'),
            '--release',str(self.out),'--manifest',str(self.build/'components/package-manifest.json'),
            '--output',str(report),'--static-only'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertTrue(json.loads((report/'result.json').read_text())['complete'])

    def test_complete_bundles_and_extracted_directory_names(self):
        self.fixture();self.assemble(['cu11.8','cu12.6'])
        self.assertFalse((self.out/'ecm-elf-0.52.1').exists())
        for profile in packaging.TARGETS:
            folder,archive,checksum=packaging.release_paths(self.out,'0.52.1',profile)
            self.assertTrue(folder.is_dir());self.assertTrue(checksum.is_file())
            extracted=self.root/('unzip-'+profile)
            with zipfile.ZipFile(archive) as payload:payload.extractall(extracted)
            self.assertEqual([p.name for p in extracted.iterdir()],[folder.name])
            self.assertTrue((extracted/folder.name/'ecm_gui_v2.exe').is_file())
            for name in self.nvrtc_files[profile]:
                self.assertEqual((extracted/folder.name/name).read_text(encoding='utf-8'),name)
            with zipfile.ZipFile(extracted/folder.name/'source/release-source.zip') as sources:
                self.assertIn('.refactor/gmp-ecm/ecm.h.in',sources.namelist())
                for name in ['ECM_TOML_REFERENCE.en.md','ECM_TOML_REFERENCE.zh-CN.md']:
                    expected=(self.repo/'docs'/name).read_bytes()
                    self.assertEqual((extracted/folder.name/name).read_bytes(),expected)
                    self.assertEqual(sources.read(f'docs/{name}'),expected)
            self.assertTrue((extracted/folder.name/'licenses/GMP-ECM-COPYING.LIB.txt').is_file())
            for name in self.opencl_files:self.assertEqual(packaging.sha(extracted/folder.name/name),self.opencl_files[name])
            before=packaging.sha(archive)
            with self.assertRaisesRegex(ValueError,'already exists'):self.assemble([profile])
            self.assertEqual(packaging.sha(archive),before)

    def test_unified_resources_and_localization(self):
        import package_unified_release as unified
        self.fixture()
        cpu = self.build/'cpu'
        pari = ('resource/pari/libpari.dll', 'resource/pari/provenance.json',
                'resource/pari/data/seadata/sea0')
        diagnostics = {name: packaging.sha(self.put(cpu/name)) for name in pari}
        self.put(cpu/'diagnostics_build_manifest.json', json.dumps(dict(
            schema=1, local_pari=True, gmp_prefix=str(self.gmp),
            sources_sha256={}, files_sha256=diagnostics)))
        self.put(self.repo/'src/opencl/resources/test.cl')
        self.put(self.repo/'src/gui/v2/localization/en.xml')
        for source in unified.XDNA_SOURCES.values():
            self.put(self.repo/source)
        plan = dict(gmp=self.gmp, components=dict(cpu=cpu, gui=self.gui,
                    opencl=self.opencl, gwnum=self.build/'gwnum'))
        identity = dict(exe_sha256=packaging.sha(self.gui/'ecm_gui_v2.exe'),
                        worker_tls_files_sha256=self.gui_tls)
        with patch.object(unified, 'ROOT', self.repo), patch.object(unified, 'gui_identity', return_value=identity):
            files, hashes = unified.shared_payload(plan)
        # Unified bundles start on CPU even though both GPU modules are included.
        workflow = self.root / 'unified-workflow'
        packaging.copy_workflow(self.repo, workflow, 'cpu', unified.verified_copy)
        self.assertEqual((workflow/'ecm.toml').read_bytes(), (ROOT/'config/ecm.cpu.default').read_bytes())
        self.assertEqual((workflow/'ecm.readme.toml').read_bytes(), (ROOT/'config/ecm.readme.toml').read_bytes())
        self.assertEqual((workflow/'example/ecm.example.toml').read_bytes(), (ROOT/'config/ecm.toml.example').read_bytes())
        self.assertFalse((workflow/'ecm.toml.example').exists())
        for name in ('ecm.cpu.toml','ecm.gpu.toml'):
            self.assertEqual((workflow/'example'/name).read_bytes(), (ROOT/'config'/name).read_bytes())
        self.assertEqual((workflow/'example/worktodo.txt').read_bytes(),
                         (ROOT/'config/worktodo.example.txt').read_bytes())
        expected = {*pari, 'resource/opencl/test.cl', 'resource/gui/assets/pet_ely.png',
                    'resource/xdna/stage1/montgomery/worker.py', 'localization/v2/en.xml'}
        self.assertTrue(expected <= files.keys())
        self.assertTrue(set(unified.XDNA_SOURCES) <= hashes.keys())
        self.assertFalse(any(name.startswith(('opencl_resources/', 'xdna/', 'assets/',
                                              'pari-data/', 'resource/localization/')) for name in files))
        for name in (*pari, 'resource/opencl/test.cl', 'localization/v2/en.xml'):
            self.assertEqual(hashes[name], packaging.sha(files[name]))

    def test_profiles_can_be_published_separately(self):
        self.fixture();self.assemble(['cu11.8'])
        first=packaging.release_paths(self.out,'0.52.1','cu11.8')[1];digest=packaging.sha(first)
        self.assemble(['cu12.6']);self.assertEqual(packaging.sha(first),digest)

    def test_stage1_without_prac_is_rejected(self):
        self.fixture()
        path=self.build/'cu11.8/stage1/manifest.json'
        manifest=packaging.read(path)
        manifest['enable_prac']=False
        self.put(path,json.dumps(manifest))
        with self.assertRaisesRegex(ValueError,'with PARAM0 PRAC'):
            self.assemble(['cu11.8'])

    def test_stage1_prac_module_missing_or_duplicate_is_rejected(self):
        self.fixture()
        labels=self.stage1_labels
        for modules in (labels[:-1], labels+(labels[-1],)):
            with self.subTest(modules=modules):
                self.stage1_labels=modules
                with self.assertRaisesRegex(ValueError,'Incorrect Stage1 module membership'):
                    self.assemble(['cu11.8'])

    def test_gui_and_opencl_cannot_mix_openssl_runtimes(self):
        self.fixture()
        self.gui_tls['libssl-3-x64.dll']='different-runtime'
        with self.assertRaisesRegex(ValueError,'same OpenSSL payload'):
            self.assemble(['cu11.8'])

    def test_isolated_stage2_remains_available(self):
        self.fixture('isolated');self.assemble(['cu11.8','cu12.6'])

    def test_force_inspection_option_reaches_each_component(self):
        self.fixture();self.assemble(['cu11.8'],reinspect=True)
        self.assertEqual(self.cache_forces,[True,True])

    def test_grouped_membership_rejects_wrong_or_missing_entries(self):
        report=dict(modules=[dict(label='arithmetic_kernels',entries=['.entry _Z15s2g_test_kernelILi4EEv()']),
                             dict(label='transform_kernels',entries=['.entry _ZN53_GLOBAL__N__hash12311tile_kernelILi4EEv()',
                                                                     '.entry _ZN12ecm_cuda_ntt16pfa5_convolutionEPy('])])
        report['modules'].extend(self.shared_stage2_modules())
        packaging.verify_stage2_membership(report,'grouped',self.catalog())
        report['modules'][1]['entries']=[]
        with self.assertRaisesRegex(ValueError,'entry membership'):packaging.verify_stage2_membership(report,'grouped',self.catalog())
        report['modules'][1]['entries']=['.entry _Z12wrong_kernelILi4EEv()']
        with self.assertRaisesRegex(ValueError,'Unknown'):packaging.verify_stage2_membership(report,'grouped',self.catalog())

    def test_stage2_shared_module_requires_all_two_axis_specializations(self):
        modules=self.shared_stage2_modules()
        two_axis=next(module for module in modules if module['label']=='two_axis')
        two_axis['entries'].remove(next(entry for entry in two_axis['entries'] if 'transpose_inverseILb1ELb1EE' in entry))
        with self.assertRaisesRegex(ValueError,'entry membership: two_axis'):
            packaging.verify_stage2_membership(dict(modules=modules),'isolated',[])


    def test_existing_folder_zip_or_checksum_is_preserved(self):
        paths=packaging.release_paths(self.out,'0.52.1','cu11.8')
        for path in paths:
            with self.subTest(path=path.name):
                self.put(path,'user data')
                with self.assertRaisesRegex(ValueError,'already exists'):packaging.assert_outputs_available(paths)
                self.assertEqual(path.read_text(),'user data');path.unlink()

    @unittest.skipUnless(sys.platform=='win32','Windows BAT entry points')
    def test_bat_dispatch_profile_jobs_arguments_and_exit_code(self):
        self.put(self.root/'build_release.ps1',
            'param([string]$Profile,[int]$Jobs,[string]$ResultFile)\n'
            '@{profile=$Profile;jobs=$Jobs} | ConvertTo-Json | Set-Content -LiteralPath $ResultFile\nexit 23\n')
        for profile in packaging.TARGETS:
            with self.subTest(profile=profile):
                wrapper=ROOT/'tools/build'/f'build_release_{profile}.bat'
                target=self.root/wrapper.name;shutil.copy2(wrapper,target)
                result_file=self.root/f'{profile}.json'
                result=subprocess.run(f'cmd /d /c ""{target}" -ResultFile "{result_file}""',capture_output=True,text=True)
                self.assertEqual(result.returncode,23,result.stdout+result.stderr)
                self.assertEqual(json.loads(result_file.read_text(encoding='utf-8-sig')),dict(profile=profile,jobs=16))


class UnifiedPayloadTests(unittest.TestCase):
    def test_requires_gpu_modules_and_notices_and_rejects_legacy_workers(self):
        if __package__:
            from .test_release_bundle import unified_payload
        else:
            from test_release_bundle import unified_payload
        names={'ecm.exe','ecm_gui_v2.exe','ecm_diagnostics_host.exe','ecm_cuda.dll',
               'ecm_opencl.dll','gwnum.dll','licenses/GWNUM-GIMPS.txt','licenses/PRPLL-GPL-3.0.txt'}
        files=dict.fromkeys(names,'sha256')
        unified_payload(files)
        for name in ('ecm_cuda.exe','ecm_stage2.exe','ecm_opencl_stage2.exe'):
            with self.subTest(name=name),self.assertRaises(AssertionError):
                unified_payload(dict(files,**{name:'sha256'}))
        for name in ('ecm_cuda.dll','licenses/GWNUM-GIMPS.txt','licenses/PRPLL-GPL-3.0.txt'):
            with self.subTest(name=name),self.assertRaises(AssertionError):
                unified_payload(dict.fromkeys(names-{name},'sha256'))


if __name__=='__main__':unittest.main()
