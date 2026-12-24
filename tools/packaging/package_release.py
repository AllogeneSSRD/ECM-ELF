"""Assemble and inspect complete, independently usable CUDA release bundles."""
import argparse
from collections import Counter
import importlib.util
import json
import re
import shutil
import subprocess
import uuid
import zipfile
from pathlib import Path
from gmp_payload import distribution
from cuda_inspection_cache import InspectionCache, sha
from opencl_release_payload import LAYOUT, verify as verify_opencl

ROOT=Path(__file__).resolve().parents[2]
TARGETS={'cu11.8':('50','60'),'cu12.6':('75','80')}
CONFIG_REFERENCES=('ECM_TOML_REFERENCE.en.md','ECM_TOML_REFERENCE.zh-CN.md')
GUI_TLS_FILES=('libssl-3-x64.dll','libcrypto-3-x64.dll','licenses/OpenSSL.txt')


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def copy_workflow(root, folder, hardware, copy):
    for name, source in LAYOUT['example_files'].items():
        copy(root / source, folder / LAYOUT['example'] / name)
    copy(root / 'config/ecm.readme.toml', folder / 'ecm.readme.toml')
    copy(root / 'config' / f'ecm.{hardware}.default', folder / 'ecm.toml')


def release_paths(out,version,profile):
    folder=out/f'ecm-elf-{version}-{profile}'
    archive=out/f'{folder.name}-win-x64.zip'
    return folder,archive,archive.with_suffix('.zip.sha256')


def assert_outputs_available(paths):
    for path in paths:
        if path.exists():raise ValueError(f'Release output already exists; preserve user configuration and select a fresh OutDir: {path}')


def write_payload_archive(folder,archive,files):
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as payload:
        for filename in files:payload.write(folder/filename,folder.name+'/'+filename)
    digest=sha(archive)
    archive.with_suffix('.zip.sha256').write_text(digest+'  '+archive.name+'\n',encoding='ascii')
    return digest


def source_paths():
    # Respect repository ignores for application/tools: local test queues and
    # results can live below test, even when they have source-like suffixes.
    roots=['src','include','kernels','config','tools/build','test','tools/packaging','tools/gen']
    checkout=Path(subprocess.check_output(['git','rev-parse','--show-toplevel'],cwd=ROOT).decode('utf-8').strip()).resolve()
    if checkout!=ROOT.resolve():raise ValueError('Release packaging requires this source root to be a Git checkout; initialize the extracted source directory first')
    names=subprocess.check_output(['git','ls-files','-z','--cached','--others','--exclude-standard','--',*roots],cwd=ROOT).decode('utf-8').split('\0')
    paths={ROOT/name for name in names if name and (ROOT/name).is_file()}
    # These explicitly pinned vendor sources are intentionally Git-ignored.
    for base in ['third_party/cgbn','third_party/imgui','third_party/imgui_vulkan','third_party/gui_v2_vulkan','third_party/gui_v2_pet','third_party/prpll']:
        paths.update(path for path in (ROOT/base).rglob('*') if path.is_file())
    extensions={'.c','.cc','.cpp','.cu','.cl','.h','.hpp','.cuh','.inl','.def','.ps1','.py','.cjs','.bat','.cmake','.txt','.json','.xml','.md','.rc','.manifest','.in','.patch','.rs'}
    notices={'LICENSE','COPYING','COPYRIGHT','NOTICE'}
    def allowed(path):
        parts=path.relative_to(ROOT).parts
        # Include only generator-owned TOML files, never local workflows.
        if parts[:1] == ('config',) and len(parts) == 2 and path.name in (
                'ecm.cpu.toml', 'ecm.gpu.toml', 'ecm.cpu.default', 'ecm.gpu.default',
                'ecm.toml.default', 'ecm.toml.example', 'ecm.readme.toml'):
            return True
        private_test=parts[:1]==('test',) and any(part.startswith('_') for part in parts[1:-1])
        return not private_test and '__pycache__' not in parts and (path.suffix.lower() in extensions or path.name in notices)
    return sorted((p for p in paths if allowed(p)),key=lambda p:p.as_posix())


def libecm_sources(libecm):
    libecm_files = subprocess.check_output(
        ['git', 'ls-files', '-z', '--cached'], cwd=libecm).decode('utf-8').split('\0')
    if 'ecm.h.in' not in libecm_files:
        raise ValueError('Release packaging requires a GMP-ECM checkout in .refactor/gmp-ecm')
    return [libecm / name for name in sorted(set(libecm_files) - {''})]


def write_release_sources(output, gmp_sources, additional_sources=()):
    libecm_files = libecm_sources(ROOT / '.refactor/gmp-ecm')
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in source_paths():
            archive.write(path, path.relative_to(ROOT).as_posix())
        for rel in ['.gitignore','CMakeLists.txt','LICENSE','tools/diag/ensure_bom.ps1','assets/gui_v2/pet_ely.png','assets/gui_v2/pet_ely.json','assets/gui_v2/CLASSIC-ELY-NOTICE.md','assets/gui_v2/ELYTerminal-LICENSE.txt']:
            archive.write(ROOT / rel, rel)
        for filename in CONFIG_REFERENCES:
            rel = f'docs/{filename}'
            archive.write(ROOT / rel, rel)
        for path, rel in gmp_sources:
            if rel not in archive.NameToInfo:
                archive.write(path, rel)
        for path in additional_sources:
            archive.write(path, path.relative_to(ROOT).as_posix())
        for path in libecm_files:
            archive.write(path, path.relative_to(ROOT).as_posix())


def verify_inputs(values):
    for name,digest in values.items():
        path=Path(name) if Path(name).is_absolute() else ROOT/name
        if sha(path).lower()!=digest.lower():raise ValueError(f'Frozen source changed: {name}')


def images(cuda,binary,ptx,sass,cache=None):
    inspector=cuda/'bin/cuobjdump.exe'
    def scan():
        result={}
        for kind,flag,suffix in [('sass','--list-elf','cubin'),('ptx','--list-ptx','ptx')]:
            value=subprocess.check_output([str(inspector),flag,str(binary)],stderr=subprocess.STDOUT).decode(errors='replace')
            result[kind]=sorted(set(re.findall(r'\.sm_(\d+)\.[^\s]*'+suffix,value)))
        # Do not cache incomplete or failed inspection results.
        validate(result)
        return result
    def validate(result):
        for kind,expected in [('sass',sass),('ptx',ptx)]:
            if result.get(kind)!=[expected]:raise ValueError(f'{binary}: unexpected {kind} images {result.get(kind)}, expected {expected}')
    result=cache.get('images',binary,scan)[0] if cache else scan()
    validate(result)
    return result


def stage1_module_labels(tiers):
    geometry=tiers.read_text(encoding='utf-8-sig')
    rows=re.findall(r'^ECM_CUDA_TIER\((\d+),(\d+),\d+,([01]),',geometry,re.M)
    montgomery={width:tpi for width,tpi,mont in rows if mont=='1'}
    variants=re.findall(r'^ECM_CUDA_PRAC_VARIANT\((\d+),(\d+),([a-z_]+)\)',geometry,re.M)
    labels=[f'edwards_{width}' for width,_,_ in rows]
    for width,tpi in montgomery.items():
        labels.extend(f'mont{param}_{width}' for param in (0,2,3))
        labels.append(f'prac_standard_{width}_tpi{tpi}')
    labels.extend(f'prac_{family}_{width}_tpi{tpi}'
                  for width,tpi,family in variants if width in montgomery)
    return Counter(labels)


def stage2_catalog():
    spec=importlib.util.spec_from_file_location('stage2_modules',ROOT/'tools/build/internal/generate_cuda_modules.py')
    generator=importlib.util.module_from_spec(spec);spec.loader.exec_module(generator)
    # Read the authoritative entry/instantiation inventory without generating
    # isolated sources for the default grouped build.
    return generator.generate(ROOT,emit=False)['modules']


# These translation units remain intact in both CUDA module layouts.
# Each listed specialization is selected by a production launch switch.
COOP_WIDTHS = [(w,32) for w in (160,192,224,256)]
COOP_KERNELS = {
    'point_coop_kernels': {
        'stage2_coop_chain': COOP_WIDTHS + [(256,16)],
        'stage2_coop_mont_test': COOP_WIDTHS + [(256,16)],
        'stage2_coop_segprod': COOP_WIDTHS + [(256,16)],
        'groot_subtree': [(width,roots) for width in (8,40,72) for roots in (2,4)],
        'coop_chain': COOP_WIDTHS,
    },
    'point_coop_ladder_kernels': {
        'stage2_coop_ladder': COOP_WIDTHS,
        'stage2_coop_seed_pair': COOP_WIDTHS,
    },
}
TWO_AXIS_TRANSPOSE_MODES = tuple(f'ILb{radix3}ELb{batch}EE' for radix3 in (0,1) for batch in (0,1))
TWO_AXIS_KERNELS = {
    'inverse_rows': ('E',),
    'multiply_spectra': ('E',),
    'pack_forward': ('ILb0EE','ILb1EE'),
    'transpose_forward': TWO_AXIS_TRANSPOSE_MODES,
    'transpose_inverse': TWO_AXIS_TRANSPOSE_MODES,
    'normalize': ('ILb0EE','ILb1EE'),
    'weighted_limb_sums': ('ILb0EE',),
}
SHARED_STAGE2_MODULES = {*COOP_KERNELS, 'two_axis'}


def verify_stage2_membership(report,layout,catalog):
    modules=[m for m in report['modules'] if m['label'] not in SHARED_STAGE2_MODULES]
    shared=[m for m in report['modules'] if m['label'] in SHARED_STAGE2_MODULES]
    if Counter(m['label'] for m in shared)!=Counter(SHARED_STAGE2_MODULES):
        raise ValueError('Incomplete shared Stage2 object membership')
    for module in shared:
        label=module['label']
        if label=='two_axis':
            expected=[f'{len(name)}{name}{suffix}' for name,suffixes in TWO_AXIS_KERNELS.items() for suffix in suffixes]
        else:
            expected=[f'{len(name)}{name}ILi{width}ELi{shape}EE'
                      for name,shapes in COOP_KERNELS[label].items() for width,shape in shapes]
        actual=[key for entry in module['entries'] for key in expected if key in entry]
        if len(module['entries'])!=len(expected) or Counter(actual)!=Counter(expected):
            raise ValueError(f'Incorrect shared Stage2 entry membership: {label}')
    if layout=='isolated':
        expected={m['label']:m['kernel'] for m in catalog}
        if len(modules)!=len(expected) or {m['label'] for m in modules}!=set(expected):raise ValueError('Incomplete isolated Stage2 module membership')
        for module in modules:
            if len(module['entries'])!=1 or expected[module['label']] not in module['entries'][0]:raise ValueError('Wrong isolated Stage2 entry')
    else:
        if len(modules)!=2 or {m['label'] for m in modules}!={'arithmetic_kernels','transform_kernels'}:raise ValueError('Wrong grouped Stage2 object membership')
        for module in modules:
            group='arithmetic' if module['label']=='arithmetic_kernels' else 'ntt'
            expected=Counter()
            if group=='ntt':
                # The grouped transform source launches PFA5 directly.
                expected['pfa5_convolution']=1
            for entry in catalog:
                label=entry['label']
                if not label.startswith(group+'_'):continue
                # A grouped wrapper retains every runtime branch in one object.
                # The isolation inventory counts explicit wrapper instantiations.
                if label.startswith('arithmetic_ecm_launch_s4_reduce_kernel_'):
                    expected['s4_reduce_kernel']+=1
                    if entry['arguments']=='256,false':
                        expected['s4_warp_reduce_kernel']+=7
                else:
                    expected[entry['kernel']]+=1
                    if label.startswith('arithmetic_ecm_launch_pack_zero_kernel_'):
                        expected['pack_zero_kernel']+=1  # weighted/unweighted
                    if label=='ntt_ecm_launch_carry_residual_kernel':
                        expected['carry_residual_kernel']+=1
            actual=Counter()
            for entry in module['entries']:
                # NVCC anonymous namespace hashes can end in digits directly
                # before the Itanium name-length field.
                matches=[name for name in expected if re.search(str(len(name))+re.escape(name)+r'(?:I|[A-Za-z_])',entry)]
                if len(matches)!=1:raise ValueError(f'Unknown grouped Stage2 entry: {entry}')
                actual[matches[0]]+=1
            if actual!=expected:raise ValueError(f'Incomplete grouped Stage2 entry membership: {module["label"]}')


def compile_object(unit):
    obj=re.search(r'(?:^|\s)(?:-o\s+|/Fo)(?:"([^"]+)"|(\S+))',unit['command'])
    if not obj:raise ValueError('Module object path missing')
    path=Path(obj[1] or obj[2]);return path if path.is_absolute() else Path(unit['directory'])/path


def inspect_modules(cuda,build,stage,report,cache=None,stage2_objects=None):
    records=[]
    if stage=='stage1':
        units=read(build/'compile_commands.json')
        units=[u for u in units if '/cuda_modules/stage1/' in u['file'].replace('\\','/')]
        catalog=read(build/'cuda_modules/stage1/modules.json')
        if catalog.get('schema')!=1:raise ValueError('Unsupported Stage1 module catalog')
        modules={Path(m['source']).resolve():m for m in catalog['modules']}
        if not modules or len(modules)!=len(catalog['modules']):raise ValueError('Invalid Stage1 module catalog membership')
        seen=set()
        for unit in units:
            source=Path(unit['file']).resolve()
            if source not in modules or source in seen:raise ValueError('Unexpected or repeated Stage1 compile module')
            seen.add(source);module=modules[source]
            path=compile_object(unit)
            if module['family'].startswith('prac_'):curve='prac'
            elif module['curve']=='edwards' and module['family']=='binary_naf':curve='edwards'
            elif module['curve']=='montgomery' and module['family']=='ladder' and module['param'] in (0,2,3):curve='mont'+str(module['param'])
            else:raise ValueError('Unknown Stage1 instance family')
            records.append(dict(label=module['label'],object=str(path),curve=curve,capacity=module['bits'],
                                tpi=module['tpi'],family=module['family'],modes=module['modes']))
        if seen!=set(modules):raise ValueError('Incomplete Stage1 compile module membership')
    elif stage2_objects is not None:
        records=[dict(label=label,object=str(path)) for label,path in stage2_objects.items()]
    else:
        manifest=read(build/'build_manifest.json')
        if manifest['module_directory']:
            modules=read(Path(manifest['module_directory'])/'modules.json')['modules']
            for module in modules:
                unit=manifest['compile_units'][module['source']]
                records.append(dict(label=module['label'],object=unit['entry']['output'],kernel=module['kernel'],arguments=module['arguments']))
        for source in manifest['cuda_sources']:
            label=Path(source).stem
            if not manifest['module_directory'] or label in SHARED_STAGE2_MODULES:
                unit=manifest['compile_units'][source]
                records.append(dict(label=label,object=unit['entry']['output']))
    inspector=cuda/'bin/cuobjdump.exe'
    for index,record in enumerate(records,1):
        if index==1 or index%10==0 or index==len(records):
            print(f'  Inspect {stage} PTX: {index}/{len(records)} {record["label"]}',flush=True)
        def scan():
            # Stream only metadata out of the potentially large PTX dump.
            proc=subprocess.Popen([str(inspector),'--dump-ptx',record['object']],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            entries=[];versions=set();targets=set()
            for raw in proc.stdout:
                line=raw.decode(errors='replace').strip()
                if '.entry ' in line:entries.append(line)
                if line.startswith('.version '):versions.add(line)
                if line.startswith('.target '):targets.add(line)
            errors=proc.stderr.read();code=proc.wait()
            if code:raise ValueError(f'Module inspection failed: {record["label"]}: {errors!r}')
            if not entries or not versions or not targets:raise ValueError(f'Device module lacks PTX metadata: {record["label"]}')
            return dict(entries=entries,ptx_versions=sorted(versions),ptx_targets=sorted(targets))
        metadata,digest=cache.get('module-ptx',record['object'],scan) if cache else (scan(),sha(record['object']))
        entries=metadata['entries']
        if not entries:raise ValueError(f'Isolated device module has no entry: {record["label"]}')
        if stage=='stage1':
            observed_modes=[]
            for entry in entries:
                if record['curve']=='edwards':
                    width=re.search(r'ParamsILj(\d+)ELj(\d+)E',entry)
                    valid=width and (int(width[1]),int(width[2]))==(record['capacity'],record['tpi'])
                elif record['curve']=='prac':
                    signature=re.search(r'kernel_suyama_(domain|constants)I13cgbn_params_tILj(\d+)ELj(\d+)EELi(\d+)E',entry)
                    kind='constants' if record['family']=='prac_constants' else 'domain'
                    valid=signature and signature[1]==kind and (int(signature[2]),int(signature[3]))==(record['tpi'],record['capacity'])
                    if valid:observed_modes.append(int(signature[4]))
                else:
                    width=re.search(r'cgbn_params_tILj(\d+)ELj(\d+)E',entry)
                    param=int(record['curve'][-1])
                    valid=width and (int(width[1]),int(width[2]))==(record['tpi'],record['capacity'])
                    valid=valid and (('kernel_double_add_suyama' in entry and ('ELb1E' in entry)==(param==2)) if param in (0,2) else ('kernel_double_add' in entry and 'suyama' not in entry))
                if not valid:raise ValueError(f'Unexpected curve/parameter/width inside {record["label"]}: {entry}')
            if record['curve']=='prac' and Counter(observed_modes)!=Counter(record['modes']):
                raise ValueError(f'Incomplete PRAC mode membership inside {record["label"]}')
        elif 'kernel' in record and (len(entries)!=1 or record['kernel'] not in entries[0]):
            raise ValueError(f'Unexpected entry membership inside {record["label"]}: {entries}')
        record.update(metadata,sha256=digest)
    report.write_text(json.dumps(dict(schema=1,stage=stage,modules=records),indent=2),encoding='utf-8')
    return sha(report)


def gui_identity(gui,gmp):
    identity=read(gui/'gui_v2_build_manifest.json')
    if not identity.get('base_pet_only'):raise ValueError('Complete release requires the base-pet-only GUI build')
    if not identity.get('gmp_root') or Path(identity['gmp_root']).resolve()!=gmp.resolve():raise ValueError('GUI GMP prefix differs')
    verify_inputs(identity['source_catalog_sha256'])
    if not identity.get('gmp_hashes'):raise ValueError('GUI build lacks coherent GMP identity')
    for filename,digest in identity['gmp_hashes'].items():
        if sha(gmp/filename).lower()!=digest.lower():raise ValueError(f'GUI GMP input changed: {filename}')
    if not identity.get('group_order_embedded'):raise ValueError('GUI must include self-hosted Group Order analysis')
    for name,key in [('ecm_gui_v2.exe','exe_sha256'),
                     ('ecm_diagnostics_host.exe','diagnostics_host_sha256'),('gmp-10.dll','group_order_runtime_sha256')]:
        if sha(gui/name)!=identity[key]:raise ValueError(f'GUI component changed: {name}')
    for name in GUI_TLS_FILES:
        if sha(gui/name)!=identity['worker_tls_files_sha256'][name]:raise ValueError(f'GUI TLS payload changed: {name}')
    if sha(gui/'gmp-10.dll')!=sha(gmp/'bin/gmp-10.dll'):raise ValueError('GUI runtime DLL differs from Fat GMP')
    cache=(gui/'CMakeCache.txt').read_text(encoding='utf-8-sig')
    for key,path in [('ECM_GROUP_ORDER_GMP_INCLUDE',gmp/'include'),('ECM_GROUP_ORDER_GMP_LIBRARY',gmp/'lib/gmp.lib')]:
        match=re.search(r'^'+key+r':[^=]+=(.+)$',cache,re.M)
        if not match or Path(match[1].strip()).resolve()!=path.resolve():raise ValueError(f'GUI GMP cache mismatch: {key}')
    return identity


def main(plan):
    build=Path(plan['build_root']).resolve();out=Path(plan['out']).resolve();gui=Path(plan['gui']).resolve();gmp=Path(plan['gmp']).resolve()
    print('== Package preflight: Stage2 entry catalogue ==',flush=True)
    catalog=stage2_catalog()
    stage1_labels=stage1_module_labels(ROOT/'src/cuda/dispatch/tiers.def')
    gui_build=gui_identity(gui,gmp)
    opencl=Path(plan.get('opencl',build/'opencl-release')).resolve()
    opencl_identity=verify_opencl(opencl,gmp)
    for name in GUI_TLS_FILES:
        if gui_build['worker_tls_files_sha256'][name]!=opencl_identity['files_sha256'].get(name):
            raise ValueError(f'GUI and OpenCL require the same OpenSSL payload: {name}')
    gmp_sources,gmp_licenses=distribution(gmp)
    version=re.search(r'version\[\]\s*=\s*"([0-9.]+)"',(ROOT/'include/ecm/platform/program_version.h').read_text())[1]
    for name in ('ecm.exe','ecm_opencl_stage2.exe'):
        banner=subprocess.check_output([str(opencl/name),'--version'],stderr=subprocess.STDOUT).decode(errors='replace')
        if banner.strip()!=f'ECM-ELF {version}':raise ValueError(f'{name} version differs from release')
    outputs=[path for profile in plan['profiles'] for path in release_paths(out,version,profile)]
    assert_outputs_available(outputs)
    staging=build/'_packages'/uuid.uuid4().hex;staging.mkdir(parents=True)
    qualified=dict(schema=4,resource_layout=LAYOUT,status='build_and_static_images_verified',tests_run=False,version=version,profiles={},gmp_sha256=sha(gmp/'bin/gmp-10.dll'))
    def copy(src,dst):
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    # A source snapshot includes new/uncommitted implementation files too.
    source_archive=staging/'release-source.zip'
    write_release_sources(source_archive, gmp_sources)
    for profile in plan['profiles']:
        ptx,sass=TARGETS[profile];folder,archive,_=release_paths(staging,version,profile);folder.mkdir()
        component_records={}
        for filename in opencl_identity['files_sha256']:copy(opencl/filename,folder/filename)
        component_records['opencl']=dict(executable_sha256=sha(opencl/'ecm.exe'),manifest_sha256=sha(opencl/'build_manifest.json'))
        for stage,exe in [('stage1','ecm_cuda.exe'),('stage2','ecm_stage2.exe')]:
            record=read(build/'components'/f'{profile}.{stage}.json');leaf=Path(record['build']);manifest=read(record['manifest'])
            if manifest['role']!='release' or manifest['ptx_architecture']!=ptx:raise ValueError('Wrong release component profile')
            if stage=='stage1':
                if manifest['architectures']!=sass or manifest['tiers'] or manifest['enable_prac'] is not True:
                    raise ValueError('Stage1 is not a full production release with PARAM0 PRAC')
            else:
                if manifest['architecture']!='sm_'+sass or manifest['engine']!='production' or manifest['gl_fixed_mode']!=3 or manifest['add_sub_mask']!=1 or manifest['outer_unroll_u']!=0:
                    raise ValueError('Stage2 is not a production release')
                layout=plan.get('stage2_kernel_layout','grouped')
                if layout not in ('grouped','isolated') or manifest.get('kernel_layout')!=layout or bool(manifest.get('module_directory'))!=(layout=='isolated'):
                    raise ValueError('Stage2 kernel layout differs from release plan')
            verify_inputs(manifest['source_hashes'])
            if sha(leaf/'gmp-10.dll')!=sha(gmp/'bin/gmp-10.dll'):raise ValueError(f'{stage} runtime differs from Fat GMP')
            binary=Path(record['exe']);expected=manifest.get('executable_sha256',manifest.get('sha256'))
            if sha(binary).lower()!=expected.lower():raise ValueError(f'Worker changed: {binary}')
            banner=subprocess.check_output([str(binary),'--version'],stderr=subprocess.STDOUT).decode(errors='replace')
            if version not in banner:raise ValueError(f'Worker version differs from release: {banner}')
            print(f'== Package {profile}/{stage}: CUDA images and module entries ==',flush=True)
            cuda=Path(manifest['cuda_root'])
            cache=InspectionCache(build/'components/cuobjdump-cache',cuda,force=plan.get('reinspect_cuda',False))
            image=images(cuda,binary,ptx,sass,cache)
            report=build/'components'/f'{profile}.{stage}.modules.json'
            image['module_report_sha256']=inspect_modules(cuda,leaf,stage,report,cache)
            print(f'  cuobjdump cache: reused {cache.hits}, inspected {cache.misses}',flush=True)
            module_report=read(report)
            if stage=='stage1':
                if Counter(m['label'] for m in module_report['modules'])!=stage1_labels:
                    raise ValueError('Incorrect Stage1 module membership')
            else:verify_stage2_membership(module_report,layout,catalog)
            if any(m['ptx_targets']!=['.target sm_'+ptx] for m in module_report['modules']):raise ValueError('Unexpected module PTX target')
            copy(binary,folder/exe)
            component_records[stage]=dict(executable_sha256=sha(binary),manifest_sha256=sha(record['manifest']),images=image)
            if stage=='stage1':
                nvrtc = [path for path in leaf.glob('nvrtc*.dll')
                         if re.fullmatch(r'nvrtc(?:-builtins)?64_.*\.dll', path.name)]
                if len(nvrtc) != 2:
                    raise ValueError('Stage1 build must provide both NVRTC runtime DLLs')
                for path in nvrtc:
                    copy(path, folder/path.name)
            if stage=='stage2':component_records[stage]['kernel_layout']=layout
        for filename in ['ecm_gui_v2.exe','gmp-10.dll']:
            copy(gui/filename,folder/filename)
        diagnostic=read(gui/'diagnostics_build_manifest.json')
        if diagnostic.get('gmp_prefix') and Path(diagnostic['gmp_prefix']).resolve()!=gmp:raise ValueError('Diagnostic host GMP differs')
        verify_inputs(diagnostic['sources_sha256'])
        for filename,digest in diagnostic['files_sha256'].items():
            if Path(filename).is_absolute() or '..' in Path(filename).parts:raise ValueError('Unsafe diagnostic payload')
            if sha(gui/filename)!=digest:raise ValueError(f'Diagnostic payload changed: {filename}')
            copy(gui/filename,folder/filename)
        for filename in ['pet_ely.png','pet_ely.json','CLASSIC-ELY-NOTICE.md','ELYTerminal-LICENSE.txt']:
            copy(ROOT/'assets/gui_v2'/filename,folder/LAYOUT['gui_assets']/filename)
        languages=Path(LAYOUT['localization'])/'v2'
        shutil.copytree(gui/languages,folder/languages)
        copy(gmp/'bin/gmp-10.dll',folder/'gmp-10.dll')
        copy_workflow(ROOT, folder, 'gpu', copy)
        (folder/'worktodo.txt').write_text('# Add ECM or ECMSTAGE2 tasks here.\n',encoding='utf-8')
        for filename in CONFIG_REFERENCES:
            copy(ROOT/'docs'/filename,folder/filename)
        copy(ROOT/'LICENSE',folder/'LICENSE')
        for path,filename in gmp_licenses:copy(path,folder/'licenses'/filename)
        for filename in ('COPYING','COPYING.LIB'):
            copy(ROOT/'.refactor/gmp-ecm'/filename,folder/'licenses'/f'GMP-ECM-{filename}.txt')
        for source,filename in [('third_party/imgui/LICENSE.txt','ImGui-MIT.txt'),('third_party/gui_v2_pet/LICENSE','Ely-Pet-MIT.txt'),
                                ('third_party/gui_v2_vulkan/volk/LICENSE.md','Volk-MIT.txt'),('third_party/gui_v2_vulkan/LICENSE.md','Vulkan-Headers-LICENSE.md')]:
            copy(ROOT/source,folder/'licenses'/filename)
        copy(source_archive,folder/'source'/source_archive.name)
        files={path.relative_to(folder).as_posix():sha(path) for path in sorted(folder.rglob('*')) if path.is_file()}
        archive_sha=write_payload_archive(folder,archive,files)
        qualified['profiles'][profile]=dict(directory=folder.name,archive=archive.name,components=component_records,files_sha256=files,archive_sha256=archive_sha)
    source_archive.unlink()  # Scratch copy; the corresponding source is inside every CUDA directory.
    (build/'components/package-manifest.json').write_text(json.dumps(qualified,indent=2),encoding='utf-8')
    out.mkdir(parents=True,exist_ok=True)
    assert_outputs_available(outputs)
    for final in outputs:(staging/final.name).rename(final)
    staging.rmdir()
    print(f'Complete packages: {out} ({", ".join(plan["profiles"])})')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan',type=Path)
    mode.add_argument('--source-only',type=Path)
    parser.add_argument('--gmp-root', type=Path)
    args=parser.parse_args()
    if args.plan:
        main(read(args.plan))
    else:
        if not args.gmp_root:parser.error('--source-only requires --gmp-root')
        sources,_=distribution(args.gmp_root.resolve())
        write_release_sources(args.source_only, sources)
