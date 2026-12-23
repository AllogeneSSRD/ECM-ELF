"""Resolve current production locations while frozen Git paths keep their identity.

Only source-reading test instruments use this mapping. Production never loads it.
"""
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
LAYOUT = json.loads(Path(__file__).with_name('main_flow_layout.json').read_text(encoding='utf8'))
BACKEND_LAYOUT = json.loads((ROOT/'docs/development/BACKEND_LAYOUT_MIGRATION_MANIFEST.json').read_text(encoding='utf8'))
BACKEND_MOVES = {entry['source']: entry['target'] for entry in BACKEND_LAYOUT['files']}
BACKEND_SOURCES = {target: source for source, target in BACKEND_MOVES.items()}
CURRENT_INCLUDE_ROOTS = ('include', 'src', 'src/cuda/runtime', 'src/cuda',
                         'third_party/cgbn/include', 'third_party/cgbn/include/cgbn')


# Translate paths *after* the frozen backend migration. Keep the original
# manifests intact, including their reverse lookup for historical snapshots.
APPLICATION_MOVES = {
    'src/common/stage1/edwards/initialize.h': 'src/common/curve/edwards_init.h',
    'src/common/stage2/api.h': 'src/common/stage2/gpu_engine.h',
    'src/common/tune/cpu_tune_section.h': 'src/common/tune/sections.h',
    'src/common/stage2/planning/tune_columns.def': 'src/common/tune/tune_columns.def',
    'src/common/stage2/planning/tune_rows.def': 'src/common/tune/tune_rows.def',
    'tools/build/internal/cuda_sources.cmake': 'tools/build/internal/sources.cmake',
    'src/ecm/stage1/execution.cpp': 'src/application/stage1/driver.cpp',
    'src/application/stage1/execution.cpp': 'src/application/stage1/driver.cpp',
    'src/application/cli/stages.h': 'src/application/worker_dispatch.h',
    'src/application/cli/stage1_module.cpp': 'src/application/stage1/module.cpp',
    'src/application/cli/stage2_module.cpp': 'src/application/stage2/module.cpp',
    'src/application/configuration/runtime.cpp': 'src/common/runtime_config.cpp',
    'src/application/stage2/cpu/main.cpp': 'src/application/stage2/cpu_driver.cpp',
    'src/application/stage2/gpu/main.cpp': 'src/application/stage2/gpu_driver.cpp',
    'src/application/stage2/planning/planning.cpp': 'src/application/stage2/gpu_planning.cpp',
    'src/common/stage2/planning/planning.h': 'src/application/stage2/gpu_planning.h',
}
for suffix in ('h', 'cpp'):
    for old, new in [('io/cli', 'application/stage1/arguments'),
                     ('io/normalize', 'application/stage1/normalize'),
                     ('application/gui_shared/toml_file', 'io/toml_file'),
                     ('application/cli/backend_module', 'application/backend_module'),
                     ('application/stage2/gpu/host_policy', 'application/stage2/gpu_policy')]:
        APPLICATION_MOVES[f'src/{old}.{suffix}'] = f'src/{new}.{suffix}'
for name in ('queue.cpp', 'task.h', 'queue_paths.h'):
    APPLICATION_MOVES['src/common/stage2/' + name] = 'src/application/stage2/' + name
for name in ('ecm_config_generated.h', 'ecm_toml_schema.h', 'ecm_toml_template.h'):
    APPLICATION_MOVES['src/application/configuration/generated/' + name] = 'src/io/generated/' + name
for folder, old in [('legacy', 'gui'), ('shared', 'gui_shared'), ('v2', 'gui_v2')]:
    base = ROOT / 'src/gui' / folder
    for file in base.rglob('*'):
        if file.is_file():
            key = 'src/application/' + old + '/' + file.relative_to(base).as_posix()
            APPLICATION_MOVES[key] = file.relative_to(ROOT).as_posix()

# Resolve the earlier layout too, without inventing a predecessor for new files.
for old, new in list(APPLICATION_MOVES.items()):
    if old.startswith(('src/application/gui', 'src/application/configuration/')):
        APPLICATION_MOVES[old.replace('src/application/', 'src/ecm/application/').replace('/gui_shared/', '/gui/')] = new
    if old.startswith('src/application/stage2/') and not old.endswith('/module.cpp'):
        APPLICATION_MOVES[old.replace('application/', 'ecm/').replace('/gpu/', '/cuda/').replace('/cpu/', '/edwards/cpu/')] = new
for name in ('backend.h', 'launch.cpp', 'launch.h', 'preplan.cpp', 'preplan.h',
             'process.cpp', 'process.h', 'process_control.cpp', 'task.cpp'):
    APPLICATION_MOVES['src/ecm/stage2/' + name] = 'src/application/stage2/' + name
MERGED = {
    'src/ecm/application/gui_v2/render/call_trace.h': 'src/gui/v2/render/diagnostics.h',
    'src/ecm/application/gui_v2/render/memory_audit.h': 'src/gui/v2/render/diagnostics.h',
    'src/ecm/application/gui_v2/ui/log_visibility.h': 'src/gui/v2/app.h',
    'src/ecm/application/gui_v2/ui/range_slider.h': 'src/gui/v2/views/gpu_clock_control.cpp',
    'src/common/stage2/planning/runtime_bounds.h': 'src/common/stage2/planning/runtime_tune.h',
    'include/ecm/platform/log_read.h': 'include/ecm/platform/log_file.h',
}


def backend_path(relative):
    """Translate an already resolved source from the preceding layout."""
    previous = BACKEND_MOVES.get(relative, relative)
    return APPLICATION_MOVES.get(previous, MERGED.get(previous, previous))


# Git retains the old filenames for these frozen include comparisons.
TEST_MOVES = {
    'tools/test/stage2_s4_program_fixture.cpp': 'test/stage2/stage2_s4_program_fixture.cpp',
    'tools/test/stage1_host_wait_probe.cu': 'test/stage1/stage1_host_wait_probe.cu',
    'tools/test/stage2_giant_point_probe.cu': 'test/stage2/stage2_giant_point_probe.cu',
    'tools/test/adapters/edwards_host_wait.cu': 'test/support/adapters/edwards_host_wait.cu',
}


def current_source(relative):
    relative = Path(relative).as_posix()
    if relative in TEST_MOVES:
        return ROOT / TEST_MOVES[relative]
    prior = LAYOUT.get('current_overrides', {}).get(relative, LAYOUT['moved'].get(relative, relative))
    return ROOT / backend_path(prior)


def current_files(legacy_folder):
    """Current files of one frozen family, without absorbing new subfamilies."""
    from instance_refactor import is_retired
    return sorted({current_source(old) for old,new in LAYOUT['moved'].items()
                   if old.startswith(legacy_folder.rstrip('/')+'/') and
                   not is_retired(current_source(old))})


def relocation_text(relative):
    """Undo only verified include-path edits for earlier frozen-body checks."""
    relative=str(relative)
    after=current_source(relative).read_text(encoding='utf-8-sig')
    if relative not in LAYOUT['include_consumers']:return after
    before=subprocess.check_output(['git','show',LAYOUT['baseline']+':'+relative],cwd=ROOT).decode('utf-8-sig').replace('\r\n','\n')
    pattern=re.compile(r'(?m)^(\s*#\s*include\s*["<])([^">\r\n]+)([">])')
    old=list(pattern.finditer(before));new=list(pattern.finditer(after));assert len(old)==len(new),relative
    roots=['include','src','src/core','src/cpu','src/cuda/common','kernels/cuda','kernels/opencl','third_party/cgbn/include','third_party/cgbn/include/cgbn']
    for a,b in reversed(list(zip(old,new))):
        if a[0]==b[0]:continue
        candidates=[(Path(relative).parent/a[2]).as_posix()]+[(Path(base)/a[2]).as_posix() for base in roots]
        expected=[]
        for candidate in candidates:
            key=os.path.normpath(candidate).replace('\\','/')
            path=current_source(key)
            if path.is_file():expected.append(path.resolve())
        actual=next((p.resolve() for p in [current_source(relative).parent/b[2]]+
                     [ROOT/base/b[2] for base in CURRENT_INCLUDE_ROOTS] if p.is_file()),None)
        assert expected and actual==expected[0],('include edge changed',relative,a[2],b[2])
        after=after[:b.start()]+a[0]+after[b.end():]
    return after
