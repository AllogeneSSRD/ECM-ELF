"""Audit current source dependencies and application, GUI and public interfaces.

Compiler dependency records and worker tests cover runtime and SDK contracts.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
CURRENT_INCLUDE_ROOTS = ('include', 'src', 'src/cuda/runtime', 'src/cuda',
                         'third_party/cgbn/include', 'third_party/cgbn/include/cgbn')
SUFFIXES = {'.h', '.hpp', '.cuh', '.cu', '.cpp', '.inl', '.inc', '.def'}
PUBLIC_IMPLEMENTATION_ROOTS = {'stage1': 'src/common', 'stage2': 'src/common'}


def read(path):
    return (ROOT / path).read_text(encoding='utf-8-sig')


def code(path):
    """Ignore comments and quoted text when checking for forbidden identifiers."""
    return re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*.*?\*/|//[^\n]*', ' ', read(path), flags=re.S)


def check_interfaces():
    host = ('stage1/task.h', 'stage1/selection.h', 'stage1/scalar.h', 'stage1/progress.h',
            'stage2/probability.h', 'platform/logging.h', 'platform/program_version.h',
            'application/configuration/runtime.h', 'stage1/gpu_backend.h')
    for header in host:
        path = 'include/ecm/' + header
        assert not re.search(r'\b(?:__global__|__device__|dim3|cudaStream_t|cudaEvent_t|cgbn_t)\b', code(path)), path
        for inc in re.findall(r'(?m)^\s*#\s*include\s*"([^"]+)"', read(path)):
            assert '..' not in Path(inc).parts and (ROOT / 'include' / inc).is_file(), (path, inc)
    for name in ('scalar', 'progress'):
        public = read(f'include/ecm/stage1/{name}.h')
        assert not re.search(r'__device__|__global__|cuda\w+_t|mpz_export\(|snprintf\(|std::isfinite\(', public), name
        assert not re.search(r'#\s*include\s*["<].*(?:cuda|src/)', public), name
    for name in ('host_math', 'checkpoint', 'output'):
        header = read(f'src/cuda/stage1/montgomery/{name}.h')
        assert not re.search(r'#\s*include[^\n]*(?:cgbn\.h|cuda\.h|cuda_runtime|launch\.h)', header), name
    for name in ('io/stage2_checkpoint.h', 'platform/fingerprint.h'):
        header = read('include/ecm/' + name)
        assert not re.search(r'#\s*include[^\n]*(?:windows|bcrypt|fstream|cuda)', header, re.I), name
        assert 'CreateFile' not in header and 'MoveFileEx' not in header, name
    results = read('include/ecm/io/results.h')
    assert not re.search(r'#\s*include[^\n]*(?:windows|src/|cuda|cgbn)', results)
    assert not re.search(r'inline |std::ofstream|std::ifstream|directory_iterator|WriteFile\(', results)
    process = 'include/ecm/stage2/curve_process.h'
    assert not re.search(r'\b(?:Options|Settings|HANDLE|LONG|cuda|mpz_t)\b', code(process))
    assert not re.search(r'#\s*include.*(?:gmp|windows|cuda)', read(process))
    assert '#include <ecm.h>' in read('src/application/stage2/cpu_driver.cpp')
    assert not (ROOT / 'include/ecm.h').exists()


def check_gui():
    app = 'src/gui/legacy/app.cpp'
    controller = 'src/gui/shared/worker_controller.cpp'
    header = read('src/gui/shared/worker_controller.h')
    assert not re.search(r'\b(?:proc|WorkerProc)\b', code(app))
    assert not re.search(r'ImGui|Localization|GpuMonitor|\bloc_\b|\bstatus_\b', code(controller))
    assert 'const std::vector<WorkerView> &workers() const' in header
    assert header.index('private:') < header.index('std::unique_ptr<WorkerProc> proc;')
    assert not re.search(r'#\s*include.*(?:toml_file|ecm_config_generated|ecm_toml)', header)
    assert header.count('ecm_config::defaults::gui_graceful_stop_ms') == 2
    assert header.count('ecm_config::defaults::gui_NumWorkers') == 2
    assert re.search(r'WorkerController::configure\([^)]*\)\s*{\s*if\s*\(busy\(\)\)\s*throw', code(controller))
    ui = re.sub(r'\s+', '', code(app))
    assert 'controller_.start(w.index);' in ui and 'controller_.force_close();' in ui
    assert 'worker_ui_[n.worker].hit_flash_until=n.at_ms+5000;' in ui
    assert 'WorkerNotice::Kind::StageChanged)worker_ui_[n.worker]=WorkerUi{};' in ui


def check_build_paths():
    """CMake accepts nonexistent include directories even when a build happens to succeed."""
    manifests = ('CMakeLists.txt', 'tools/build/internal/sources.cmake',
                 'tools/build/internal/ecm_cpu_stage2.cmake', 'tools/build/internal/ecm_stage2_cpu_host.cmake',
                 'tools/build/gwnum/CMakeLists.txt', 'tools/bench/CMakeLists.txt', 'test/CMakeLists.txt',
                 'Android/ECM/app/src/main/cpp/CMakeLists.txt')
    # Only literal repository paths. Let CMake resolve variables and generated files.
    literal = re.compile(r'(?<![\w./-])(?:\$\{(?:CMAKE_SOURCE_DIR|MPA_ROOT)\}/)?(src(?:/[\w.-]+)+)(?=\s|$|["\)])')
    for name in manifests:
        for number, line in enumerate(read(name).splitlines(), 1):
            for path in literal.findall(line.partition('#')[0]):
                assert (ROOT / path).exists(), ('missing CMake source or include directory', name, number, path)


def check_gui_catalog(graph):
    """The v2 source package is assembled from its pre-build source snapshot."""
    builder = read('tools/build/internal/build_gui_v2.ps1')
    catalog = set()
    for group, path in re.findall(r"^\$catalog\s*\+?=\s*(?:@\(([^)]*)\)|'([^']+)')", builder, re.M):
        catalog.update(re.findall(r"'([^']+)'", group) if group else [path])
    assert catalog, 'GUI v2 build source catalog not found'
    missing = sorted(name for name in catalog if name.startswith(('src/', 'include/'))
                     and not (ROOT/name).exists())
    assert not missing, ('stale GUI v2 source catalog entries', missing)

    roots = tuple(ROOT/'src/gui'/folder for folder in ('v2', 'shared'))
    pending = [path for path in graph if any(path.is_relative_to(root) for root in roots)]
    seen = set()
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        relative = path.relative_to(ROOT)
        assert any(p.as_posix() in catalog for p in (relative, *relative.parents)), (
            'GUI v2 dependency absent from source package', relative)
        pending.extend(graph[path])


def check_stage2():
    path = ROOT / 'src/application/stage2'
    sources = {p.name: code(p) for p in path.glob('*.cpp')}
    for name in ('task.cpp', 'process.cpp'):
        assert not re.search(r'ecm_toml|ecm_queue_config|ecm_config_generated|\bSettings\b', sources[name]), name
    assert not re.search(r'ecm_toml|ecm_queue_config|application/configuration|\bSettings\b',
                         sources['gpu_planning.cpp'])
    defaults = re.sub(r'\s+', '', code('src/common/stage2/types.h'))
    assert 'structTaskDefaults{uint64_tb2,arena,owner_mb;};' in defaults
    # Platform-specific handlers share one owner, independent of the CPU/GPU entry points.
    for declaration in (r'volatile\s+LONG\s+stop_requests\s*=\s*0\s*;',
                        r'volatile\s+std::sig_atomic_t\s+stop_requests\s*=\s*0\s*;',
                        r'HANDLE\s+inherited_stop_event\s*=\s*nullptr\s*;'):
        owners = [name for name, text in sources.items() for _ in re.finditer(declaration, text)]
        assert owners == ['process_control.cpp'], (declaration, owners)
    task = sources['task.cpp']
    assert len(re.findall(r'^int run_tasks\(', task, re.M)) == 1
    # Direct request fields must retain their identity across the worker boundary.
    projection = task.split('CurveProcessRequest curve_request(', 1)[1].split('int child_run(', 1)[0]
    pairs = set(re.findall(r'request\.(\w+)\s*=\s*o\.(\w+)\s*;', projection))
    assert len(pairs) == 66 and all(dst == src for dst, src in pairs), sorted(pairs)


def check_stage1():
    task = read('src/common/stage1/task.cpp')
    entry = read('src/main.cpp')
    driver = read('src/application/stage1/driver.cpp')
    queue = read('src/application/stage1/queue.cpp')
    assert 'run_worktodo(' not in entry and 'run_stage1_task(' not in entry
    assert 'ecm_stage1_app::run(' in entry
    assert 'run_worktodo(' in driver
    assert len(re.findall(r'^TaskResult run_stage1_task\(', task, re.M)) == 1
    assert len(re.findall(r'^int run_worktodo\(', queue, re.M)) == 1
    assert not re.search(r'^int run_worktodo\(', driver, re.M)
    for source in (driver, queue):
        assert len(re.findall(r'\brun_stage1_task\s*\(', source)) == 1
        assert not re.search(r'run_stage1_impl|Stage1TaskSession|class .*Runner', source)
    assert 'Stage1TaskSession' not in task
    assert 'ecm_stage1_checkpoint::Context session;' in task
    assert 'deps.execute(request, execution, session)' in task
    assert 'struct Context::State' in read('src/io/stage1_checkpoint.cpp')
    for path in ('src/io/stage1_checkpoint.cpp', 'src/io/exponent_cache.cpp'):
        text = read(path)
        assert 'thread_local' not in text and 'g_cache_dir' not in text, path
    parser = read('src/application/stage1/arguments.cpp')
    assert 'ecm_runtime_config()' not in parser and 'ecm_exp_cache_set_dir' not in parser
    assert 'fopen(' not in parser and 'ofstream' not in parser
    assert 'ecm_sync_save_files' not in read('src/io/worktodo.cpp')
    assert 'ecm_save::verified_snapshot' in queue and 'ecm_worktodo_store_completion' in queue
    for source in (entry, driver, queue):
        assert 'NextQueueTask' not in source and 'run_queue_workflow' not in source
    for backend in ('cpu', 'cuda'):
        for curve in ('edwards', 'montgomery'):
            path = f'src/{backend}/stage1/{curve}/workflow.cpp'
            workflow = read(path)
            assert 'ComputationResult' in workflow and 'LegacyExecutionResult' not in workflow, path
            assert 'take_computation_result' not in workflow, path
            assert 'publish_save(' not in workflow and 'append_save_lines' not in workflow, path
    sources = read('tools/build/internal/sources.cmake')
    common = sources.split('set(ECM_STAGE1_COMMON_SOURCES', 1)[1].split(')', 1)[0].split()
    assert not any(path.startswith(('src/opencl/', 'src/cuda/')) for path in common), (
        'CPU and GPU modules share the host source list', common)
    cmake = read('CMakeLists.txt')
    opencl = cmake.split('set(_ecm_opencl_stage1_sources', 1)[1].split(')', 1)[0].split()
    assert opencl.count('src/opencl/stage1/montgomery/checkpoint.cpp') == 1
    module = cmake.split('function(ecm_gpu_module_target ', 1)[1].split('endfunction()', 1)[0]
    assert module.count('src/application/module_exports.cpp') == 1
    assert 'src/application/module_loader.cpp' not in module
    for name in ('scalar', 'progress'):
        assert common.count(f'src/common/stage1/{name}.cpp') == 1, name


def check_test_targets():
    """Test helpers must stay opt-in even in independent GUI builds."""
    for gui in ('legacy', 'v2'):
        cmake = read(f'src/gui/{gui}/CMakeLists.txt')
        helpers = [target for target in re.findall(
            r'add_(?:library|executable)\s*\(([^)]+)\)', cmake) if '/test/gui/' in target]
        assert helpers, ('no GUI test targets found', gui)
        for target in helpers:
            assert 'EXCLUDE_FROM_ALL' in target.split(), ('GUI helper built by default', target)
    for path in ('CMakeLists.txt', 'src/gui/v2/CMakeLists.txt', 'src/gui/legacy/CMakeLists.txt',
                 'src/diagnostics/CMakeLists.txt', 'src/common/group_order/CMakeLists.txt'):
        for source in re.findall(r'\btest/[\w./-]+\.(?:cpp|cu|h)\b', read(path)):
            assert (ROOT / source).is_file(), ('missing test source', path, source)


def main():
    if not __debug__:
        raise RuntimeError('architecture tests require Python assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    assert sorted(p.name for p in (ROOT/'src').iterdir() if p.is_file()) == ['main.cpp'], \
        'src root is reserved for the application entry; tests belong under test/'
    check_test_targets()
    files = sorted(p.resolve() for folder in ('include/ecm', 'src', 'kernels/cuda')
                   for p in (ROOT/folder).rglob('*') if p.suffix in SUFFIXES)
    source_set = set(files)
    roots = [ROOT/p for p in CURRENT_INCLUDE_ROOTS]
    graph = {}
    public = []
    edges = []
    for path in files:
        name = path.relative_to(ROOT).as_posix()
        exposed = path.is_relative_to(ROOT/'include/ecm')
        if exposed:
            public.append(name)
            # Every exposed family has a corresponding implementation family;
            # header-only models need not invent a same-named .cpp.
            family = path.parent.relative_to(ROOT/'include/ecm')
            family_root = family.parts[0] if family.parts else ''
            implementation = ROOT/PUBLIC_IMPLEMENTATION_ROOTS.get(family_root, 'src')/family
            if family.as_posix() == 'application/configuration':
                # Retain the public runtime header path for existing consumers.
                assert (ROOT/'src/common/runtime_config.cpp').is_file()
            else:
                assert implementation.is_dir(), name
        graph[path] = []
        for delimiter, inc in re.findall(r'(?m)^\s*#\s*include\s*(["<])([^">]+)[">]',
                                         path.read_text(encoding='utf-8-sig')):
            inc = inc.replace('\\', '/')
            assert 'test' not in inc.lower().split('/')[:-1], ('production depends on tests', name, inc)
            assert delimiter != '<' or not inc.startswith('.'), ('relative angle include', name, inc)
            assert not any(part in inc for part in ('tools/bench/',
                'tools/experiments/', '.refactor/')), (name, inc)
            search = ([path.parent/inc] if delimiter == '"' else [])+[r/inc for r in roots]
            target = next((p.resolve() for p in search
                           if p.is_file()), None)
            if inc.startswith(('ecm/', 'application/', 'gui/')) or 'kernels/cuda/' in inc:
                assert target is not None, (name, inc)
            if target is not None:
                assert not target.is_relative_to(ROOT / 'test'), ('production depends on tests', name, target)
            if target not in source_set:
                continue  # SDK/system/third-party dependency; checked by builds.
            if exposed:
                assert target.is_relative_to(ROOT/'include/ecm'), (name, inc)
            dependency = target.relative_to(ROOT).as_posix()
            if dependency.startswith(('src/cuda/', 'src/opencl/')):
                if name.startswith('src/common/') and path.suffix in ('.h', '.hpp', '.cuh', '.inl'):
                    raise AssertionError(('shared header includes private GPU code', name, dependency))
                if name.startswith(('src/cuda/', 'src/opencl/')):
                    assert path.relative_to(ROOT).parts[1] == target.relative_to(ROOT).parts[1], (
                        'GPU backend includes another backend', name, dependency)
            if dependency.startswith('src/gui/'):
                assert name.startswith('src/gui/'), ('non-GUI depends on GUI', name, dependency)
                assert dependency.split('/')[2] in (name.split('/')[2], 'shared'), (
                    'GUI depends on another frontend', name, dependency)
            if dependency.startswith('src/application/'):
                assert name == 'src/main.cpp' or name.startswith('src/application/'), (
                    'private application dependency', name, dependency)
            graph[path].append(target)
            edges.append([name, target.relative_to(ROOT).as_posix()])
    visited = set()
    active = []

    def visit(path):
        assert path not in active, [str(p.relative_to(ROOT)) for p in active+[path]]
        if path in visited:
            return
        active.append(path)
        for child in graph[path]:
            visit(child)
        active.pop()
        visited.add(path)

    for path in graph:
        visit(path)
    for old in ('src/ecm/storage', 'include/ecm/storage', 'src/core', 'src/ecm/cpu', 'src/ecm/cuda',
                'src/application/gui', 'src/application/gui_shared', 'src/application/gui_v2'):
        assert not [p for p in (ROOT/old).rglob('*') if p.is_file()], old
    check_stage1()
    check_stage2()
    check_interfaces()
    check_gui()
    check_gui_catalog(graph)
    check_build_paths()
    result = dict(complete=True, files=len(files), public_headers=len(public),
                  include_edges=len(edges), include_cycles=0, public_private_edges=0,
                  task_entry_points=1, queue_entry_points=1,
                  gpu_runs=0, scope='project textual include graph; system/SDK edges are build-validated',
                  sources={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in files}, edges=edges)
    (args.output/'result.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('sources', 'edges')}))


if __name__ == '__main__':
    main()
