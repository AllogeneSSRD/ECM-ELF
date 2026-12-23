"""Validate current CUDA module boundaries without using Git history or a device."""

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
CUDA = ROOT / 'src/cuda'
STAGE1 = CUDA / 'stage1'
STAGE2 = CUDA / 'stage2'
sys.path.insert(0, str(ROOT / 'test/support'))
from cpp_source import mask, units


def read(path):
    return path.read_text(encoding='utf-8-sig')


def includes(path):
    return re.findall(r'^\s*#\s*include\s*"([^"]+)"', read(path), re.M)


def check_consumer(path, name):
    target = (path.parent / name).resolve()
    if target.suffix in ('.cu', '.cpp', '.inl'):
        raise AssertionError(('implementation inclusion', path, name))
    if path.is_relative_to(ROOT / 'tools/experiments') and target.is_relative_to(STAGE2):
        if target.parent != STAGE2 / 'device' and not (
            target.parent == STAGE2
            and target.name
            in {'json_quote.h', 'plain_scale.h', 'stage2_scalar.cuh', 'launch.h', 'ntt_counts.h'}
        ):
            raise AssertionError(('private host dependency', path, name))


class CudaBoundaries(unittest.TestCase):
    def test_stage1_modules(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder).resolve()
            (out / '.gitignore').write_text('*\n', encoding='ascii')
            inventory = out / 'cuda_sources.json'
            scripts = ROOT / 'tools/build/internal'
            subprocess.run(
                [
                    'cmake',
                    f'-DECM_CUDA_SOURCES_OUTPUT={inventory.as_posix()}',
                    '-P',
                    scripts / 'sources.cmake',
                ],
                cwd=out,
                check=True,
            )
            groups = json.loads(read(inventory))['groups']
            sources = groups['STAGE1_CUDA'] + groups['STAGE1_PRAC']
            self.assertEqual(len(sources), len(set(sources)))
            for source in sources:
                self.assertTrue((ROOT / source).is_file(), source)
            subprocess.run(
                [
                    'cmake',
                    f'-DECM_STAGE1_MODULES_OUTPUT={out.as_posix()}',
                    '-DECM_CUDA_FULL_BUILD=ON',
                    '-DECM_CUDA_ENABLE_PRAC=ON',
                    '-DCMAKE_CUDA_COMPILER_VERSION=13.3',
                    '-P',
                    scripts / 'cuda_modules.cmake',
                ],
                cwd=out,
                check=True,
            )
            modules = json.loads(read(out / 'cuda_modules/stage1/modules.json'))['modules']
            self.assertEqual(len(modules), 161)
            self.assertEqual(len({m['label'] for m in modules}), 161)
            self.assertEqual(sum(m['curve'] == 'edwards' for m in modules), 32)
            self.assertEqual(sum(m['family'] == 'ladder' for m in modules), 93)
            self.assertEqual(sum(m['family'].startswith('prac_') for m in modules), 36)
            templates = groups['STAGE1_TEMPLATES'] + groups['STAGE1_PRAC_TEMPLATES']
            pending = [ROOT / name for name in templates] + [Path(m['source']) for m in modules]
            visited = set()
            while pending:
                path = pending.pop().resolve()
                if path in visited:
                    continue
                visited.add(path)
                text = read(path)
                if path == CUDA / 'arithmetic/cgbn/types.cuh':
                    self.assertIn('#if !defined(__CUDA_ARCH__)\n#include <gmp.h>\n#endif', text)
                else:
                    self.assertNotRegex(text, r'#\s*include\s*[<"]gmp\.h', path)
                self.assertNotRegex(mask(text), r'\bmpz_\w*|EcmEdwardsProgress|ecm_stage1_checkpoint', path)
                for name in includes(path):
                    target = next(
                        (p.resolve() for p in (path.parent / name, ROOT / 'include' / name) if p.is_file()),
                        None,
                    )
                    self.assertIsNotNone(target, (path, name))
                    self.assertTrue(
                        target.is_relative_to(CUDA / 'arithmetic')
                        or target == ROOT / 'src/common/stage1/montgomery/prac/descriptor.h'
                        or target == CUDA / 'dispatch/tiers.def'
                        or target == CUDA / 'runtime/launch.h'
                        or (
                            target.is_relative_to(STAGE1)
                            and (
                                target.suffix == '.cuh'
                                or target.name in {'launch.h', 'naf.h', 'domain.h', 'host_wait.h', 'api.h'}
                            )
                        ),
                        (path, target),
                    )
                    pending.append(target)

    def test_host_dispatch(self):
        mont = STAGE1 / 'montgomery'
        registry = mask(read(mont / 'registry.cu'))
        self.assertNotRegex(
            registry, r'__global__|__device__|\bmpz_\w*|EcmEdwardsProgress|ecm_stage1_checkpoint'
        )
        self.assertNotRegex(mask(read(mont / 'prac/dispatch.cu')), r'__global__|__device__|\bmpz_\w*')
        self.assertNotRegex(
            mask(read(mont / 'prac/domain.h')), r'#\s*include|\b(?:struct|class|inline|static)\b|\('
        )
        for folder in (STAGE1 / 'edwards', mont, mont / 'prac'):
            for path in folder.iterdir():
                if path.suffix in ('.cpp', '.cu', '.inl', '.h') and path != mont / 'registry.cu':
                    self.assertNotRegex(mask(read(path)), r'__global__|__device__|<<<', path)

    def test_stage2_dependencies(self):
        for path in STAGE2.iterdir():
            if path.suffix not in ('.cpp', '.h', '.cuh') or path.name == 'stage2_scalar.cuh':
                continue
            with self.subTest(module=path.name):
                text = read(path)
                self.assertNotRegex(mask(text), r'__global__|__device__|<<<')
                self.assertNotRegex(text, r'#\s*include\s*"[^"\n]*(?:tools/|\.cpp"|\.cu")')
                if path.suffix == '.cpp' and path.stem not in ('engine', 'batch'):
                    self.assertNotIn('engine.h', includes(path))
                if path.suffix == '.h':
                    for kind, _, _, value in units(text):
                        if kind == 'func':
                            if path.name == 'pack_launch.h':
                                self.assertTrue(value.startswith('static void s4_launch_pack_batch('))
                            else:
                                self.assertTrue(
                                    value.startswith(('inline constexpr', 'constexpr ', 'template')),
                                    value[:80],
                                )
        self.assertNotRegex(
            mask(read(STAGE2 / 'plan.cpp')), r'\b(?:run_real|run_batched|PolyLayer|LadderCtx|mont_selftest)\b'
        )

    def test_device_dependencies(self):
        for path in (CUDA / 'ntt').iterdir():
            if path.suffix in ('.cpp', '.h'):
                self.assertNotRegex(
                    mask(read(path)), r'__global__|__device__|<<<|ecm_stage2_(?:tree|fold|gcd)|S4Ctx', path
                )
        for base in (STAGE2, CUDA / 'ntt'):
            paths = [p for p in (base / 'device').iterdir() if p.is_file()]
            self.assertTrue(paths, base)
            if base == STAGE2:
                paths.append(base / 'stage2_scalar.cuh')
            for path in paths:
                self.assertNotRegex(mask(read(path)), r'\b(?:mpz_\w*|gmp_\w*|checkpoint\w*)\b', path)
                text = read(path)
                # These CGBN translation units require GMP declarations in host compilation.
                if path.name in ('point_coop_kernels.cu', 'point_coop_ladder_kernels.cu'):
                    self.assertIn('#include <gmp.h>\n#include <ecm/cuda/cgbn.h>', text)
                    text = text.replace('#include <gmp.h>', '', 1)
                for name in re.findall(r'#\s*include\s*["<]([^">]+)', text):
                    self.assertNotRegex(name, '/src/|/tools/|gmp', path)

    def test_consumer_isolation(self):
        host_only = {
            'test/stage2/stage2_s4_program_fixture.cpp',
            'test/io/storage_concurrency_contract.cpp',
            'test/support/adapters/publication_files.cpp',
            'test/support/adapters/shared_writer_gui.cpp',
            'test/support/adapters/shared_writer_prime95.cpp',
            'test/support/adapters/shared_writer_results.cpp',
            'test/support/adapters/stage1_history_snapshot.cpp',
            'test/gui/v2/fake_worker.cpp',
            'tools/bench/mers_karatsuba.cpp',
            'tools/bench/mers_sqr_phases.cpp',
        }
        # Only these two adapters load a specific private implementation directly.
        adapters = {
            'test/support/adapters/edwards_host_wait.cu': STAGE1 / 'edwards/edwards_runtime.inl',
            'tools/experiments/cuda/stage2_point_routes_host.cpp': STAGE2 / 'options.cpp',
        }
        for folder in ('tools/experiments', 'test', 'tools/bench'):
            for path in (ROOT / folder).rglob('*'):
                if path.suffix not in ('.cu', '.cpp', '.cuh', '.h'):
                    continue
                relative = path.relative_to(ROOT).as_posix()
                if relative in host_only:
                    self.assertNotRegex(
                        read(path), r'__global__|__device__|<<<|#\s*include\s*[<"]cuda_runtime', path
                    )
                    continue
                for name in includes(path):
                    if (path.parent / name).resolve() != adapters.get(relative):
                        check_consumer(path, name)
        for path, name in [
            ('tools/experiments/bad.cuh', '../../src/cuda/stage2/scale_plain.cuh'),
            ('test/bad.cu', '../tools/experiments/cuda/ntt_variants/main.cu'),
            ('test/bad.cu', '../src/cuda/stage1/edwards/edwards_runtime.inl'),
        ]:
            with self.assertRaises(AssertionError):
                check_consumer(ROOT / path, name)

    def test_probe_interfaces(self):
        adapter = read(ROOT / 'test/support/adapters/edwards_host_wait.cu')
        self.assertEqual(adapter.count('#include "../../../src/cuda/stage1/edwards/edwards_runtime.inl"'), 1)
        self.assertIn(
            '{n,scalar,states,count,done,snapshot_cursor,chunk,nullptr,nullptr,&plan,doubling,metrics,nullptr,false}',
            adapter,
        )
        self.assertNotRegex(
            mask(adapter), r'\bcuda(?:Malloc|Free|Memcpy|DeviceSynchronize|EventSynchronize)\s*\('
        )
        self.assertIn('active_hooks=previous;', adapter)
        self.assertIn('active_hooks=&hooks;', adapter)
        self.assertNotIn('s2g_chain_rotate_kernel', read(STAGE2 / 'device/giant_chain.cuh'))
        experiment = ROOT / 'tools/experiments/cuda/stage2_tree'
        owner = read(experiment / 'giant_variant.cu')
        self.assertIn('namespace ecm_stage2_giant_experiment {', owner)
        self.assertIn('#include "giant_point.cuh"', owner)
        self.assertNotIn('src/cuda/', owner)
        probe = read(ROOT / 'test/stage2/stage2_giant_point_probe.cu')
        self.assertEqual(
            probe.count(
                'S2GDeviceConstants constants{};CK(ecm_stage2_copy_constants(&constants,sizeof(constants)));'
            ),
            1,
        )
        self.assertIn('if constexpr(NW==64 || NW==128 || NW==256)', probe)
        self.assertIn('ecm_launch_s2g_chain_kernel<NW,true>(cfg,', probe)
        self.assertFalse((STAGE2 / 'stage2_d_model.cuh').exists())

        def policy(path):
            text = re.sub(r'^\s*#\s*(?:include|pragma once)[^\n]*', '', read(path), flags=re.M)
            tokens = re.findall(
                r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*.*?\*/|//[^\n]*|\w+|\S', text, re.S
            )
            return [token for token in tokens if not token.startswith(('//', '/*'))]

        self.assertEqual(policy(STAGE2 / 'scale_plain.cuh'), policy(experiment / 'plain_scale.cuh'))


if __name__ == '__main__':
    unittest.main()
