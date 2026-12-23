"""Read actual Stage2 host modules for source and CPU allocation proofs.

This is test instrumentation only. Production builds compile complete modules.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test/support'))

from cpp_source import mask, balanced, block, units

ROOT = Path(__file__).resolve().parents[2]
STAGE2 = ROOT / 'src/cuda/stage2'


def signature(text):
    clean = mask(text)
    opening = clean.index('(')
    end = balanced(clean, opening, '(', ')') + 1
    name = re.search(r'((?:\w+::)*(?:~?\w+|operator=))\s*$', clean[:opening])[1]
    body = clean.index('{', end)
    return name, opening, end, body


def native_view():
    """Test-only view of real fields/methods for the existing CPU CUDA doubles.

    Every body comes from a complete current production module. No frozen or
    handwritten allocation implementation substitutes for the current source.
    """
    paths = sorted(p for p in STAGE2.iterdir() if p.suffix in ('.h', '.cpp'))
    implementations = {}
    free = []
    for path in paths:
        if path.suffix != '.cpp':
            continue
        for kind, _, _, value in units(path.read_text(encoding='utf-8-sig')):
            if kind == 'func':
                name, _, ep, bp = signature(value)
                if '::' in name:
                    implementations[name] = (value[ep:bp], value[bp:])
                else:
                    free.append(value)

    def restore(value, parent=''):
        clean = mask(value)
        cls = re.match(r'struct\s+(\w+)', clean)[1]
        prefix = parent + cls + '::'
        opened = clean.index('{')
        closed = balanced(clean, opened, '{', '}')
        inner = value[opened + 1 : closed]
        edits = []
        for kind, a, b, item in units(inner):
            if kind == 'type' and re.match(r'struct\s+\w+', mask(item)):
                edits.append((a, b, restore(item, prefix)))
            elif kind == 'decl' and '(' in mask(item):
                c = mask(item)
                op = c.index('(')
                ep = balanced(c, op, '(', ')') + 1
                found = re.search(r'(~?\w+)\s*$', c[:op])
                if found and prefix + found[1] in implementations and '=' not in c[ep:]:
                    suffix, body = implementations[prefix + found[1]]
                    if '\n' in body:
                        lines = body.splitlines()
                        body = '\n'.join([lines[0]] + ['    ' + line if line else '' for line in lines[1:]])
                    # Constructor initializers live in the definition; qualifiers
                    # for other methods already live in their declaration.
                    init = suffix if ':' in mask(suffix) else ''
                    edits.append((a, b, item.rstrip().removesuffix(';') + init + body))
        for a, b, item in sorted(edits, reverse=True):
            inner = inner[:a] + item + inner[b:]
        return value[: opened + 1] + inner + value[closed:]

    classes = []
    for path in paths:
        if path.suffix != '.h':
            continue
        for kind, _, _, value in units(path.read_text(encoding='utf-8-sig')):
            if kind == 'type' and re.match(r'struct\s+\w+', mask(value)):
                classes.append(restore(value))
    return '\n\n'.join(classes + free), paths


NTT_FILES = [ROOT / 'src/cuda/ntt/runtime.h', ROOT / 'src/cuda/ntt/runtime.cpp']


def declaration(text, name):
    clean = mask(text)
    found = re.search(r'^struct ' + name + r'\b[^;{]*\{', clean, re.M)
    end = balanced(clean, clean.index('{', found.start()), '{', '}') + 2
    return text[found.start() : end]


def function(text, name):
    clean = mask(text)
    for found in re.finditer(r'\b' + name + r'\s*\(', clean):
        end = balanced(clean, clean.index('(', found.start()), '(', ')') + 1
        while clean[end].isspace():
            end += 1
        if clean[end] != '{':
            continue
        start = clean.rfind('\n', 0, found.start()) + 1
        return text[start : balanced(clean, end, '{', '}') + 1]
    raise ValueError('missing current NTT function: ' + name)


def arena_source():
    header, runtime = [p.read_text(encoding='utf-8-sig') for p in NTT_FILES]
    names = ['ntt_arena_bufs', 'ntt_arena_pin_smem', 'ntt_arena_fuse', 'ntt_trim_fuse_headroom']
    prototypes = []
    for name in names:
        # The canonical defaults live only in the module header.
        found = re.search(r'^[^\n;{}]*\b' + name + r'\([^;]+;', header, re.M)
        prototypes.append(found[0])
    methods = runtime[
        runtime.index('void NttArena::drop_carry_scratch(') : runtime.index(
            'unsigned int ntt_gl_reduce_requested_mode('
        )
    ]
    return '\n'.join(
        [
            function(runtime, 'ecm_ntt_carry_residual_mode'),
            declaration(header, 'NttWorkspacePolicy'),
            declaration(header, 'NttArena'),
            *prototypes,
            methods,
            *(function(runtime, name) for name in names),
        ]
    )


def fuse_source():
    header, runtime = [p.read_text(encoding='utf-8-sig') for p in NTT_FILES]
    begin = runtime.index('void fuse_base_allocate(')
    end = runtime.index('unsigned long long fuse_grid(')
    functions = runtime[begin:end]
    # Retain the header's defaults after moving the definitions out of line.
    prototypes = []
    for name in ['fuse_describe', 'fuse_init']:
        prototypes.append(re.search(r'^void ' + name + r'\([^;]+;', header, re.M)[0])
    return '\n'.join(
        [
            declaration(header, 'FuseOverrides'),
            declaration(header, 'FuseCtx'),
            declaration(header, 'FuseBaseStats'),
            'bool fuse_compact_scratch();',
            'FuseBaseStats g_fuse_base;',
            *prototypes,
            functions,
        ]
    )


def remove_table_launches(text):
    clean = mask(text)
    spans = []
    for found in re.finditer(r'\becm_launch_build_\w+_kernel\s*\(', clean):
        end = balanced(clean, clean.index('(', found.start()), '(', ')') + 1
        if clean[end] != ';':
            raise ValueError('unexpected table launch statement')
        spans.append((found.start(), end + 1))
    for begin, end in reversed(spans):
        text = text[:begin] + '(void)0;' + text[end:]
    return text, len(spans)
