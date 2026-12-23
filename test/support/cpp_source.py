"""Position-preserving helpers for tests that inspect C++ sources."""

import re


def mask(source):
    return re.sub(
        r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
        lambda m: ''.join('\n' if c == '\n' else ' ' for c in m[0]),
        source,
        flags=re.S,
    )


def balanced(source, start, left, right):
    depth = 0
    for i in range(start, len(source)):
        if source[i] == left:
            depth += 1
        elif source[i] == right:
            depth -= 1
            if not depth:
                return i
    raise AssertionError('unbalanced source')


def units(text):
    clean = mask(text)
    i = 0
    while i < len(text):
        while i < len(text) and clean[i].isspace():
            i += 1
        if i == len(text):
            break
        start = i
        if clean[i] == '#':
            end = clean.index('\n', i) + 1
            while clean[end - 2] == '\\':
                end = clean.index('\n', end) + 1
            yield 'pp', start, end, text[start:end]
            i = end
            continue
        paren = bracket = 0
        while i < len(text):
            c = clean[i]
            if c == '(':
                paren += 1
            elif c == ')':
                paren -= 1
            elif c == '[':
                bracket += 1
            elif c == ']':
                bracket -= 1
            if not paren and not bracket:
                if c == ';':
                    i += 1
                    yield 'decl', start, i, text[start:i]
                    break
                if c == '{':
                    end = balanced(clean, i, '{', '}') + 1
                    lead = clean[start:i]
                    if re.match(r'(?:struct|class|enum)\b', lead):
                        end = clean.index(';', end) + 1
                        kind = 'type'
                    elif re.match(r'namespace\b', lead):
                        kind = 'namespace'
                    elif not re.search(r'\)\s*(?:const\s*)?(?:noexcept\s*)?$', lead):
                        i = end
                        continue
                    else:
                        kind = 'func'
                    yield kind, start, end, text[start:end]
                    i = end
                    break
            i += 1
        else:
            raise ValueError('unparsed declaration: ' + text[start : start + 100])


def block(text, start):
    """Extract a uniquely anchored native allocation/lookup block."""
    if text.count(start) != 1:
        raise ValueError('native anchor is not unique: ' + start)
    begin = text.index(start)
    clean = mask(text)
    opened = clean.index('{', begin)
    return text[begin : balanced(clean, opened, '{', '}') + 1]
