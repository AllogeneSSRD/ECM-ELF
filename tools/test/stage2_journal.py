"""Independent little-endian reader for completed Stage2 test artifacts."""
import shlex
from struct import pack


def crc(data):
    value = 0xffffffff
    for byte in data:
        value ^= byte
        for _ in range(8):
            value = (value >> 1) ^ (0x82f63b78 if value & 1 else 0)
    return value ^ 0xffffffff


def decode(path):
    data = path.read_bytes()
    at = 0
    targets, curves, publications, sources = [], {}, {}, {}
    frames = []

    def take(length):
        nonlocal at
        assert at + length <= len(data)
        at += length
        return data[at-length:at]

    def number(width=8):
        return int.from_bytes(take(width), 'little')

    def text():
        return take(number()).decode('utf-8')

    assert take(8) == b'ECMS2J02'
    take(8)
    assert number(4) == crc(data[:16])
    while at < len(data):
        frames.append(at)
        assert take(4) == b'TXS2' and number() == len(frames)
        length = number()
        assert number(4) == crc(data[frames[-1]:frames[-1]+20])
        start, end = at, at + length
        while at < end:
            kind = take(1)
            if kind == b'T':
                targets.append(text())
            elif kind == b'S':
                key = text()
                sources[key] = dict(status=number(4), modulus=text(), consumed=number(4),
                                    skip=number(), count=number(4), prefix=number(4),
                                    pending=number(), pending_count=number(4),
                                    factor=number(), part_end=number())
            elif kind == b'C':
                key = targets[number()], number()
                assert key not in curves
                curves[key] = dict(point=number(), lower=number(), upper=number(),
                                   report=text(), outcome_key=text())
            elif kind == b'A':
                publication = publications[text()]
                assert not publication["published"] and not publication["pending"]
                publication.update(pending=1, offset=number(), anchor=take(number()))
            elif kind == b'K':
                publication = publications[text()]
                assert publication["pending"]
                publication.update(published=1, pending=0, report="", offset=0, anchor=b"")
            elif kind == b'P':
                key = text()
                publications[key] = dict(published=number(4), path=text(), report=text(),
                                         pending=number(4), offset=number(), anchor=take(number()))
            else:
                raise AssertionError(kind)
        assert at == end and number(4) == crc(data[start:end])
        assert number() == len(frames) and take(4) == b'ENDS'
    return dict(curves=curves, sources=sources, publications=publications, frames=frames)


def migrate_fixture(path, part_end=3):
    """Create a sealed test source before other processes hold the file."""
    _, line = path.read_text().splitlines()
    key, status, modulus, total, skip, count, prefix, pending, n, factor = shlex.split(line)

    def string(value):
        return pack('<Q', len(value)) + value.encode('ascii')

    def checked(data):
        return data + pack('<I', crc(data))

    source = b'S' + string(key) + pack('<I', int(status)) + string(modulus)
    source += pack('<IQIIQIQQ', *map(int, (total, skip, count, prefix, pending, n, factor)), part_end)
    path.write_bytes(checked(b'ECMS2J02' + pack('<Q', 1)) +
                     checked(b'TXS2' + pack('<QQ', 1, len(source))) +
                     checked(source) + pack('<Q', 1) + b'ENDS')
