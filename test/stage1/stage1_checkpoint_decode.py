"""Independent decoder for the Stage1 batch checkpoint used by regression gates."""
def random_sigma(first, index):
    mask = (1 << 53) - 1
    value = (first - 6 + index) % (mask - 5) + 6
    while True:
        value = ((value ^ (value >> 30)) * 0xbf58476d1ce4e5b9) & mask
        value = ((value ^ (value >> 27)) * 0x94d049bb133111eb) & mask
        value ^= value >> 31
        if value >= 6:
            return value


def batch(path):
    raw = path.read_bytes()
    if raw.startswith((b'ECMS1B2\0', b'ECMS1B3\0')):
        import struct
        table=[]
        for i in range(256):
            c=i
            for _ in range(8):c=(c>>1)^(0x82f63b78 if c&1 else 0)
            table.append(c)
        def crc(data):
            c=0xffffffff
            for x in data:c=table[(c^x)&255]^(c>>8)
            return c^0xffffffff
        if raw.startswith(b'ECMS1B3\0'):
            version, count, size, mode, seed = struct.unpack_from('<IIQIQ', raw, 8)
            assert version == 3 and 0 < count <= len(raw)//24 and mode in (0, 1, 2, 3, 4)
            assert bool(mode) == bool(seed)
            at = 36+size
            identity = raw[36:at].decode()
            assert crc(raw[:at]) == struct.unpack_from('<I', raw, at)[0]
            at += 4
            rows = [(0, b'')]*count
            revision = 0
            while at < len(raw):
                assert b'TXN3'.startswith(raw[at:at+4])
                if len(raw)-at < 28:
                    break
                seq, n, length, check = struct.unpack_from('<QIQI', raw, at+4)
                assert crc(raw[at:at+24]) == check and seq == revision+1
                assert 0 < n <= count and (revision or n == count) and length >= n*24
                at += 28
                end = at+length
                if end+12 > len(raw):
                    break
                assert struct.unpack_from('<Q4s', raw, end) == (seq, b'END3')
                previous = -1
                for _ in range(n):
                    i, sigma, size = struct.unpack_from('<IQQ', raw, at)
                    assert previous < i < count and rows[i][0] in (0, sigma)
                    stop = at+20+size
                    assert stop+4 <= end and crc(raw[at:stop]) == struct.unpack_from('<I', raw, stop)[0]
                    rows[i] = sigma, raw[at+20:stop]
                    previous, at = i, stop+4
                assert at == end
                revision, at = seq, end+12
            assert revision
            offset = int(mode >= 3)
            for i, (sigma, _) in enumerate(rows[offset:]):
                if mode and (offset or sigma):
                    assert sigma == (random_sigma(seed, i) if mode in (2, 4) else seed+i)
            if offset:
                descriptor = rows[0][1]
                assert rows[0][0] == 0 and descriptor.startswith(b'NTT-TASK-3' if mode == 4 else b'NTT-TASK-2')
                first, _, active, _, completed, size = struct.unpack_from('<QIIIIQ', descriptor, 10)
                assert first == seed and 42+size == len(descriptor) and completed+active < count
                assert all(bool(data) == (i < completed) for i, (_, data) in enumerate(rows[1:]))
                rows = [(0, b''.join(data for _, data in rows))]
            return identity, rows
        body=raw[:-4];assert crc(body)==struct.unpack('<I',raw[-4:])[0]
        version,count,size=struct.unpack_from('<IIQ',body,8);assert version==2
        at=24;identity=body[at:at+size].decode();at+=size;rows=[]
        for _ in range(count):
            sigma,size,checksum,flags=struct.unpack_from('<QQII',body,at);at+=24
            assert flags==0 and size<=len(body)-at
            payload=body[at:at+size];at+=size
            assert crc(payload)==checksum
            rows.append((sigma,payload))
        assert at==len(body)
        return identity,rows
    body, tail = raw.rsplit(b'CHECKSUM ', 1)
    h = 1469598103934665603
    for byte in body:
        h = ((h ^ byte)*1099511628211) & ((1 << 64)-1)
    assert int(tail) == h
    import io
    stream = io.BytesIO(body)
    assert stream.readline() == b'ECM_STAGE1_BATCH_V1\n'
    identity = stream.readline().decode().strip()
    count = int(stream.readline())
    rows = []
    for _ in range(count):
        sigma, size = map(int, stream.readline().split())
        payload = stream.read(size)
        assert len(payload) == size and stream.read(1) == b'\n'
        rows.append((sigma, payload))
    assert not stream.read()
    return identity, rows


def progressed(rows):
    import re
    for _, payload in rows:
        if payload.startswith(b'MNT1'):
            if int.from_bytes(payload[4:12], 'little'): return True
        elif payload.startswith(b'MPA-MONT-CKPT '):
            at=re.search(rb'(?m)^BITNUM=(\d+)$',payload)
            if b'STATUS=DONE\n' in payload or (at and int(at[1])>0):return True
        elif payload:
            return True
    return False


def ntt_inflight(path):
    """Return the real sigmas and native snapshot inside a Stage1 NTT task."""
    import struct
    _, rows = batch(path)
    payload = rows[0][1]
    magic = payload[:len(b"NTT-TASK-1")]
    if magic not in (b"NTT-TASK-1", b"NTT-TASK-2", b"NTT-TASK-3"):
        return [sigma for sigma, _ in rows], payload
    first, preferred, curves, capacity, completed, size = struct.unpack_from(
        "<QIIIIQ", payload, len(magic))
    start = len(magic) + struct.calcsize("<QIIIIQ")
    assert len(rows) == 1 and curves <= capacity <= preferred <= 512
    assert start + size <= len(payload)
    indices = range(completed, completed + curves)
    sigmas = [random_sigma(first, i) if magic == b"NTT-TASK-3" else first + i for i in indices]
    return sigmas, payload[start:start + size]


def checkpoint_cursor(path):
    import struct
    # The task checkpoint embeds the production Edwards NAF payload unchanged.
    try:
        _, data = ntt_inflight(path)
    except (OSError, AssertionError, ValueError, struct.error):
        return 0
    marker = b"ECMNTTE1"
    start = data.find(marker)
    if start < 0 or len(data) < start + len(marker) + 12:
        return 0
    length, window, cursor = struct.unpack_from("<III", data, start + len(marker))
    return cursor if window == 6 and 0 < cursor < length else 0
