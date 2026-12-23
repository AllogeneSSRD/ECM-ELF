"""Offline PRP-CF checks. Only use a local, pre-existing Prime95 reference directory."""
import argparse
import hashlib
import json
import math
import re
import shutil
from pathlib import Path
import subprocess
import tempfile


def check_proof(directory, result):
    """Reconstruct all challenges and the Cert start independently of the C++ code."""
    p = result["exponent"]
    size = (p + 7) // 8
    m = (1 << p) - 1
    power = result["proof"]["power"]
    number = f"M{p}/" + "/".join(result["known-factors"])
    header = f"PRP PROOF\nVERSION=2\nHASHSIZE=64\nPOWER={power}\nNUMBER={number}\n".encode()
    raw = (directory / f"M{p}.proof").read_bytes()
    assert raw.startswith(header)
    assert result["proof"]["md5"] == hashlib.md5(raw).hexdigest()
    payload = raw[len(header):]
    assert len(payload) == size * (power + 1)
    a, span = 3, p
    b = int.from_bytes(payload[:size], "little")
    assert 0 < b < m
    v = b * pow(9, -1, m) % m
    assert int(result["res64"], 16) == v % (1 << 64)
    assert int(result["res2048"], 16) == v % (1 << 2048)
    digest = hashlib.sha3_256(payload[:size]).digest()
    for pos in range(size, len(payload), size):
        mid = payload[pos:pos + size]
        digest = hashlib.sha3_256(digest + mid).digest()
        h = int.from_bytes(digest[:8], "little")
        w = int.from_bytes(mid, "little")
        assert 0 < w < m
        a = pow(a, h, m) * w % m
        b = pow(w, h, m) * pow(b, 1 + span % 2, m) % m
        span = (span + 1) // 2
    assert (directory / f"M{p}.cert").read_bytes() == a.to_bytes(size, "little")
    assert result["cert"]["squarings"] == span
    assert result["cert"]["sha3-hash"] == hashlib.sha3_256(b.to_bytes(size, "little")).digest()[::-1].hex().upper()
    assert pow(a, 1 << span, m) == b
    return payload


def compare_prime95(directory, reference, p):
    result = json.loads((directory / f"M{p}.json").read_text())
    rows = [json.loads(line) for line in (reference / "results.json.txt").read_text().splitlines() if line.strip()]
    expected, = [r for r in rows if r.get("exponent") == p and r.get("worktype") == "PRP-3"
                 and r.get("known-factors") == result["known-factors"]]
    assert expected["status"] == result["status"]
    for key in ("res64", "res2048", "residue-type"):
        if key in expected:
            assert result[key] == expected[key], key
    if "proof" in expected:
        supplied, = reference.glob("*.proof")
        assert (directory / f"M{p}.proof").read_bytes() == supplied.read_bytes()
    print(f"M{p} matched Prime95 {expected['status']}, proof compared: {'proof' in expected}")


def exercise(exe, root):
    def run(*args, code=0, output=root):
        cache = [] if "--cache" in args else ["--cache", root / "cache"]
        job = subprocess.run([exe, "prpcf", *map(str, args), "--out", output, *cache],
                             cwd=root, capture_output=True, text=True, timeout=60)
        assert job.returncode == code, (args, job.stdout, job.stderr)
        if code == 0:
            result = json.loads(job.stdout)
            if "proof" in result and not result["proof"]["cache-hit"]:
                power = result["proof"]["power"]
                total = 2 * power if result["proof"]["imported"] else (1 << power) - 1 + power
                assert f"prp_proof: phase=fold done={total}/{total} " in job.stderr, job.stderr
                levels = [tuple(map(int, m)) for m in re.findall(
                    r"phase=fold done=(\d+)/\d+ .*level=(\d+)/(\d+) level_done=(\d+)/(\d+)", job.stderr)]
                assert levels, "proof generation did not report the current level"
                assert [v[0] for v in levels] == sorted(v[0] for v in levels)
                resumed = int(re.search(r"phase=fold .* resumed=(\d+)", job.stderr)[1])
                for j in range(max(1, resumed + 1), power + 1):
                    width = 2 if result["proof"]["imported"] else (1 << (j-1)) + 1
                    end = 2*j if result["proof"]["imported"] else (1 << j) - 1 + j
                    assert (end, j, power, width, width) in levels
                assert "prp_proof: phase=verify " in job.stderr
                assert "prp_proof: phase=complete " in job.stderr
            else:
                assert "prp_proof:" not in job.stderr
            return result
        return job.stderr

    for params in [("--gpu-backend", "bad"), ("--device", "0"),
                   ("--power", "3", "--power", "2"), ("--cache", "--power", "0")]:
        run(29, 233, *params, code=1)
    for bad in ["+", "-", "++1", "+10", "-10", "auto+1", "1.5", "01"]:
        run(29, 233, "--power", bad, code=1)
    run(29, 233, "--power", 0, "--cert", code=1)
    run(29, 233, "--cert", "--cert", code=1)
    for args in [("--tune",), ("--tune-file", "test.toml"),
                 ("--gpu-backend", "cuda", "--tune", "--type", "74"),
                 ("--gpu-backend", "cuda", "--type", "0")]:
        run(29, 233, *args, code=1)

    # Preflight must accept ordinary PRP and PRP-CF at wide exponents.
    cases = "PRP=1,2,26600017,-1\nPRP=1,2,150000083,-1,99,0,\"300000167\"\nPRP=1,2,260046847,-1\n"
    job = subprocess.run([exe, "prpcf", "--check"], cwd=root, input=cases, capture_output=True, text=True)
    assert job.returncode == 0 and job.stdout.count("power=9") == 1 and job.stdout.count("power=10") == 2, job
    job = subprocess.run([exe, "prpcf", "--check"], cwd=root, input="PRP=1,2,260046883,-1\n",
                         capture_output=True, text=True)
    assert job.returncode != 0 and "unsupported PRP exponent" in job.stderr, job

    # Normal verified points are durable without also rotating resume/backup.
    regular = root / "regular"
    run(7331, 458072843161, "--power", 5, "--cache", regular, "--keep-points", output=regular)
    chain = regular / "M7331-3"
    assert len(list(chain.glob("X-*.bin"))) == 32
    assert not (chain / "resume").exists() and not (chain / "backup").exists()
    # An explicit pause still rotates the checkpoint even with no proof points.
    paused = root / "paused"
    args = (7331, 458072843161, "--power", 0, "--cache", paused)
    log = run(*args, "--timings", "--stop-after", 1, code=3, output=paused)
    assert "point=0 resume=1" in log and (paused / "M7331-3" / "resume").is_file()
    assert 0 < run(*args, output=paused)["squarings"] < 7331
    assert not (paused / "M7331-3" / "resume").exists()
    # Default proof generation must not publish a Cert or prevent a later export.
    bare = root / "proof-only"
    default = run(7331, 458072843161, "--cache", bare / "cache", output=bare)
    assert default["proof"]["power"] == 5 and (bare / "M7331.proof").is_file()
    assert [f.name for f in (bare / "cache/M7331-3").glob("X-*.bin")] == ["X-7331.bin"]
    assert "cert" not in default and not (bare / "M7331.cert").exists()
    original = (bare / "M7331.proof").read_bytes()
    again = run(7331, 458072843161, "--cache", bare / "cache", "--power", "auto", "--cert", output=bare)
    assert again["squarings"] == 0 and again["proof"]["cache-hit"]
    check_proof(bare, again)
    assert original == (bare / "M7331.proof").read_bytes()
    disabled = root / "disabled"
    row = run(7331, 458072843161, "--cache", bare / "cache", "--power", 0, output=disabled)
    assert row["squarings"] == 0 and "proof" not in row and "cert" not in row
    assert not (disabled / "M7331.proof").exists() and not (disabled / "M7331.cert").exists()
    for setting, selected in [("+1", 6), ("-1", 4)]:
        dest = root / ("adjusted" + setting)
        row = run(7331, 458072843161, "--power", setting, "--cache", bare / "cache", output=dest)
        assert row["proof"]["power"] == selected and "cert" not in row
        assert row["squarings"] == 7331
        assert not (dest / "M7331.cert").exists()
    # Retain the full chain while exercising partial rebuilds from damaged caches.
    first = run(29, 233, "--power", 2, "--cert", "--keep-points")
    assert first["status"] == "C" and first["squarings"] == 29
    payload = check_proof(root, first)
    second = run(29, 233, 1103, "--power", 2, "--cert", "--keep-points")
    assert second["status"] == "P" and second["squarings"] == 0 and second["proof"]["cache-hit"]
    assert payload == check_proof(root, second)
    assert run(29, 1103, 233, "--keep-points")["status"] == "P"
    # The Type 5 comparison is different from the full Fermat res64.
    # Independently verify both sides with Python's modular arithmetic.
    for p, factors in [(11,[23]), (29,[233]), (29,[233,1103]), (7331,[458072843161])]:
        job = subprocess.run([exe, "prpcf", str(p), *map(str, factors), "--power", "0", "--timings",
                              "--cache", root/"check", "--out", root/"check"], cwd=root,
                             capture_output=True, text=True, check=True, timeout=60)
        result = json.loads(job.stdout)
        f, m = math.prod(factors), (1 << p) - 1
        expected = pow(3, f-1, m//f)
        v = pow(3, m-1, m)
        assert f"factor_bits={(f-1).bit_length()} " in job.stderr
        assert int(re.search(r"compare64=([0-9A-F]{16})", job.stderr)[1],16) == expected % (1<<64)
        assert result["status"] == ("P" if v % (m//f) == expected else "C")
        assert int(result["res2048"],16) == v % (1<<2048)
    for args in [(29, 0), (29, 1), (29, 233, 233), (29, 233, 1103, 2089),
                 (11, 7), (9, 7), (29, 233, "--power", 16), (29, "233.0")]:
        run(*args, code=1)

    def damage(file):
        data = bytearray(file.read_bytes())
        data[-5] ^= 1
        file.write_bytes(data)

    # A stopped level is durable but cannot be published as a checked proof.
    partial = root / "partial"
    resume_args = (7331, 458072843161, "--power", 5, "--cert", "--cache", partial)
    run(*resume_args, "--stop-after-level", 6, code=1, output=partial)
    pause = run(*resume_args, "--stop-after-level", 3, code=3, output=partial)
    assert "level=3/5 level_done=5/5" in pause and "phase=complete" not in pause
    outputs = [partial/f"M7331.{suffix}" for suffix in ("json", "proof", "cert")]
    assert not any(f.exists() for f in outputs)
    pending = partial / "M7331-3"
    assert not (pending / "fold-5").exists()
    damage(pending / "fold-5.level-3")
    pause = run(*resume_args, "--stop-after-level", 5, code=3, output=partial)
    assert "resumed=2 level=3/5 level_done=0/5" in pause
    assert re.search(r"phase=fold done=10/36 .*ETA=[0-9].*chain=0 resumed=2", pause), pause
    assert "phase=verify" not in pause and not any(f.exists() for f in outputs)
    # Even a well-framed but mathematically wrong final middle must fail the
    # independent check. Its level files must not poison a subsequent retry.
    broken = root / "wrong-middle"
    shutil.copytree(partial, broken)
    last = broken / "M7331-3" / "fold-5.level-5"
    record = bytearray(last.read_bytes()[:-4])
    record[-((7331 + 7)//8)] ^= 1
    crc = 0xffffffff
    for byte in record:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82f63b78 if crc & 1 else 0)
    last.write_bytes(record + (crc ^ 0xffffffff).to_bytes(4, "little"))
    fail = run(*resume_args[:-1], broken, code=1, output=broken)
    assert "resumed=5" in fail and "verification failed" in fail
    assert not (broken / "M7331-3" / "fold-5").exists() and not last.exists()
    assert not any((broken / f.name).exists() for f in outputs)
    check_proof(broken, run(*resume_args[:-1], broken, output=broken))
    # All levels present still requires the complete independent verification.
    restored = run(*resume_args, output=partial)
    assert restored["squarings"] == 0 and not restored["proof"]["cache-hit"]
    assert (partial / "M7331.proof").read_bytes() == original
    assert not list(pending.glob("fold-5.level-*"))
    assert list(pending.glob("X-*.bin")) == [pending / "X-7331.bin"]
    check_proof(partial, restored)

    path = root / "cache" / "M29-3"
    damage(path / "fold-2")
    rebuilt = run(29, 233, "--power", 2, "--cert", "--keep-points")
    assert not rebuilt["proof"]["cache-hit"] and rebuilt["squarings"] == 0
    assert payload == check_proof(root, rebuilt)
    damage(path / "X-29.bin")
    repaired = run(29, 233, "--power", 2, "--cert")
    assert not repaired["cache-hit"] and 0 < repaired["squarings"] < 29
    assert payload == check_proof(root, repaired)

    params = (7331, 458072843161, "--power", 5, "--cert")
    assert "paused" in run(*params, "--stop-after", 1000, code=3)
    assert not (root / "M7331.json").exists()
    damage(root / "cache" / "M7331-3" / "resume")
    resumed = run(*params)
    assert 0 < resumed["squarings"] < 7331 and resumed["status"] == "P"
    assert resumed["res64"] == "4093DF30A098C4AB"
    assert not any((root / "cache/M7331-3" / f).exists() for f in ("resume", "backup"))
    check_proof(root, resumed)
    source = root / "source.proof"
    source.write_bytes((root / "M7331.proof").read_bytes())
    imported = run(*params, "--import-proof", source, "--cache", root / "imported")
    assert imported["proof"]["imported"] and imported["squarings"] == 0
    assert imported["cert"] == resumed["cert"]
    damage(source)
    assert "verification failed" in run(*params, "--import-proof", source, code=1)
    assert run(*params)["proof"]["cache-hit"]
    print("CPU, Type 5, cache, proof, Cert, pause, corruption and recovery checks passed")


def gpu_checkpoints(exe, root, backend, device):
    # Force the first async snapshot to fail without modifying a real cache.
    cache = root / "gpu-cache"
    chain = cache / "M1310723-3"
    blocked = chain / "X-40961.bin.publish.tmp"
    blocked.mkdir(parents=True)
    command = [exe, "prpcf", "1310723", "2621447", "--power", "5",
               "--gpu-backend", backend, "--device", device, "--type", "71",
               "--timings", "--stop-after", "40962", "--cache", cache, "--out", root]

    def attempt(code):
        job = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=240)
        assert job.returncode == code, (job.stdout, job.stderr)
        assert "point=1 resume=0 background=1" in job.stderr
        assert not (root / "M1310723.json").exists()
        return job.stderr

    assert "cannot create temporary file" in attempt(1)
    assert not (chain / "X-40961.bin").exists()
    blocked.rmdir()
    assert "paused at verified squaring" in attempt(3)
    assert (chain / "X-40961.bin").is_file() and (chain / "resume").is_file()
    assert not (chain / "backup").exists()
    print(backend, "background checkpoint failure, retry and pause passed")


def refold(exe, root, backend, reference, kind, device):
    """Rebuild from verified points only. Never write to the supplied cache."""
    proof, = reference.glob("M*.proof")
    with proof.open("rb") as f:
        assert [f.readline() for _ in range(3)] == [b"PRP PROOF\n", b"VERSION=2\n", b"HASHSIZE=64\n"]
        power = int(f.readline().decode().removeprefix("POWER="))
        target, *factors = f.readline().strip().decode().removeprefix("NUMBER=M").split("/")
    assert target.isdigit() and factors and 1 <= power <= 10
    cache = root / "refold" / f"M{target}-3"
    cache.mkdir(parents=True)
    for point in reference.glob("X-*.bin"):
        shutil.copyfile(point, cache / point.name)
    assert sum(1 for _ in cache.glob("X-*.bin")) >= 1 << power
    cmd = [exe, "prpcf", target, *factors, "--power", str(power), "--cert", "--cache", cache.parent,
           "--out", cache, "--gpu-backend", backend, "--type", kind, "--device", device, "--timings"]
    run = subprocess.run([*cmd, "--keep-points"], cwd=root, text=True, capture_output=True, timeout=300)
    assert run.returncode == 0, run.stderr[-1000:]
    row = json.loads(run.stdout)
    assert not row["squarings"] and not row["proof"]["cache-hit"]
    assert f"backend={backend}" in run.stderr and "prp_proof: phase=complete" in run.stderr
    # Only the middle of each level and the two final Cert residues return
    # to the host. Level 1 is already available as a saved input.
    assert f"uploads={(1 << power) + 1} downloads={power+1} spills=0" in run.stderr, run.stderr[-1500:]
    bits = (math.prod(map(int, factors))-1).bit_length()
    assert f"prp_prepare: p={target} backend={backend} factor_bits={bits} " in run.stderr
    assert f"phase=prepare done=1/{bits} " in run.stderr
    cpu = subprocess.run([exe, "prpcf", target, *factors, "--power", "0", "--cache",cache.parent,
                          "--out",root/"compare","--timings"],cwd=root,text=True,capture_output=True,
                         check=True,timeout=300)
    ref = json.loads(cpu.stdout)
    assert all(row[k] == ref[k] for k in ("status","res64","res2048","cofactor-bits"))
    assert re.search(r"compare64=\w+",cpu.stderr)[0] == re.search(r"compare64=\w+",run.stderr)[0]
    assert proof.read_bytes() == (cache / proof.name).read_bytes()
    cert = proof.with_suffix(".cert")
    if cert.exists():
        assert cert.read_bytes() == (cache / cert.name).read_bytes()
    if power > 1:
        # Drop only this run's completed cache, then stop at the penultimate
        # level. A subsequent process must replay the validation equation.
        (cache / f"fold-{power}").unlink()
        paused = subprocess.run([*cmd, "--stop-after-level", str(power-1)], cwd=root, text=True,
                                capture_output=True, timeout=300)
        assert paused.returncode == 3 and "phase=complete" not in paused.stderr, paused.stderr[-1200:]
        again = subprocess.run(cmd, cwd=root, text=True, capture_output=True, timeout=300)
        assert again.returncode == 0, again.stderr[-1200:]
        assert f"resumed={power-1} level={power}/{power} level_done=0/" in again.stderr
        assert f"uploads={(1 << (power-1)) + power + 1} downloads=3 spills=0" in again.stderr
        assert "phase=verify " in again.stderr and "phase=complete " in again.stderr
        assert json.loads(again.stdout)["proof"] == row["proof"]
        assert list(cache.glob("X-*.bin")) == [cache / f"X-{target}.bin"]
        assert proof.read_bytes() == (cache / proof.name).read_bytes()
        if cert.exists():
            assert cert.read_bytes() == (cache / cert.name).read_bytes()
    print(backend, kind, "verified regenerated proof byte-for-byte", proof.stem)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("--compare", nargs=3, action="append", metavar=("OUTPUT", "P95", "P"))
    parser.add_argument("--gpu-checkpoints", choices=["cuda", "opencl"])
    parser.add_argument("--device", default="0")
    parser.add_argument("--refold", nargs=3, metavar=("BACKEND", "REFERENCE", "TYPE"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="prpcf-") as tmp:
        exercise(args.exe.resolve(strict=True), Path(tmp))
        if args.gpu_checkpoints:
            gpu_checkpoints(args.exe.resolve(strict=True), Path(tmp), args.gpu_checkpoints, args.device)
        if args.refold:
            backend, reference, kind = args.refold
            assert backend in ("cuda", "opencl") and kind in ("71", "74")
            refold(args.exe.resolve(strict=True), Path(tmp), backend, Path(reference).resolve(), kind, args.device)
    for output, p95, exponent in args.compare or []:
        compare_prime95(Path(output), Path(p95), int(exponent))
