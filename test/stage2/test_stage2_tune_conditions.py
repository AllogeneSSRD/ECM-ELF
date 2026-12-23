"""GPU regression for compact tune identities and explicit calibration reuse."""
import argparse
from pathlib import Path
import subprocess
import tomllib


def measured(path):
    values = []
    for table in tomllib.loads(path.read_text(encoding="utf-8"))["width"].values():
        fields, *rows = table["matrix"]
        values.extend(dict(zip(fields, row)) for row in rows if row[fields.index("source")] == "measured")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    cfg = root / "test.toml"
    cfg.write_text(f'''config_version=4
[shared]
log_file=""
tune_file="ntt.toml"
[stage1]
target="gpu"
param="e"
gpu_algorithm=2
stage1_gpu_device={args.device}
[stage2]
tune_ignore=""
''', encoding="utf-8")

    def run(name, stage, *options):
        command = [args.exe.resolve(), stage, "--config", cfg, *map(str, options)]
        p = subprocess.run(command, cwd=root, capture_output=True, text=True, errors="replace", timeout=120)
        log = p.stdout + p.stderr
        (root / f"{name}.log").write_text(log, encoding="utf-8")
        assert p.returncode == 0, log[-1000:]
        return log

    def tune(name, kind, batch, owner):
        grid = (["--length-log2", "8:9", "--tune-slices", "1,2"] if kind == "ntt" else
                ["--tune-exponents", 512, "--tune-d", 210, "--tune-b2", 60000, "--arena-mb", 512])
        return run(name, "stage2", "--device", args.device, "--tune", kind, "--tune-file", root / f"{kind}.toml",
                   "--tune-repeats", 2, "--batch-mb", batch, "--owner-budget-mb", owner, *grid)

    ntt = root / "ntt.toml"
    assert "requested=4 reused=0" in tune("ntt_first", "ntt", 64, 960)
    snapshot = ntt.read_bytes()
    assert "requested=4 reused=4" in tune("ntt_reuse", "ntt", 128, 720)
    assert ntt.read_bytes() == snapshot
    receipts = root / "cache/tune/ntt.stage2.sources"
    assert len(receipts.read_text().splitlines()) == 4
    doc = tomllib.loads(snapshot.decode())
    device = doc["profile"]
    assert device["format"] == 30 and device["device"] and device["sm"]
    assert "condition" not in doc and "condition" not in doc["ntt"]["matrix"][0]
    assert not any(x in snapshot for x in (b"uuid_hex", b"batch_mb", b"cuda_driver", b"env_"))
    run("offline", "stage1", "-tune", "ntt,reselect")
    assert ntt.read_bytes() == snapshot
    assert (root / "cache/tune/ntt.toml.legacy").read_bytes() == snapshot
    # Even with the same SM, the wrong model cannot publish into this file.
    foreign = snapshot.replace(device["device"].encode(), b"Other GPU")
    ntt.write_bytes(foreign)
    cfg.write_text(cfg.read_text().replace('tune_ignore=""', 'tune_ignore="gpu"'), encoding="utf-8")
    try:
        tune("ntt_other_gpu", "ntt", 64, 960)
    except AssertionError as error:
        assert "GPU model differs" in str(error), error
    else:
        raise AssertionError("mismatched GPU model accepted")
    assert ntt.read_bytes() == foreign
    ntt.write_bytes(snapshot)
    cfg.write_text(cfg.read_text().replace('tune_ignore="gpu"', 'tune_ignore=""'), encoding="utf-8")
    ecm = root / "ecm.toml"
    tune("ecm_first", "ecm", 64, 960)
    original = measured(ecm)
    assert original
    assert "ecm_tune_complete: measured=0 " in tune("ecm_reuse", "ecm", 64, 720)
    assert measured(ecm) == original
    assert "ecm_tune_complete: measured=0 " in tune("ecm_equivalent_slices", "ecm", 128, 720)
    assert measured(ecm) == original
    content = ecm.read_text(encoding="utf-8")
    assert not any(k in content for k in ("[condition.", "uuid_hex", "batch_mb", "env_", "cuda_driver"))
    print("PASS Stage2 convolution and ECM reuse, offline compaction and device isolation")


if __name__ == "__main__":
    main()
