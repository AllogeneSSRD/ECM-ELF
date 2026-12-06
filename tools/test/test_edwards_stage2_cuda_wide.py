"""Check the CUDA worker and Type 20 against independent Edwards Stage2 leaves."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from test_edwards_stage2_relocation import fields, leaf_hash, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--type20-ladder", action="store_true", help="Exercise the optional GPU point ladder")
    modes.add_argument("--type20-chain-only", action="store_true",
                       help="Compare a resident wide giant chain with the scalar recurrence")
    args = parser.parse_args()
    exe, output = args.exe.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = output / "stage2.toml"
    config.write_text('config_version = 4\n[stage2]\n', encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if not key.startswith("NTT_")}
    env["NTT_TARGET_LEAF_HASH"] = "1"
    evidence = {"sha256": hashlib.sha256(exe.read_bytes()).hexdigest(), "device": args.device, "runs": {}}
    b2, d = 120, 30

    def run(tag, case, expected, *, bounds=(b2, d), carrier=0, backend=None, request_type20=False, length=0,
            reject=False, chain_backend=None):
        folder = output / tag
        folder.mkdir()
        result, debug = folder / "results.jsonl", folder / "debug.log"
        products_requested = backend == "type20" or request_type20
        ladder = (args.type20_ladder and products_requested) or chain_backend == "type20"
        worker_config = folder / "ecm.toml"
        worker_config.write_text(config.read_text(encoding="utf-8") +
                                 f"[worker.1]\ntype20_products = {str(products_requested).lower()}\n"
                                 f"type20_ladder = {str(ladder).lower()}\n", encoding="utf-8")
        options = [
            exe, "--target", "gpu", "--gpu-backend", "cuda", "--config", worker_config,
            "--save", case["save"], "--device", args.device, "--curves", 1,
            "--b2", bounds[0], "--d", bounds[1], "--relocation", 0, "--b2-round-chain", 0,
            "--short-calibration", 0, "--tune-runtime", 0, "--carrier-exponent", carrier,
            "--results", result, "--submission", folder / "submission.json.txt",
            "--debug-log-file", debug, "--log", folder / "engine.log", "--factor-only",
        ]
        # Opposite legacy environment values exercise worker-level TOML precedence.
        child_env = env | {"NTT_STAGE2_TYPE20": str(int(not products_requested)),
                           "NTT_STAGE2_TYPE20_LADDER": str(int(not ladder))}
        if tag == "mersenne_type20":
            child_env["NTT_S3_PRODUCTS_TEST"] = "1"
        proc = subprocess.run(
            list(map(str, options)), cwd=folder, env=child_env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900,
        )
        (folder / "worker.log").write_bytes(proc.stdout)
        if reject:
            assert proc.returncode and b"at most 65536 bits" in proc.stdout, folder
            print("PASS", tag, flush=True)
            return
        assert proc.returncode == 0, folder
        text = debug.read_text(encoding="utf-8", errors="replace")
        text += "\n" + "\n".join(line.split("] ", 2)[-1] for line in
                                 (folder / "engine.log").read_text(encoding="utf-8").splitlines())
        row = json.loads(result.read_text())
        assert row["Edwards"]["sigma"] == case["sigma"] and row["stage2-engine"]["name"] == "cuda-ntt", row
        actual_hash = fields(text, "target_descent_values")["hash"]
        if expected is not None:
            assert actual_hash == expected, folder
        stats = fields(text, "s4_multiply_stats")
        assert int(stats["gmp_checked"]) and stats["gmp_check_bad"] == "0", stats
        if tag == "mersenne_type20":
            fixture_stats = fields(text, "s3_product_fixture")
            assert fixture_stats["cases"] == "45" and fixture_stats["bad"] == "0", fixture_stats
        products = fields(text, "stage2_baby_products") if backend else None
        block_products = fields(text, "stage2_block_product_gpu")
        gcd = fields(text, "stage2_tail_gcd")
        if products:
            assert products["backend"] == backend and int(products["length"]) == length, products
            # Diagnostics may launch additional block shapes before the real tail.
            assert block_products["backend"] == backend, block_products
        if ladder:
            for phase in (("baby",) if chain_backend else ("baby", "giant")):
                assert fields(text, f"{phase}_ladder_backend")["backend"] == backend, folder
        else:
            assert "baby_ladder_backend:" not in text and "giant_ladder_backend:" not in text, folder
        if chain_backend:
            assert fields(text, "giant_chain_policy")["route"] == "chain", folder
            if chain_backend == "type20":
                chain = fields(text, "giant_chain_backend")
                assert chain["backend"] == "type20" and chain["points"] == "32833", chain
            else:
                assert "giant_chain_backend:" not in text, folder
        factors = row.get("factors", [])
        if tag in ("type20_factor", "generic_factor"):
            assert 0 < int(gcd["narrowed_leaves"]) <= int(gcd["leaves"]), gcd
        evidence["runs"][tag] = {"leaf_hash": actual_hash, "factors": factors, "baby_products": products,
                                 "block_products": block_products, "gcd": gcd}
        print("PASS", tag, flush=True)
        return factors

    def fixture(tag, n, sigma=26):
        case = save(output / (tag + ".save"), n, sigma, 20)
        return case, leaf_hash(case, b2, d, False)

    if args.type20_chain_only:
        case = save(output / "chain.save", (1 << 32749) - 1, 26, 20)
        # 513 full 64-point chains and one single-point tail in the same device chunk.
        bounds = ((32833 - 2) * 6006, 6006)
        scalar_factors = run("chain_scalar", case, None, bounds=bounds, backend="type20",
                             length=1536, chain_backend="scalar")
        expected = evidence["runs"]["chain_scalar"]["leaf_hash"]
        assert run("chain_type20", case, expected, bounds=bounds, backend="type20",
                   length=1536, chain_backend="type20") == scalar_factors
        (output / "summary.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        return

    legacy, expected = fixture("legacy", (1 << 16381) - 1)
    assert run("legacy", legacy, expected) == []

    above_old, expected = fixture("above_old", (1 << 16385) - 169)
    assert run("above_old", above_old, expected, backend="scalar") == []

    wide, expected = fixture("mersenne", (1 << 50021) - 1)
    plan = subprocess.run(
        list(map(str, [exe, "--target", "gpu", "--gpu-backend", "cuda", "--config", config,
                       "--save", wide["save"], "--device", args.device, "--b2", 13230,
                       "--plan-only", "--short-calibration", 0,
                       "--tune-runtime", 0])),
        cwd=output, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120,
    )
    (output / "automatic_d.log").write_bytes(plan.stdout)
    assert plan.returncode == 0, output / "automatic_d.log"
    auto_d = next(json.loads(line) for line in plan.stdout.splitlines()
                  if line.startswith(b'{"type":"stage2_plan"'))
    assert auto_d["D"] >= 6 and auto_d["bits"] == 50021 and auto_d["B2"] == 13230, auto_d
    print("PASS automatic_d", flush=True)
    assert run("mersenne_scalar", wide, expected, backend="scalar") == []
    assert run("mersenne_type20", wide, expected, backend="type20", length=2048) == []

    mixed_radix, expected = fixture("mixed_radix", (1 << 32749) - 1)
    assert run("mixed_radix", mixed_radix, expected, backend="type20", length=1536) == []

    lifted, expected = fixture("lifted", wide["n"] // 5502311)
    assert run("lifted", lifted, expected, carrier=50021, backend="type20", length=2048) == []

    if args.type20_ladder:
        hit = save(output / "type20_factor.save", wide["n"], 8, 20)
        hit_bounds = (9450, 210)
        expected = leaf_hash(hit, *hit_bounds, False)
        factors = list(map(int, run("type20_factor", hit, expected, bounds=hit_bounds, backend="type20", length=2048)))
        assert 5502311 in factors and all(1 < factor < hit["n"] and hit["n"] % factor == 0 for factor in factors)

    # The independent ladder predicts a Stage2 collision modulo 10067 for this sigma and B2.
    composite, expected = fixture("composite", 10067 * wide["n"])
    factors = run("generic_factor", composite, expected, backend="scalar", request_type20=True)
    assert list(map(int, factors)) == [10067]

    limit, expected = fixture("limit", (1 << 65536) - 15)
    assert run("limit", limit, expected, backend="scalar") == []

    too_wide = save(output / "too_wide.save", (1 << 65537) - 9, 26, 20)
    run("above_limit", too_wide, None, reject=True)
    (output / "summary.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
