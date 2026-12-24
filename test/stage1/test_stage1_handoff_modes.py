"""Exercise v4 handoff modes with real CPU Stage1 and offline receiver queues."""
import argparse
import csv
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from stage1_checkpoint_decode import batch
from stage1_worker import pausable_process


def verify(build, root, stage2):
    root.mkdir(parents=True)
    worker = build / "ecm.exe"
    if not worker.is_file():
        worker = build / "ecm_cuda.exe"

    tested = []

    def scenario(name, mode, curve="m0", fallback="ecm-elf", external=False,
                 prime95_paths=True, blocked=False, expected="off", error=None,
                 local_queue="receiver.txt", log_file="", shared_extra="", stage1_extra="",
                 overrides="", extra_queue="", local_receiver=None, exponent=127, factors=None,
                 repair_slice=False, receiver_exists=True, curves=1, resume_count=None, partial=True, threads=1,
                 late_failure=False, random=False, pause=False):
        case = root / name
        bin_dir, config_dir, p95 = case / "bin", case / "config", case / "prime95"
        for directory in (bin_dir, config_dir):
            directory.mkdir(parents=True)
        exe = bin_dir / "ecm.exe"
        shutil.copy2(worker, exe)
        shutil.copy2(build / "gmp-10.dll", bin_dir)
        queue, config = config_dir / "worktodo.txt", config_dir / "ecm.toml"
        finished = config_dir / "finished.txt"
        add = p95 / "worktodo.add"
        if receiver_exists:
            p95.mkdir()
            (p95 / "worktodo.txt").write_text("", encoding="ascii")
        save_name = f"{curve}_m{exponent}_100.save"
        task = f'ECMSTAGE1=1,2,{exponent},-1,"{save_name}",2000,0,{curves}'
        if factors is not None:
            task += f',"{factors}"'
        save_dir = p95 / "saves" if receiver_exists else case / "separate-saves"
        target = save_dir / save_name
        if blocked:
            target.mkdir(parents=True)
        settings = f"""config_version = 4
[shared]
worktodo_file = "worktodo.txt"
finished_file = "finished.txt"
log_file = "{log_file}"
{shared_extra}
[stage1]
target = "cpu"
cpu_implementation = "scalar"
sigma = 26
exponent_cache_dir = "off"
handoff_unsupported = "{fallback}"
"""
        if random:
            settings = settings.replace("sigma = 26", "random_sigma = true")
        if mode is not None:
            settings += f'handoff_mode = "{mode}"\n'
        if external:
            settings += f'handoff_worktodo_file = "{local_queue}"\nhandoff_workers = "2"\n'
        if prime95_paths:
            settings += (f'prime95_worktodo_file = "{(p95 / "worktodo.txt").as_posix()}"\n'
                         f'prime95_save_dir = "{save_dir.as_posix()}"\n')
        if curves > 1:
            settings += f"stage1_cpu_threads = {threads}\nhandoff_partial = {str(partial).lower()}\n"
        config.write_text(settings + stage1_extra + overrides, encoding="ascii")
        queue.write_text(task + "\n" + extra_queue, encoding="ascii")

        def run(label, error=None, *args):
            process = subprocess.run([str(exe), *args, "--config", str(config), "--worker", "1"],
                                     cwd=case, capture_output=True, timeout=40)
            log = (process.stdout + process.stderr).decode("utf-8", "replace")
            (case / f"{label}.log").write_text(log, encoding="utf-8")
            if error:
                assert process.returncode != 0 and error in log, (process.returncode, log)
            else:
                assert process.returncode == 0, (process.returncode, log)
            return log

        tested.append(name)
        if error:
            run("rejected", error)
            assert queue.read_text(encoding="ascii") == task + "\n" + extra_queue
            assert not (bin_dir / save_name).exists()
            return

        if repair_slice:
            run("unmatched_width", "handoff_workers found no Stage2 receiver for 127 bits")
            assert queue.read_text(encoding="ascii") == task + "\n" + extra_queue
            assert (bin_dir / save_name).read_text().count("METHOD=") == 1
            config.write_text(config.read_text().replace('"2[:127]"', '"2[]"'), encoding="ascii")
        old_sigmas = []
        retained = None
        if pause:
            command = [exe, "--config", config, "--worker", "1"]
            with pausable_process(command, case, os.environ.copy(), case / "pause.log") as (proc, stop):
                deadline = time.monotonic() + 30
                while proc.poll() is None and time.monotonic() < deadline:
                    try:
                        published = queue.read_bytes().count(b"ECMSTAGE2PART=")
                    except (PermissionError, FileNotFoundError):
                        # The worker is replacing the queue under a write lock.
                        published = 0
                    if published >= 2:
                        stop()
                        break
                    time.sleep(0.005)
                else:
                    raise AssertionError(f"{name} did not publish two parts before stopping")
                assert proc.wait(timeout=20) != 0
            _, rows = batch(bin_dir / f".{curve}_s1_m{exponent}_100.ckpt")
            retained = max(i + 1 for i, (_, record) in enumerate(rows) if record)
            assert 1 < retained < curves, retained
            prefix = (bin_dir / save_name).read_bytes()
            old = queue.read_text()
            assert old.count(task) == 1, old
            queue.write_text(old.replace(task, task.rsplit(",", 1)[0] + f",{resume_count}"))
        elif late_failure:
            # Simulate an unavailable result destination after all records have
            # been saved. A smaller request must keep the full durable prefix.
            blocked_output = case / "blocked-results"
            blocked_output.mkdir()
            config.write_text(config.read_text() + f'stage1_results_file = "{blocked_output.as_posix()}"\n')
            run("late-failure", "Stage1 save/result publication failed")
            blocked_output.rename(case / "unblocked")
            assert (bin_dir / save_name).read_text().count("METHOD=") == curves
            old = queue.read_text()
            assert old.count(task) == 1
            queue.write_text(old.replace(task, task.rsplit(",", 1)[0] + f",{resume_count}"))
        elif resume_count is not None:
            # Fail delivery after the first durable record, then edit only the
            # requested count and repair the receiver. No timing/signal race.
            run("blocked", "handoff_workers found no Stage2 receiver for 127 bits")
            assert (bin_dir / save_name).read_text().count("METHOD=") == 1
            assert queue.read_text().strip() == task
            checkpoint = bin_dir / f".{curve}_s1_m{exponent}_100.ckpt"
            original = checkpoint.read_bytes()
            _, rows = batch(checkpoint)
            old_sigmas = [sigma for sigma, _ in rows]
            assert len(rows) == curves and rows[0][1] and not any(row[1] for row in rows[1:])
            if not random:
                config.write_text(config.read_text().replace("sigma = 26", "sigma = 27"))
                run("wrong-sigma", "checkpoint sigma differs")
                assert checkpoint.read_bytes() == original
                # Claim repairs skip to match the one record already saved.
                assert queue.read_text().strip() == task.replace(",2000,0,", ",2000,1,")
                config.write_text(config.read_text().replace("sigma = 27", "sigma = 26"))
            if resume_count < curves:
                queue.write_text(task.rsplit(",", 1)[0] + f",{curves + 2}\n", encoding="ascii")
                run("blocked-again", "handoff_workers found no Stage2 receiver for 127 bits")
                assert (bin_dir / save_name).read_text().count("METHOD=") == 1
            queue.write_text(queue.read_text().rsplit(",", 1)[0] + f",{resume_count}\n", encoding="ascii")
            config.write_text(config.read_text().replace('"2[:127]"', '"1"'), encoding="ascii")
        log = run("first")
        if resume_count is not None:
            assert "Stage1 batch resume:" in log, log
        remaining = queue.read_text(encoding="utf-8")
        receiver = config_dir / local_queue
        assert "ECMSTAGE1=" not in remaining, remaining
        assert "ECMSTAGE1=" in finished.read_text(encoding="utf-8")
        assert (bin_dir / save_name).is_file()
        if repair_slice:
            assert (bin_dir / save_name).read_text().count("METHOD=") == 1
        assert (("ECMSTAGE2=" in remaining) == (expected == "in-place" or local_receiver is not None)), remaining
        if curves > 1:
            count = curves if late_failure else retained or resume_count or curves
            if threads > 1 and resume_count is None:
                terminal = [line for line in log.splitlines() if f" {count}/{count} " in line and " equivalent=" in line]
                assert len(terminal) == 1, log
                assert f"ETA 0.0s equivalent={count}.00000000" in terminal[0], terminal
                assert "batch_curves=" not in terminal[0], terminal
            if pause:
                assert (bin_dir / save_name).read_bytes().startswith(prefix)
            if late_failure or pause:
                assert f"requested={resume_count} completed={count}" in log, log
            saved = (bin_dir / save_name).read_text()
            sigmas = [int(s) for s in re.findall(r"SIGMA\s*=\s*(\d+)", saved)]
            assert len(set(sigmas)) == len(sigmas) == count, saved
            if random:
                assert sigmas[:len(old_sigmas)] == old_sigmas, saved
            else:
                assert sigmas == list(range(26, 26 + count)), saved

            def ranges(tag):
                for line in remaining.splitlines():
                    if line.startswith(tag + "="):
                        fields = next(csv.reader([line.split("=", 1)[1]]))
                        yield tuple(map(int, fields[6:8]))
            assert list(ranges("ECMSTAGE2")) == [(0, count)], remaining
            parts = list(ranges("ECMSTAGE2PART"))
            if not partial:
                assert not parts, remaining
            elif threads == 1:
                assert parts == [(i, 1) for i in range(count - 1)], remaining
            stop = 0
            for start, length in parts:
                assert start == stop and length > 0 and start + length <= count, remaining
                assert pause or start + length < count, remaining
                stop += length
            run("replay")
            assert queue.read_text(encoding="utf-8") == remaining
            assert (bin_dir / save_name).read_text() == saved
            if curve == "e" and name == "e_grow":
                consumed = run("stage2", None, "stage2")
                records = re.findall(r"stage2_result: record=(\d+)", consumed)
                assert sorted(map(int, records)) == list(range(1, count + 1)), consumed
                assert "invalid_tasks=0" in consumed and "ECMSTAGE2" not in queue.read_text()
                replay = run("stage2-replay", None, "stage2")
                assert "stage2_result:" not in replay and "invalid_tasks=0" in replay, replay
        if local_receiver is not None:
            assert f"[Worker #{local_receiver}]\nECMSTAGE2=" in remaining, remaining
        if stage2 is not None and name == "local_wide_to_worker_2":
            handoff, = [line for line in remaining.splitlines() if line.startswith("ECMSTAGE2=")]
            for device in ("gpu", "cpu"):
                receiving = case / device
                receiving.mkdir()
                receiver_queue = receiving / "worktodo.txt"
                receiver_queue.write_text(remaining, encoding="utf-8")
                receiver_config = receiving / "ecm.toml"
                receiver_config.write_text(
                    'config_version = 4\n[shared]\nworktodo_file = "worktodo.txt"\n'
                    'finished_file = "finished.txt"\nlog_file = ""\n'
                    f'[stage2]\ndevice = "{device}"\ncpu_backend = "gwpoly"\n'
                    'b2_round_chain = false\ntune_runtime_enabled = false\nd = 210\n',
                    encoding="utf-8")
                proc = subprocess.run([stage2, "--config", receiver_config, "--worker", "2", "--once"],
                                      cwd=receiving, capture_output=True, text=True, encoding="utf-8",
                                      errors="replace", timeout=90)
                output = proc.stdout + proc.stderr
                (receiving / "run.log").write_text(output, encoding="utf-8")
                queued = receiver_queue.read_text(encoding="utf-8")
                if device == "gpu":
                    assert "worktodo exponent exceeds supported input range" in output, output
                    assert "# ERROR " + handoff in queued.splitlines(), queued
                else:
                    assert proc.returncode == 0 and "curves_this_run=1" in output, output
                    assert handoff not in queued and handoff in (receiving / "finished.txt").read_text(), output
        assert receiver.is_file() == (expected == "external")
        if expected == "external":
            assert "[Worker #2]\nECMSTAGE2=" in receiver.read_text(encoding="utf-8")
        assert add.is_file() == (expected == "p95" and not blocked), remaining
        if expected == "p95":
            if blocked:
                # Retry the frozen intent after changing mode and removing P95 paths.
                assert any((bin_dir / "p95_add_pending.txt.handoff").glob("*.intent"))
                target.rmdir()
                config.write_text(settings.split("prime95_worktodo_file")[0].replace(
                    'handoff_mode = "prime95"', 'handoff_mode = "off"'), encoding="ascii")
                run("restart")
                run("replay")
            assert target.is_file()
            assert receiver_exists == (p95 / "worktodo.txt").exists()
            assert add.read_text(encoding="utf-8").count("ECMSTAGE2=") == 1
            assert not any((bin_dir / "p95_add_pending.txt.handoff").glob("*.intent"))

    for curve in ("e", "m0"):
        for label, count in (("grow", 6), ("shrink", 2)):
            scenario(f"{curve}_{label}", "ecm-elf", curve, expected="in-place", curves=4,
                     resume_count=count, stage1_extra='handoff_workers = "2[:127]"\n')
        scenario(f"{curve}_random", "ecm-elf", curve, expected="in-place", curves=4,
                 resume_count=6, random=True, stage1_extra='handoff_workers = "2[:127]"\n')
        scenario(f"{curve}_below_completed", "ecm-elf", curve, expected="in-place", curves=4,
                 resume_count=2, late_failure=True)
        scenario(f"{curve}_pause", "ecm-elf", curve, expected="in-place", curves=96,
                 resume_count=1, threads=2, pause=True)
        scenario(f"{curve}_whole", "ecm-elf", curve, expected="in-place", curves=4, partial=False)
        scenario(f"{curve}_parallel", "ecm-elf", curve, expected="in-place", curves=9, threads=3)

    scenario("prime95_new_receiver_directory", "prime95", expected="p95", receiver_exists=False)
    scenario("default_local", None, expected="in-place")
    scenario("explicit_off", "off")
    scenario("local_in_place", "ecm-elf", expected="in-place",
             stage1_extra='handoff_mode_pm1 = "off"\n')
    scenario("slice_below_boundary", "ecm-elf", local_receiver=2,
             stage1_extra='handoff_workers = "2[:128], 3[128:]"\n')
    scenario("slice_at_boundary", "ecm-elf", local_receiver=3,
             stage1_extra='handoff_workers = "2[:127], 3[127:]"\n')
    scenario("slice_uses_cofactor", "ecm-elf", curve="e", local_receiver=2,
             exponent=178, factors=2**89 + 1,
             stage1_extra='handoff_workers = "2[:100], 3[100:]"\n')
    scenario("slice_no_match_then_retry", "ecm-elf", local_receiver=2, repair_slice=True,
             stage1_extra='handoff_workers = "2[:127]"\n')
    scenario("local_wide_to_worker_2", "ecm-elf", "e", exponent=262139, local_receiver=2,
             stage1_extra='handoff_workers = "2"\nhandoff_worktodo_file = ""\n')
    scenario("local_external_shared_finished", "ecm-elf", external=True, expected="external")
    scenario("prime95_no_local_duplicate", "prime95", external=True, expected="p95")
    scenario("prime95_fallback", "prime95", "e", prime95_paths=False, expected="in-place")
    scenario("prime95_wide_fallback", "prime95", "e", exponent=63487,
             prime95_paths=False, expected="in-place")
    scenario("prime95_keep_save", "prime95", "e", fallback="keep-save", external=True)
    scenario("prime95_missing_path", "prime95", prime95_paths=False,
             error="missing Prime95 queue")
    scenario("prime95_pending_after_switch", "prime95", external=True, blocked=True, expected="p95")
    scenario("local_queue_conflicts_with_log", "ecm-elf", external=True, local_queue="ecm.log",
             log_file="ecm.log", error="Stage2 transfer queue/finished paths conflict")
    scenario("local_queue_conflicts_with_config", "ecm-elf", external=True, local_queue="ecm.toml",
             error="Stage2 transfer queue/finished paths conflict")
    scenario("local_auto_eligible_workflow_worker", "ecm-elf", local_receiver=3,
             shared_extra="worker_count = 4", stage1_extra='handoff_workers = "auto"\n',
             overrides='[worker.1]\nqueue_skip = "stage2"\n'
                       '[worker.2]\nworktodo_file = "other.txt"\n'
                       '[worker.4]\nqueue_skip = "invalid"\n',
             extra_queue="[Worker #5]\n# outside the configured workflow\n")
    scenario("local_auto_without_receiver", "ecm-elf",
             shared_extra='worker_count = 1\nqueue_skip = "stage2"',
             stage1_extra='handoff_workers = "auto"\n',
             error="automatic Stage2 handoff found no eligible worker")
    print(f"Stage1 handoff modes: {len(tested)} queue scenarios passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage2", type=Path, help="Also exercise GPU rejection and CPU completion of the wide handoff")
    args = parser.parse_args()
    verify(args.build.resolve(), args.out.resolve(), args.stage2.resolve(strict=True) if args.stage2 else None)
