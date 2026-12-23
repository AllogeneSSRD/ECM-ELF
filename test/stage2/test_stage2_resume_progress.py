"""Verify CPU Stage2 task totals and ordinals across shared-checkpoint restarts."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test/backend/cpu'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test/backend/opencl'))

import argparse
import re

from check_opencl_stage2_worker import records, run
from test_cpu_stage2_queue import POINTS, workflow


def check(exe, root):
    root.mkdir(parents=True)
    for name, seeded_skip, first, last, finished in (
        ("prefix", 1, 2, 3, [2, 3, 4]),
        ("gap", 2, 1, 3, [3, 2, 4]),
    ):
        work = root / name
        workflow(work, 0, "cpu")
        config = work / "ecm.toml"
        config.write_text(config.read_text().replace('cpu_backend = "gwpoly"', 'cpu_backend = "plain"'))
        (work / "points.save").write_text(POINTS * 2)
        queue = work / "worktodo.txt"
        task = 'ECMSTAGE2=1,2,127,-1,"points.save",40000'
        queue.write_text(f"{task},{seeded_skip},1\n")
        run(exe, work, ["--gui-events", "--once"], label="seed")
        assert (work / "points.save.stage2.ckpt").is_file()
        assert [row["stage2-engine"]["save-line"] for row in records(work)] == finished[:1]

        queue.write_text(f"{task},1,3\n")
        log = run(exe, work, ["--gui-events", "--once"], label="resume")
        assert "requested=3 available=3 completed=1 remaining=2" in log, log
        assert log.count("stage2_plan:") == 1
        assert re.findall(r"^curve_start: (\d+/\d+) .* completed=(\d+)", log, re.M) == [
            (f"{first}/3", "1"), (f"{last}/3", "2"),
        ], log
        assert re.findall(r"^curve_done: (\d+/\d+) .* completed=(\d+)", log, re.M) == [
            (f"{first}/3", "2"), (f"{last}/3", "3"),
        ], log
        assert "task_done: requested=3 available=3 completed=3" in log
        assert [row["stage2-engine"]["save-line"] for row in records(work)] == finished

        queue.write_text(f"{task},1,3\n")
        log = run(exe, work, ["--gui-events", "--once"], label="already_done")
        assert "requested=3 available=3 completed=3 remaining=0" in log, log
        assert "curve_start:" not in log and len(records(work)) == 3
    print("CPU Stage2 restores prefix and non-contiguous progress and skips completed curves")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check(args.exe.resolve(strict=True), args.out.resolve())
