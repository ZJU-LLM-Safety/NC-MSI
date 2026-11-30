"""Watch the four media SafeSeek runs and publish results after validated cleanup."""

from argparse import ArgumentParser
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from metrics import write_report


CASES = ("image-set", "image-spa", "audio-set", "audio-spa")
ARTIFACTS = ("weight-logits.pt", "coordinates.pt")
ZONE = ZoneInfo("Asia/Shanghai")


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def read_text(path):
    try:
        return path.read_text().strip()
    except FileNotFoundError:
        return ""


def runner_active(case):
    pid = read_text(case / "runner.pid")
    if not pid.isdecimal():
        return False
    try:
        arguments = (Path("/proc") / pid / "cmdline").read_bytes().split(b"\0")
    except (FileNotFoundError, ProcessLookupError):
        return False
    return str(case).encode() in arguments and any(arg.endswith(b"/run_safeseek_media.sh") for arg in arguments)


def recover_cleanup(case, summary):
    """Finish cleanup only when complete reports identify the exact generated files."""
    attr = read_json(case / "attribution.json")
    selection = read_json(case / "selection.json")
    train = read_json(case / "training.json")
    if (attr.get("status") != "completed" or train.get("status") != "completed"
            or attr.get("optimizer_steps_in_scheduler_horizon") != 1300
            or attr.get("mask_output") != str(case / ARTIFACTS[0])
            or selection.get("bank") != str(case / ARTIFACTS[1])
            or not attr.get("mask_sha256") or selection.get("mask_sha256") != attr["mask_sha256"]
            or train.get("trainable_parameters") != selection.get("selected_parameters")
            or summary.get("trainable_parameters") != train.get("trainable_parameters")):
        raise ValueError("The attribution, selection and training reports do not agree.")
    timing = (summary.get("attribution_wall_seconds"), summary.get("coordinate_selection_seconds"),
              summary.get("training_seconds_per_step"),
              (summary.get("attribution_gpu_memory") or {}).get("nvml_peak_gib"),
              (summary.get("training_gpu_memory") or {}).get("nvml_peak_gib"))
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0 for value in timing):
        raise ValueError("The summary lacks complete timing or memory metrics.")
    sizes = summary.get("intermediate_sizes_bytes", {})
    if set(sizes) != set(ARTIFACTS) or any(type(size) is not int or size < 1 for size in sizes.values()):
        raise ValueError("The summary lacks a complete intermediate-file inventory.")
    if case.is_symlink():
        raise ValueError(f"Unexpected run directory link at {case}.")
    with (case / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        paths = [case / name for name in ARTIFACTS]
        for path in paths:
            if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_size != sizes[path.name])):
                raise ValueError(f"Unexpected file at {path}.")
        for path in paths:
            path.unlink(missing_ok=True)
        write_report(case / "cleanup.json", {"removed_bytes": sizes, "recovered_by_monitor": True})
        terminal = case / ".exit-status.tmp"
        terminal.write_text("0\n")
        terminal.replace(case / "exit-status")


def inspect_case(case):
    live = runner_active(case)
    summary = read_json(case / "summary.json")
    cleanup = read_json(case / "cleanup.json")
    exit_code = read_text(case / "exit-status")
    artifacts = any((case / name).exists() or (case / name).is_symlink() for name in ARTIFACTS)
    if summary.get("status") == "completed":
        removed = cleanup.get("removed_bytes", {})
        if (exit_code == "0" and not artifacts and set(removed) == set(ARTIFACTS)
                and removed == summary.get("intermediate_sizes_bytes")):
            return {"state": "complete"}
        if live:
            return {"state": "cleaning"}
        try:
            recover_cleanup(case, summary)
        except (OSError, ValueError) as error:
            return {"state": "failed", "stage": "cleanup", "message": str(error)}
        return {"state": "complete", "cleanup_recovered": True}

    for name in ("training.json", "attribution.json"):
        result = read_json(case / name)
        if result.get("status") in {"completed", "running", None}:
            continue
        if not live:
            return {"state": "failed", "stage": name, "message": result.get("error")}
    if not live:
        return {"state": "failed", "stage": "runner", "exit_code": exit_code or None}
    if (case / "training.log").exists():
        return {"state": "training"}
    if read_json(case / "attribution.json").get("status") == "completed":
        return {"state": "selecting coordinates"}
    if (case / "attribution.log").exists():
        progress = read_json(case / "attribution.progress.json")
        return {"state": "attribution", **{key: progress[key] for key in
                ("step", "total_steps", "recent_median_step_seconds", "validation_seconds_observed", "gpu_memory")
                if key in progress}}
    return {"state": "queued"}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--aggregate", type=Path, required=True)
    args = parser.parse_args()
    root = args.directory.resolve(strict=True)
    with (root / "watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (root / "watch.pid").write_text(f"{os.getpid()}\n")
        next_snapshot = 0.0
        last_states = None
        while True:
            cases = {name: inspect_case(root / name) for name in CASES}
            states = tuple(case["state"] for case in cases.values())
            now = datetime.now(ZONE).isoformat(timespec="seconds")
            snapshot = {"checked_at": now, "cases": cases, "disk_free_gib": shutil.disk_usage(root).free / 2**30}
            if time.monotonic() >= next_snapshot or states != last_states:
                with (root / "watch-history.jsonl").open("a") as history:
                    history.write(json.dumps(snapshot, ensure_ascii=False) + "\n")
                if time.monotonic() >= next_snapshot:
                    next_snapshot = time.monotonic() + 1800
                last_states = states
            write_report(root / "watch-latest.json", snapshot)
            if all(state == "complete" for state in states):
                try:
                    subprocess.run([sys.executable, str(args.aggregate), str(root)], check=True)
                except (OSError, subprocess.CalledProcessError) as error:
                    print(f"[{now}] {error}", file=sys.stderr, flush=True)
                else:
                    return
            time.sleep(30)


if __name__ == "__main__":
    main()
