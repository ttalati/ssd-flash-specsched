"""Watch a profiling process and display a terminal failure in tmux."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import time

from run_theorem12 import write_json


def process_start(pid):
    try:
        # Read the fields after the last parenthesis in /proc's command name.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    return None if fields[0] in ("Z", "X") else fields[19]


def snapshot(root):
    logs = list(root.glob("b*/*.log"))
    latest = max(logs, key=lambda path: path.stat().st_mtime, default=None)
    return {"completed_probes": len(list(root.glob("b*/*.profile.json"))),
            "completed_searches": len(list(root.glob("b*/k*-boundary.json"))),
            "latest_log": str(latest) if latest else None}


def failure_reason(log):
    if log is None:
        return "No probe log was written."
    lines = Path(log).read_text(errors="replace").splitlines()
    for line in reversed(lines):
        if re.match(r"^(?:[\w.]+(?:Error|Exception):|RuntimeError:|ERROR:|Fatal Python error)", line):
            return line[:220]
    return "The process exited before writing a complete summary."


def monitor(args):
    root = args.run_dir.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    start = process_start(args.pid)
    launcher_start = process_start(args.launcher_pid) if args.launcher_pid else None
    if start is None:
        raise RuntimeError(f"Profiling process {args.pid} is already gone")
    status_path = root / "monitor-status.json"

    def record(state, reason=None):
        data = {"state": state, "pid": args.pid, "pid_start": start,
                "last_checked_utc": datetime.now(timezone.utc).isoformat(), **snapshot(root)}
        if reason is not None:
            data["reason"] = reason
        write_json(status_path, data)
        return data

    record("running")
    while process_start(args.pid) == start:
        time.sleep(args.interval)
        if process_start(args.pid) == start:
            record("running")
    while launcher_start is not None and process_start(args.launcher_pid) == launcher_start:
        record("finalizing")
        time.sleep(args.interval)

    summary = root / "summary.json"
    if summary.is_file():
        results = json.loads(summary.read_text())
        expected_batches = set(map(str, manifest["batches"]))
        expected_depths = set(map(str, manifest["lookaheads"]))
        if set(results) == expected_batches and all(
                set(cell["boundaries"]) == expected_depths for cell in results.values()):
            record("completed")
            print(f"Budget sweep completed: {summary}", flush=True)
            return 0

    info = snapshot(root)
    reason = failure_reason(info["latest_log"])
    record("failed", reason)
    probe = Path(info["latest_log"]).name if info["latest_log"] else "no probe log"
    message = f"Budget sweep failed [{probe}]: {reason} Details: {status_path}"
    print(message, flush=True)
    if args.tmux_target:
        alert = subprocess.run(["tmux", "display-message", "-t", args.tmux_target,
                                "-d", "0", message], check=False)
        if alert.returncode:
            print("The tmux client could not receive the alert. See the monitor status JSON.", flush=True)
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--launcher-pid", type=int)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--tmux-target", help="Tmux pane in the window that should receive failure alerts")
    parser.add_argument("--interval", type=int, default=15)
    args = parser.parse_args()
    if args.interval < 1:
        parser.error("--interval must be positive")
    raise SystemExit(monitor(args))


if __name__ == "__main__":
    main()
