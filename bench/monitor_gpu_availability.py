"""Report when a group of GPUs is idle for consecutive observations."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import time


def sweep_identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    return None if fields[0] in ("Z", "X") else fields[19]


def gpu_status(indices):
    output = subprocess.check_output(
        ["nvidia-smi", f"--id={','.join(map(str, indices))}",
         "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    )
    readings = {int(index): (int(memory), int(utilization))
                for index, memory, utilization in csv.reader(output.splitlines())}
    if set(readings) != set(indices):
        raise ValueError("NVIDIA reported an unexpected set of GPUs")
    return readings


def report(message):
    print(f"{datetime.now(timezone.utc).isoformat()} {message}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, nargs="+", default=[3, 4, 5, 6, 7])
    parser.add_argument("--interval", type=int, default=15)
    parser.add_argument("--idle-samples", type=int, default=3)
    parser.add_argument("--max-idle-memory", type=int, default=100, help="MiB")
    parser.add_argument("--wait-pid", type=int, help="Treat a running sweep as a reservation")
    args = parser.parse_args()
    if args.interval < 1 or args.idle_samples < 1 or args.max_idle_memory < 0:
        parser.error("interval and idle samples must be positive and memory must be nonnegative")

    identity = sweep_identity(args.wait_pid) if args.wait_pid else None
    streak = 0
    previous = None
    while True:
        try:
            readings = gpu_status(args.gpus)
            busy = [gpu for gpu, (memory, utilization) in readings.items()
                    if memory > args.max_idle_memory or utilization > 0]
            reserved = identity is not None and sweep_identity(args.wait_pid) == identity
            message = f"Waiting for sweep PID {args.wait_pid}; busy GPUs {busy}" if reserved else (
                f"Busy GPUs {busy}" if busy else "Checking sustained GPU availability")
            streak = 0 if busy or reserved else streak + 1
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            streak = 0
            message = f"GPU state unavailable ({error})"
        if message != previous:
            report(message)
            previous = message
        if streak >= args.idle_samples:
            report(f"GPUs {', '.join(map(str, args.gpus))} are available")
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
