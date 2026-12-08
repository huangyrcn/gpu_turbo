#!/usr/bin/env python3
"""Stands in for nvidia-cuda-mps-control: `-d` starts the fake server found on PATH (it plays the
control daemon too), stdin commands (get_server_list, quit) talk to it. Starts and quits are logged."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

home = Path(os.environ["GPU_TURBO_HOME"])
pipe = Path(os.environ["CUDA_MPS_PIPE_DIRECTORY"])
pidfile = pipe / "control.pid"


def log(op):
    with (home / "mps-calls.jsonl").open("a") as f:
        f.write(json.dumps(dict(op=op, cvd=os.environ.get("CUDA_VISIBLE_DEVICES"), pipe=str(pipe),
                            path=os.environ.get("PATH"))) + "\n")


def running():
    try:
        pid = int(pidfile.read_text())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


if sys.argv[1:] == ["-d"]:
    smi = json.loads((home / "smi.json").read_text())
    server = shutil.which("nvidia-cuda-mps-server")
    if smi.get("mps_fail") or server is None:
        print("An instance of this daemon is already running" if server else "server not on PATH")
        sys.exit(1)
    log("start")
    subprocess.Popen([sys.executable, server], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    end = time.monotonic() + 5
    while not running() and time.monotonic() < end:
        time.sleep(0.02)
else:
    command = sys.stdin.read().strip()
    pid = running()
    if pid is None:
        print("Cannot find MPS control daemon process")
        sys.exit(1)
    if command == "get_server_list":
        print(pid)
    elif command == "quit":
        log("quit")
        (pipe / "quit").touch()
    else:
        sys.exit(2)
