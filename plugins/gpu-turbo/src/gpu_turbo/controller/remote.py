# Executed by the remote system Python before a node is installed.
import fcntl
import hashlib
import re
import zipfile
import zlib
import sqlite3
import time
import json
import os
from pathlib import Path
import pwd
import subprocess
import sys
import shutil
import tempfile

HOME = Path.home()
STATE = HOME / ".local/state/gpu-turbo"
CODE = HOME / ".local/share/gpu-turbo/gpu_turbo.pyz"
ENSURE = '/usr/bin/env python3 "$HOME/.local/share/gpu-turbo/gpu_turbo.pyz" node ensure'
CRON = [period + " " + ENSURE + " # gpu-turbo" for period in ("@reboot", "*/5 * * * *")]


def installed():
    if not CODE.is_file():
        return dict(version=None, content_hash=None)
    with CODE.open("rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
        try:
            with zipfile.ZipFile(f) as z:
                match = re.search(rb'^VERSION = "([0-9]+\.[0-9]+\.[0-9]+)"$',
                                  z.read("gpu_turbo/node/common.py"), re.M)
        except (zipfile.BadZipFile, KeyError, zlib.error, RuntimeError):
            match = None
    return dict(version=match[1].decode() if match else None, content_hash=digest)


def upload(version, expected, mode="explicit"):
    CODE.parent.mkdir(parents=True, exist_ok=True)
    with (CODE.parent / "deploy.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        current = installed()
        if current["content_hash"] == expected:
            return False
        if current["version"]:
            old, new = (tuple(map(int, value.split("."))) for value in (current["version"], version))
            if old > new or old == new and mode == "automatic":
                return False
        with tempfile.NamedTemporaryFile(dir=str(CODE.parent), delete=False) as f:
            try:
                shutil.copyfileobj(sys.stdin.buffer, f)
                f.flush()
                os.fsync(f.fileno())
                f.seek(0)
                if hashlib.sha256(f.read()).hexdigest() != expected:
                    raise ValueError("uploaded archive hash mismatch")
                os.replace(f.name, CODE)
            finally:
                Path(f.name).unlink(missing_ok=True)
        return True


def cron(mode):
    env = dict(os.environ, LC_ALL="C")
    r = subprocess.run(["crontab", "-l"], capture_output=True, text=True, env=env)
    if r.returncode and "no crontab for" not in r.stderr:
        raise RuntimeError(r.stderr)
    lines = r.stdout.splitlines(keepends=True)
    marked = [s for s in lines if s.rstrip().endswith("# gpu-turbo")]
    if mode == "check":
        return sorted(s.rstrip() for s in marked) == sorted(CRON)
    new = "".join(s for s in lines if s not in marked)
    if mode == "on":
        if new and not new.endswith("\n"):
            new += "\n"
        new += "\n".join(CRON) + "\n"
    if new != r.stdout:
        subprocess.run(["crontab", "-"], input=new, text=True, check=True)
    return mode == "on"


def raw():
    def query(*args):
        try:
            return subprocess.run(["nvidia-smi", *args], capture_output=True, timeout=10,
                                  check=True).stdout.decode(errors="replace")
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
            return None

    fmt = "--format=csv,noheader,nounits"
    apps = "--query-compute-apps=gpu_uuid,pid,used_memory"
    proc = Path("/proc")
    start = (proc / "stat").read_text().splitlines()[0]
    a = query(apps, fmt)
    b = query("--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu", fmt)
    c = query(apps, fmt)
    d = query("pmon", "-c", "1", "-s", "u")
    users = {}
    for line in ((a or "") + "\n" + (c or "")).splitlines():
        fields = line.split(",")
        if len(fields) == 3 and fields[1].strip().isdecimal():
            pid = fields[1].strip()
            try:
                uid = (proc / pid).stat().st_uid
                users[pid] = dict(user=pwd.getpwuid(uid).pw_name)
            except KeyError:
                users[pid] = dict(user=str(uid))
            except FileNotFoundError:
                continue
    return dict(gpu=[a, b, c, d], users=users, mem=(proc / "meminfo").read_text(), start=start,
                end=(proc / "stat").read_text().splitlines()[0], ncores=os.cpu_count())


def mps_control(binary="nvidia-cuda-mps-control"):
    search = [os.environ.get("PATH", os.defpath), "/usr/sbin", "/usr/bin", "/usr/local/cuda/bin"]
    return shutil.which(binary, path=os.pathsep.join(search))


def mps_quit():
    """Stop this host's MPS control daemons. Each one waits for its remaining clients before exiting."""
    try:
        base = Path(json.loads((STATE / "policy.json").read_text()).get("mps_dir") or STATE / "mps")
    except (OSError, ValueError):
        base = STATE / "mps"
    control = mps_control()
    if not control or not base.is_dir():
        return
    for d in base.iterdir():
        if (d / "pipe").is_dir():
            env = dict(os.environ, CUDA_MPS_PIPE_DIRECTORY=str(d / "pipe"), CUDA_MPS_LOG_DIRECTORY=str(d / "log"))
            try:
                subprocess.run([control], input="quit\n", env=env, capture_output=True, text=True, timeout=10)
            except (OSError, subprocess.SubprocessError):
                continue


def doctor():
    guard = STATE / "daemon.lock"
    alive = False
    working = False
    if guard.exists():
        with guard.open() as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                alive = True
        fd = os.open(str(STATE), os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            other = os.open(str(STATE), os.O_RDONLY)
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                working = True
            finally:
                os.close(other)
        finally:
            os.close(fd)
    try:
        smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=10).returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        smi = False
    return dict(ssh=True, python=list(sys.version_info[:3]), flock=working, daemon=alive,
                nvidia_smi=smi, crontab=bool(shutil.which("crontab")) and cron("check"),
                mps_control=bool(mps_control() and mps_control("nvidia-cuda-mps-server")), **installed())


def main():
    op = sys.argv[1]
    if op == "meta":
        return dict(home=str(HOME), **installed())
    if op == "probe":
        return raw()
    if op == "upload":
        return upload(*sys.argv[2:])
    if op == "cron":
        return cron(sys.argv[2])
    if op == "doctor":
        return doctor()
    if op == "stopped":
        with (STATE / "daemon.lock").open() as f:
            fcntl.flock(f, fcntl.LOCK_SH)
        return True
    if op == "uninstall":
        with (CODE.parent / "deploy.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            CODE.unlink(missing_ok=True)
            # The public RPC entry point is gone. Wake the existing daemon without calling ensure.
            with sqlite3.connect(str(STATE / "state.db")) as db:
                db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", ("shutdown", json.dumps(time.monotonic())))
            (STATE / "wake").touch()
            with (STATE / "daemon.lock").open() as f:
                fcntl.flock(f, fcntl.LOCK_SH)
            mps_quit()
        return True


if __name__ == "__main__":
    print(json.dumps(main()))

