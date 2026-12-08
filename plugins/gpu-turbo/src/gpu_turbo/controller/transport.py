from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
from functools import lru_cache
import io
import json
from pathlib import Path
import shlex
import subprocess
import time
import zipfile

from gpu_turbo import kernel
from .local import Failure

_deadline = ContextVar("ssh_deadline", default=None)

_next_follow_ssh = ContextVar("next_follow_ssh", default=None)


@contextmanager
def follow_requests(enabled=True):
    token = _next_follow_ssh.set(0 if enabled else None)
    try:
        yield
    finally:
        _next_follow_ssh.reset(token)


SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ControlMaster=auto",
       "-o", "ControlPath=~/.ssh/gt-%C", "-o", "ControlPersist=60", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2"]
NODE = 'python3 "$HOME/.local/share/gpu-turbo/gpu_turbo.pyz" node '


class Unreachable(Failure):
    pass


class RPCError(Failure):
    def __init__(self, error):
        super().__init__(error["message"])
        self.kind = error["code"]


@lru_cache(maxsize=1)
def archive():
    output = io.BytesIO()
    pkg = Path(__file__).resolve().parents[1]
    with zipfile.ZipFile(output, "w") as z:
        z.writestr(zipfile.ZipInfo("__main__.py"), "from gpu_turbo.__main__ import main\nraise SystemExit(main())\n")
        files = [pkg / "__init__.py", pkg / "__main__.py"]
        for directory in ("kernel", "node"):
            files.extend((pkg / directory).rglob("*.py"))
        for file in sorted(files):
            z.writestr(zipfile.ZipInfo(file.relative_to(pkg.parent).as_posix()), file.read_bytes())
    return output.getvalue()


@lru_cache(maxsize=1)
def content_hash():
    return hashlib.sha256(archive()).hexdigest()


class Transport:
    def __init__(self, config):
        self.config = config

    def shell(self, host, command, data=b"", timeout=65):
        errors = []
        for alias in self.config["hosts"][host]["ssh"]:
            next_call = _next_follow_ssh.get()
            if next_call is not None:
                time.sleep(max(0, next_call - time.monotonic()))
                _next_follow_ssh.set(time.monotonic() + 1)
            if _deadline.get() is not None:
                timeout = min(timeout, _deadline.get() - time.monotonic())
                if timeout <= 0:
                    raise Unreachable(host + ": ssh timeout")
            try:
                r = subprocess.run(SSH + [alias, command], input=data, capture_output=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                errors.append(alias + ": ssh timeout")
                continue
            if r.returncode == 0:
                return r.stdout
            errors.append(r.stderr.decode(errors="replace").strip())
            if r.returncode != 255:
                break
        raise Unreachable(host + ": " + " / ".join(errors))

    def json(self, host, command, data=b""):
        raw = self.shell(host, command, data)
        for line in reversed(raw.splitlines()):
            try:
                return json.loads(line)
            except (ValueError, UnicodeError):
                continue
        raise Unreachable(host + ": non-JSON response")

    def remote(self, host, op, *args, data=b""):
        script = Path(__file__).with_name("remote.py").read_text()
        return self.json(host, shlex.join(["python3", "-c", script, op, *args]), data)

    def rpc(self, host, req):
        reply = self.json(host, NODE + "rpc", json.dumps(req).encode())
        if not isinstance(reply, dict) or type(reply.get("ok")) is not bool:
            raise Unreachable(host + ": invalid RPC response")
        if not reply["ok"]:
            error = reply.get("error")
            if not isinstance(error, dict) or not {"code", "message"} <= error.keys():
                raise Unreachable(host + ": invalid RPC error")
            if error["code"] in ("busy", "daemon_not_running"):
                raise Unreachable(host + ": " + error["message"])
            raise RPCError(error)
        if not isinstance(reply.get("result"), dict):
            raise Unreachable(host + ": invalid RPC result")
        return reply["result"]

    def ensure(self, host):
        self.shell(host, NODE + "ensure")

    def sync(self, host, root, variant, excludes):
        args = ["rsync", "-az", "-e", shlex.join(SSH)]
        for pattern in excludes:
            args.extend(["--exclude", pattern])
        for alias in self.config["hosts"][host]["ssh"]:
            r = subprocess.run(args + ["--", str(root) + "/", alias + ":" + shlex.quote(variant["cwd"]) + "/"],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if r.returncode == 0:
                return
            if r.returncode != 255:
                break
        raise Failure(r.stderr.decode(errors="replace"))


def probe(transport, host, effective):
    args = [effective["accelerator"]] if "accelerator" in effective else []
    raw = transport.remote(host, "probe", *args)
    if raw.get("accelerator") == "npu" or "npu" in raw:
        cards = kernel.parse_npus(*raw["npu"])
    else:
        cards = kernel.parse_gpus(*raw["gpu"])
    before, after = [kernel.parse_stat(raw[k], raw["ncores"]) for k in ("start", "end")]
    cpu = kernel.cpu_sample(before, after, 0, 1)
    result = kernel.account_host(cpu, kernel.parse_meminfo(raw["mem"]), [], effective)
    gpus = kernel.account_gpus(cards, [], raw["users"], {}, effective)
    return dict(result, host=host, ts=time.time(), deployed=False, policy=effective, jobs=[], gpus=gpus,
                profiles={}, last_grant_at={})


def parallel(hosts, fn, deadline=None):
    def read(h):
        _deadline.set(deadline)
        try:
            return fn(h)
        except Failure as exc:
            return dict(host=h, unreachable=str(exc))
    pool = ThreadPoolExecutor()
    try:
        tasks = {pool.submit(read, h): h for h in hosts}
        if deadline is None:
            return {h: task.result() for task, h in tasks.items()}
        done, _ = wait(tasks, timeout=max(0, deadline - time.monotonic()))
        return {tasks[task]: task.result() for task in done}
    finally:
        pool.shutdown(wait=deadline is None)

