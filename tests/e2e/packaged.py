"""Run only via packaged.sh in disposable PID, filesystem and network namespaces."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def run(*args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=25)
    if result.returncode:
        raise RuntimeError((args, result.returncode, result.stdout[-900:], result.stderr[-900:]))
    return result.stdout


def query(*args):
    return json.loads(run("gtb", "--json", *args))


def main():
    mode = os.environ["TEST_MODE"]
    home = Path.home()
    state = home / ".local/state/gpu-turbo"
    bindir = home / ".local/bin"
    ctl = Path(os.environ["GPU_TURBO_CTL_HOME"])
    assert mode in ("native", "legacy") and home == Path("/tmp/home") and ctl == Path("/tmp/controller")
    assert Path.cwd() == Path("/tmp/repo") and not home.exists()
    for folder in (state, bindir, ctl, Path("/tmp/demo")):
        folder.mkdir(parents=True)
    os.environ.update(PATH=str(bindir) + ":/usr/bin:/bin", GPU_TURBO_HOME=str(state),
                      GPU_TURBO_NVIDIA_SMI=str(Path("tests/node/fake_smi.py").resolve()), GPU_TURBO_SESSION="sample")
    stub = bindir / "ssh"
    stub.write_text('#!/bin/sh\nfor arg do prev=$last; last=$arg; done\ntest "$prev" = testnode || exit 4\n'
                    'exec /bin/sh -c "$last"\n')
    stub.chmod(0o700)
    host = dict(ssh=["testnode"], mps=False, tick_busy_s=.12, tick_idle_s=.12, mem_reserve_mib=0, cpu_reserve=0)
    (ctl / "fleet.json").write_text(json.dumps(dict(version=1, defaults={}, hosts=dict(testnode=host))))
    (state / "smi.json").write_text('{"used": [0]}')
    run("plugins/gpu-turbo/bin/gtb", "install", "--admin")
    version = run("gtb", "--version").strip()
    assert query("capabilities")["version"] == version
    pyz = home / ".local/share/gpu-turbo/gpu_turbo.pyz"
    if mode == "native":
        run("gtb-admin", "deploy", "testnode")
        run("gtb-admin", "policy", "testnode", "--apply")
    else:
        sys.path.insert(0, "/tmp/old/plugins/gpu-turbo/src")
        from gpu_turbo.controller import local, transport
        from gpu_turbo.node import common
        assert common.VERSION == "0.2.25"
        pyz.parent.mkdir(parents=True)
        pyz.write_bytes(transport.archive())
        policy = common.policy(state, local.overrides(local.fleet(), "testnode"))
        (state / "policy.json").write_text(json.dumps(policy))
        run("python3", str(pyz), "node", "ensure")
    time.sleep(.5)
    before = pyz.read_bytes(), (state / "policy.json").read_bytes()
    status = query("status", "testnode")["hosts"]["testnode"]
    assert status["daemon_alive"] and status["version"] == (version if mode == "native" else "0.2.25")
    job, = query("submit", "-H", "testnode", "--project", "demo", "--cwd", "/tmp/demo", "--gpus", "0",
                 "--mem", "1M", "--cpus", "1", "--retries-oom", "0", "--", "echo isolated_ok")["jobs"]
    jid = job["id"]
    assert query("why", jid)["id"] == jid
    assert query("wait", jid, "--timeout", "12")["jobs"][0]["state"] == "succeeded"
    assert "isolated_ok" in query("logs", jid, "--tail", "10")["log"]
    assert not query("pending")["requests"]
    assert before == (pyz.read_bytes(), (state / "policy.json").read_bytes())
    if mode == "legacy":
        previous = (state / "daemon.lock").read_text()
        result = json.loads(run("gtb-admin", "deploy", "testnode"))["testnode"]
        assert result["uploaded"] and not result["policy_changed"]
        assert before[1] == (state / "policy.json").read_bytes()
        assert previous != (state / "daemon.lock").read_text()
        assert query("info", jid)["job"]["state"] == "succeeded"
        assert query("status", "testnode")["hosts"]["testnode"]["version"] == version
        assert not list(pyz.parent.glob("restart-*"))
    print(mode, "passed")


if __name__ == "__main__":
    main()
