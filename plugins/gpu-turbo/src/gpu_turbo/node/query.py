"""Read an existing node without running its startup, migration or recovery paths.

Also executed with python -IBS -c over SSH. Only the node's installed archive
supplies the policy and result format, including on pre-readonly 0.2.25 nodes.
"""
from contextlib import closing
import fcntl
import json
from pathlib import Path
import sqlite3
import sys

READS = frozenset(("hello", "status", "list", "info", "events", "logs", "report", "wait", "watch"))


def locked(path):
    """Test an existing lock. Even a failed probe must not create a file."""
    try:
        with path.open("rb") as f:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


def handle(home, req):
    from gpu_turbo.node import rpc, store
    from gpu_turbo.node.common import policy_hash

    if not isinstance(req, dict) or not isinstance(req.get("op"), str) or req["op"] not in READS:
        return rpc.error("invalid_request", "unknown read operation")
    if req.get("v") != 1:
        return rpc.error("version_mismatch", "unsupported query protocol")
    client = req.get("client", {})
    if not isinstance(req.get("args"), dict) or not isinstance(client, dict):
        return rpc.error("invalid_request", "args and client must be objects")
    if not locked(home / "daemon.lock"):
        return rpc.error("daemon_not_running", "node is offline; query did not start it")

    # mode=ro alone can create missing WAL sidecars. A running node already
    # owns both. immutable=1 would miss committed WAL rows and break watch.
    if not all((home / name).is_file() for name in ("state.db", "state.db-wal", "state.db-shm")):
        return rpc.error("busy", "node database is not ready")
    uri = (home / "state.db").absolute().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        if db.execute("PRAGMA user_version").fetchone()[0] != 4:
            return rpc.error("version_mismatch", "unsupported node database schema")
        if store.meta(db, "boot_id") != Path("/proc/sys/kernel/random/boot_id").read_text().strip():
            return rpc.error("busy", "node has not completed reboot recovery")
        policy = store.effective(db, home)
        if req["op"] != "hello" and "policy_hash" in client and client["policy_hash"] != policy_hash(policy):
            return rpc.error("policy_mismatch", "node policy differs")
        result = rpc.read_op(db, home, req["op"], req["args"], policy)
        return dict(ok=True, result=result)


def main():
    archive = Path.home() / ".local/share/gpu-turbo/gpu_turbo.pyz"
    if not archive.is_file():
        return dict(ok=False, error=dict(code="daemon_not_running", message="node package is not installed"))
    sys.path.insert(0, str(archive))
    from gpu_turbo.node import probe, rpc
    from gpu_turbo.node.common import home_dir
    # Legacy locked() opens with a+. Replace it only in this one-shot reader.
    probe.locked = rpc.locked = locked
    try:
        return handle(home_dir(), json.load(sys.stdin))
    except (TypeError, KeyError, ValueError) as exc:
        return rpc.error("invalid_request", str(exc))
    except (OSError, sqlite3.Error) as exc:
        return rpc.error("busy", str(exc))


if __name__ == "__main__":
    print(json.dumps(main()))
