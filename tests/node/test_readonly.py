import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from gpu_turbo.node import common, daemon, query, rpc, store


def message(op, **args):
    return dict(v=1, op=op, args=args, client=dict(version="99.0.0"))


class ReadOnlyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name) / "state ?#"
        env = patch.dict(os.environ, GPU_TURBO_HOME=str(self.home), GPU_TURBO_NONCE="outer",
                         GPU_TURBO_NVIDIA_SMI=str(Path(__file__).with_name("fake_smi.py").resolve()))
        env.start()
        self.addCleanup(env.stop)

    def ready(self):
        db = store.connect(self.home)
        self.addCleanup(db.close)
        lock = common.acquire(self.home / "daemon.lock")
        self.addCleanup(lock.close)
        return db

    def test_offline_never_ensures_or_creates_state(self):
        with patch.object(daemon, "ensure", side_effect=AssertionError("started daemon")):
            for op in query.READS | (rpc.WRITES - rpc.ADMIN):
                self.assertEqual(rpc.handle(self.home, message(op))["error"]["code"], "daemon_not_running")
            self.assertFalse(self.home.exists())
            self.home.mkdir()
            with common.acquire(self.home / "daemon.lock"):
                self.assertEqual(rpc.handle(self.home, message("status"))["error"]["code"], "busy")
            self.assertEqual(list(self.home.iterdir()), [self.home / "daemon.lock"])

    def test_no_schema_upgrade_or_boot_recovery(self):
        db = self.ready()
        db.execute("PRAGMA user_version=3")
        self.assertEqual(rpc.handle(self.home, message("list"))["error"]["code"], "version_mismatch")
        self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 3)
        db.execute("PRAGMA user_version=4")
        store.put(db, "boot_id", "previous")
        self.assertEqual(rpc.handle(self.home, message("list"))["error"]["code"], "busy")
        self.assertEqual(store.meta(db, "boot_id"), "previous")

    def test_protocol_and_sqlite_guards(self):
        self.ready()
        for op in rpc.WRITES | {"unknown"}:
            self.assertEqual(query.handle(self.home, message(op))["error"]["code"], "invalid_request")
        req = message("list")
        self.assertEqual(rpc.handle(self.home, dict(req, v=2))["error"]["code"], "version_mismatch")
        req["client"]["policy_hash"] = "stale"
        self.assertEqual(rpc.handle(self.home, req)["error"]["code"], "policy_mismatch")

        def accidental_write(db, *args):
            self.assertEqual(db.execute("PRAGMA query_only").fetchone()[0], 1)
            db.execute("PRAGMA query_only=OFF")
            db.execute("DELETE FROM jobs")

        with patch.object(rpc, "read_op", side_effect=accidental_write):
            with self.assertRaisesRegex(sqlite3.OperationalError, "readonly"):
                rpc.handle(self.home, message("list"))

    def test_read_ops_see_live_wal_without_persisting_changes(self):
        db = self.ready()
        common.atomic(self.home / "smi.json", dict(used=[0]))
        common.atomic(self.home / "policy.json", dict(host="test", mps=False))
        log = self.home / "log"
        log.write_text("ready")
        job = dict(after=[], project="p", waits=[])
        db.execute("INSERT INTO jobs VALUES ('j','succeeded',?)", (json.dumps(job),))
        db.execute("INSERT INTO runs(run_id,job_id,n,log,ended_at) VALUES ('r','j',1,?,1)", (str(log),))
        store.event(db, "test", "sample", dict(session="s"), {}, 1)
        requests = dict(hello={}, status={}, list=dict(all=True), info=dict(id="j"), events={}, report={}, logs=dict(run_id="r"),
                        wait=dict(timeout_s=0), watch=dict(checks=[dict(session="s", cursor=0)]))
        self.assertEqual(set(requests), query.READS)

        def files():
            return {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in self.home.iterdir()
                    if p.name != "state.db-shm"}

        before = files()
        with patch.object(store, "connect", side_effect=AssertionError("write connection")):
            answers = {op: rpc.handle(self.home, message(op, **args))["result"] for op, args in requests.items()}
        self.assertEqual(answers["hello"]["capabilities"], ["readonly", "node_policy", "admin"])
        self.assertEqual(answers["info"]["job"], answers["list"]["jobs"][0])
        self.assertEqual(answers["logs"]["text"], "ready")
        self.assertEqual(answers["status"]["gpus"][0]["index"], 0)
        self.assertEqual(answers["watch"]["ready"], [0])
        self.assertEqual(answers["events"]["events"][0]["kind"], "sample")
        self.assertEqual(answers["wait"]["events"], answers["events"]["events"])
        self.assertEqual(files(), before)
