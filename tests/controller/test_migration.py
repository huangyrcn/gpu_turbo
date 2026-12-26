from contextlib import closing
import os
from pathlib import Path
import socket
import sqlite3
import time
from unittest.mock import patch

from gpu_turbo.controller import local, migration
from gpu_turbo.controller.client import Client
from gpu_turbo.controller.transport import RPCError, Unreachable
from gpu_turbo.node import daemon, rpc, store
from tests.controller.test_controller import ControllerFixture, Hosts


class Nodes(Hosts):
    def __init__(self, config):
        super().__init__(config)
        self.now = time.time() - 70
        self.start_on = set()
        self.offline = set()
        for h in self.sims:
            with closing(self.db(h)) as db:
                db.executescript(store.SCHEMA)

    def db(self, h):
        db = sqlite3.connect(str(Path.cwd() / (h + ".db")), isolation_level=None)
        db.row_factory = sqlite3.Row
        return db

    def snapshot(self, db, h):
        sim = self.sims[h]
        return dict(sim.snapshot(), jobs=store.jobs(db, "WHERE state IN " + store.LIVE), policy=sim.policy,
                    profiles={}, last_grant_at={}, ts=self.now, host=h)

    def tick(self, h):
        with closing(self.db(h)) as db, store.transaction(db, True):
            snap = self.snapshot(db, h)
            daemon.grant(db, Path.cwd(), snap, self.now)
            for job in snap["jobs"]:
                if job["state"] == "starting":
                    r = db.execute("SELECT * FROM runs WHERE run_id=?", (job["run"],)).fetchone()
                    daemon.reconcile_run(db, Path.cwd(), snap, {}, {}, job, dict(r), (self.now, None, None), [], self.now)

    def rpc(self, h, req):
        op, args = req["op"], req["args"]
        if h in self.offline:
            raise Unreachable(h)
        self.calls.append((h, op))
        with closing(self.db(h)) as db:
            if op == "status":
                return self.snapshot(db, h)
            if op not in rpc.WRITES:
                try:
                    return rpc.read_op(db, Path.cwd(), op, args, self.sims[h].policy)
                except ValueError as exc:
                    raise RPCError(dict(code="invalid_request", message=str(exc))) from exc
            with store.transaction(db, True):
                result = rpc.mutate(db, Path.cwd(), op, args, self.sims[h].policy, self.now)
        if op == "submit" and h in self.start_on:
            self.tick(h)
        return result


class Migration(ControllerFixture):
    transport = Nodes

    def submit(self, jid="old", h="a", **fields):
        owner = dict(session="s", controller=socket.gethostname())
        spec = dict(id=jid, owner=owner, project="p", command="echo ran", res=dict(cpus=1, exclusive=True),
                    variants={k: dict(cwd="/" + k) for k in ("a", "b")}, enqueued_at=self.t.now - 99,
                    run_ids=["run-" + jid], retries_oom=0, priority=80, group="g-array", array_index=2)
        spec.update(fields)
        self.assertEqual(self.client.write(h, "submit", jobs=[spec])["jobs"][0]["status"], "accepted")
        return self.job(h, jid)

    def job(self, h, jid):
        return self.client.read(h, "info", id=jid)["job"]

    def out(self, h, jid, dest, successor):
        return self.client.write(h, "migrate_out", id=jid, to=dest, successor=successor)["job"]

    def migrate(self):
        # Exercise the migration algorithm explicitly, outside a status refresh.
        migration.migrate(self.client, self.client.snapshots(self.client.hosts))

    def test_m1_empty_destination_and_old_id(self):
        original = self.submit()
        self.t.sims["a"].external[0] = [22000]
        self.t.sims["b"].external[0] = [22000, 22000]
        self.migrate()
        self.assertEqual(self.job("a", "old")["state"], "queued")
        self.t.now += 61
        self.t.sims["b"].external[0] = [0, 0]
        self.t.start_on.add("b")
        with local.session("s") as s:
            s["jobs"] = ["old"]
        self.pump()
        self.assertEqual(self.job("a", "old")["state"], "queued")
        self.assertNotIn(("a", "migrate_out"), self.t.calls)
        self.migrate()
        self.pump()
        moved, = self.client.read("a", "list", all=True)["jobs"]
        new = self.job("b", moved["successor"])
        self.assertEqual((moved["state"], moved["to"], new["state"], new["prev"]), ("moved", "b", "running", "old"))
        self.assertGreater(new["arrived_at"], original["arrived_at"])
        for field in ("enqueued_at", "group", "array_index", "priority", "variants", "command"):
            self.assertEqual(new[field], original[field])
        with local.session("s", save=False) as s:
            self.assertEqual(s["jobs"], [new["id"]])
        log = self.dir / "destination.log"
        log.write_text("ran on b\n")
        with closing(self.t.db("b")) as db:
            db.execute("UPDATE runs SET log=? WHERE job_id=?", (str(log), new["id"]))
        self.assertEqual(self.call("logs", "old")["log"], log.read_text())
        label = new["id"] + " (was old)"
        for args in [("info", "old"), ("wait", "old", "--for", "started"), ("logs", "old"), ("cancel", "old")]:
            self.assertIn(label, self.call(*args, as_json=False))
        self.assertEqual(self.job("b", new["id"])["intent"], "cancelled")

    def recover(self, submitted):
        self.submit()
        self.t.now += 61
        record = self.out("a", "old", "b", "next")
        entry = self.client.enqueue("b", "submit", jobs=[migration.successor_spec(record, "next")])
        self.t.start_on.add("b")
        if submitted:
            self.client.invoke("b", entry[1]["request"])
        with patch.dict(os.environ, GPU_TURBO_CTL_HOME=str(self.dir / "other")):
            other = Client(self.client.config, self.t)
            self.t.offline.add("b")
            other.pump()
            self.assertEqual(self.job("a", "old")["state"], "migrating")
            self.t.offline.clear()
            local.save_cache(dict(local.cache(), ts=0))
            other.pump()
            self.assertEqual(self.job("a", "old")["state"], "migrating")
            self.assertEqual(self.t.calls.count(("b", "submit")), int(submitted))
        self.assertEqual(self.client.pending(), [entry])
        self.client.retry(entry[1]["request"]["req_id"])
        self.assertEqual(self.job("a", "old")["state"], "migrating")
        self.migrate()
        self.assertEqual(self.job("a", "old")["state"], "moved")
        for h, jobs, runs in (("a", ["old"], []), ("b", ["next"], ["next"])):
            with closing(self.t.db(h)) as db:
                self.assertEqual([r[0] for r in db.execute("SELECT id FROM jobs")], jobs)
                self.assertEqual([r[0] for r in db.execute("SELECT job_id FROM runs")], runs)
        self.assertEqual(self.job("b", "next")["state"], "running")
        with local.session("s") as state:
            state["jobs"] = ["old"]
        self.t.offline.add("b")
        self.pump()
        self.assertTrue(local.cache()["hosts"]["a"]["deployed"])
        self.assertIn("job.moved", [e["kind"] for e in local.cached_events("s")["a"]])
        self.t.offline.clear()
        self.pump()
        with local.session("s", save=False) as state:
            self.assertEqual(state["jobs"], ["next"])

    def test_m2_crash_before_submit(self):
        self.recover(False)

    def test_m2_crash_before_confirmation(self):
        self.recover(True)

    def return_hop(self, confirmed):
        self.submit()
        self.t.now += 61
        record = self.out("a", "old", "b", "middle")
        spec = migration.successor_spec(record, "middle")
        self.client.write("b", "submit", jobs=[spec])
        if confirmed:
            self.client.write("a", "migrate_done", id="old")
        self.t.now += 61
        self.t.sims["b"].external[0] = [22000, 22000]
        self.t.start_on.add("a")
        write = self.client.write
        def race(h, op, **args):
            if not confirmed and h == "a" and op == "migrate_done":
                raise Unreachable("A confirmation delayed")
            return write(h, op, **args)
        with patch.object(self.client, "write", side_effect=race):
            self.migrate()
        middle = self.job("b", "middle")
        current = middle["successor"]
        self.assertNotIn(current, ("old", "middle"))
        self.assertEqual((middle["state"], middle["to"], self.job("a", current)["prev"]), ("moved", "a", "middle"))
        self.assertEqual(self.job("a", "old")["state"], "moved" if confirmed else "migrating")
        self.assertEqual(self.client.info("old")[1]["job"]["id"], current)
        self.pump()
        self.assertEqual(self.job("a", "old")["state"], "moved" if confirmed else "migrating")
        self.migrate()
        self.assertEqual(self.job("a", "old")["state"], "moved")
        self.assertEqual(self.client.write("b", "submit", jobs=[spec])["jobs"][0]["status"], "duplicate")
        h, item = self.client.info("old")
        self.assertEqual((h, item["was"], item["job"]["id"], item["job"]["state"]), ("a", "old", current, "running"))
        for h, expected in (("a", [current]), ("b", [])):
            self.assertEqual([j["id"] for j in self.client.read(h, "list")["jobs"]], expected)

    def test_m3_return_after_confirmation(self):
        self.return_hop(True)

    def test_m3_return_before_confirmation(self):
        self.return_hop(False)

    def test_m4_dependencies_stay_after_unlock(self):
        self.submit("parent")
        self.submit("child", after=["parent"])
        self.t.now += 61
        self.migrate()
        self.assertTrue(self.job("a", "parent")["pinned"])
        self.assertEqual(self.job("a", "parent")["state"], "queued")
        with closing(self.t.db("a")) as db, store.transaction(db, True):
            db.execute("UPDATE jobs SET state='succeeded' WHERE id='parent'")
            daemon.reconcile_queue(db, self.t.sims["a"].policy, self.t.now, store.jobs(db))
        self.migrate()
        child = self.job("a", "child")
        self.assertEqual((child["pinned"], child["state"]), (True, "queued"))
        self.assertIsNone(self.out("a", "child", "b", "forbidden"))

    def test_m4_age_capacity_and_existing_grants(self):
        self.submit()
        self.t.now += 60
        self.migrate()
        self.assertEqual(self.job("a", "old")["state"], "queued")
        self.t.now += 1
        self.t.sims["b"].external[0] = [22000, 22000]
        self.migrate()
        self.assertEqual(self.job("a", "old")["state"], "queued")
        self.t.sims["b"].external[0] = [0, 0]
        self.submit("local", "b", res=dict(cpus=1, exclusive=True, gpus=[1, 2]), priority=20)
        for foreign in ([0, 22000], [0, 0]):
            self.t.sims["b"].external[0] = foreign
            self.migrate()
            self.assertEqual(self.job("a", "old")["state"], "queued")
        self.client.write("b", "cancel", id="local")
        status = self.client.status
        def fill_after_snapshot(h):
            snap = status(h)
            if h == "b":
                self.t.sims[h].external[0] = [22000, 22000]
            return snap
        with patch.object(self.client, "status", side_effect=fill_after_snapshot):
            self.migrate()
        # One snapshot per host per migration pass: a target that fills after it is an accepted race,
        # the job queues there and is reconsidered after 60 s (DESIGN 8.4).
        self.assertEqual(self.job("a", "old")["state"], "moved")
