import json
import sqlite3
import unittest

from gpu_turbo.node import daemon, rpc, store


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.db = db = sqlite3.connect(":memory:", isolation_level=None)
        self.addCleanup(db.close)
        db.row_factory = sqlite3.Row
        db.executescript(store.SCHEMA)
        for idx, (jid, state, project, parents) in enumerate([
                ("one", "succeeded", "a", []), ("two", "failed", "a", ["one"]),
                ("three", "cancelled", "b", ["two", "one"]), ("four", "queued", "a", []),
                ("other", "succeeded", "a", []), ("five", "succeeded", "a", [])]):
            data = dict(project=project, group=None if idx % 2 else "batch", session="lab",
                        after=parents, command='echo "one"', enqueued_at=idx, granted_at=11)
            if jid == "two":
                data.update(last_end=33)
            db.execute("INSERT INTO jobs VALUES(?,?,?)", (jid, state, json.dumps(data)))
            for grant in (8, 11):
                db.execute("INSERT INTO leases VALUES(?,?,?,?,?)", (jid, "GPU-1", grant, 20,
                           json.dumps(dict(job=jid, granted_at=grant))))
        for jid, end in [("one", 12), ("one", 33), ("other", 28), ("three", 54)]:
            store.event(db, "test", "job.finished", dict(id=jid), {}, end)
        store.event(db, "test", "job.started", dict(id="one"), {}, 1000)

    def test_indexed_history_preserves_order_filters_and_allocation(self):
        db = self.db
        options = [dict(history=n, details=True, **filters) for n in (1, 3, 50) for filters in
                   ({}, dict(project="a"), dict(session="lab"), dict(group=None), dict(group="batch"),
                    dict(project="b", session="lab"), dict(project="none"), dict(all=True))]
        expected = [rpc.list_jobs(db, a) for a in options]
        self.assertEqual([j["id"] for j in expected[8]["jobs"]], ["four", "three", "one", "two"])
        self.assertEqual(expected[8]["jobs"][2]["allocation"], [dict(job="one", granted_at=11)])
        for _ in range(2):
            store.index_history(db)
        self.assertEqual([rpc.list_jobs(db, a) for a in options], expected)
        self.assertEqual(rpc.dependents(db, "one"), ["two", "three"])
        self.assertEqual(rpc.dependents(db, "two"), ["three"])
        self.assertEqual(rpc.dependents(db, "three"), [])
        db.execute("DELETE FROM events")
        self.assertEqual(rpc.list_jobs(db, dict(history=1))["jobs"][-1]["id"], "two")
        db.execute("UPDATE jobs SET state='succeeded' WHERE id='four'")
        self.assertEqual(len(rpc.list_jobs(db, dict(history=1))["jobs"]), 1)
        self.assertEqual(db.execute("SELECT count(*) FROM jobs").fetchone()[0], 6)

    def test_dependency_lookup_online_backfill_and_new_submissions(self):
        db = self.db
        store.index_history(db)
        if not store.indexed(db, "jobs_after"):
            self.skipTest("SQLite JSON disabled")
        store.index_dependencies(db)
        store.index_dependencies(db)
        self.assertEqual(rpc.dependents(db, "one"), ["two", "three"])
        db.execute("INSERT INTO jobs VALUES ('late','held','{}')")
        db.execute("UPDATE jobs SET data=? WHERE id='late'", (json.dumps({"after":["one","one"]}),))
        db.execute("INSERT INTO jobs VALUES ('direct','held',?)", (json.dumps({"after":["late"]}),))
        self.assertEqual(rpc.dependents(db, "late"), ["direct"])
        store.put(db, "dependency_index_v1", False)
        self.assertEqual(rpc.dependents(db, "one"), ["two", "three", "late"])
        store.index_dependencies(db)
        traces = []
        db.set_trace_callback(traces.append)
        self.assertEqual(rpc.dependents(db, "one"), ["two", "three", "late"])
        db.set_trace_callback(None)
        sql = next(s for s in traces if "FROM job_dependencies" in s)
        plan = " ".join(r[3] for r in db.execute("EXPLAIN QUERY PLAN " + sql))
        self.assertIn("SEARCH d", plan)
        self.assertNotIn("SCAN", plan)

    def test_plans(self):
        db = self.db
        store.index_active_runs(db)
        store.index_history(db)
        plans = [("DELETE FROM events WHERE ts<10", "events_ts"),
                 ("SELECT run_id,log FROM runs WHERE ended_at<=10", "runs_expiry"),
                 ("SELECT * FROM runs WHERE ended_at IS NULL", "active_runs"),
                 ("SELECT data FROM leases WHERE job_id='one' ORDER BY granted_at", "leases_job"),
                 ("SELECT max(ts) FROM events WHERE job='one' AND " + store.TERMINAL_EVENT, "events_end")]
        if store.indexed(db, "jobs_history"):
            traces = []
            db.set_trace_callback(traces.append)
            rpc.list_jobs(db, dict(history=2, project="a"))
            rpc.dependents(db, "one")
            db.set_trace_callback(None)
            for name in ("jobs_history", "jobs_after"):
                plans.append((next(s for s in traces if "INDEXED BY " + name in s), name))
        for sql, key in plans:
            with self.subTest(sql=sql):
                plan = " ".join(row[3] for row in db.execute("EXPLAIN QUERY PLAN " + sql))
                self.assertIn(key, plan)
                self.assertNotIn("SCAN events", plan)

    def test_held_checks_only_referenced_jobs(self):
        db = self.db
        child = dict(id="four", state="held", after=["one"], name="four")
        log = []
        db.set_trace_callback(log.append)
        daemon.reconcile_queue(db, {"host": "test"}, 200, [child])
        db.set_trace_callback(None)
        self.assertEqual(child["state"], "queued")
        self.assertIn("SELECT state FROM jobs WHERE id='one'", log)
        self.assertNotIn("SELECT id,state FROM jobs", log)
