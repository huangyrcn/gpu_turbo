from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import socket
import subprocess
import time
from unittest.mock import patch

from gpu_turbo.controller import local, migration
from gpu_turbo.controller.admin import AdminClient
from gpu_turbo.controller.client import Client
from gpu_turbo.node import rpc
from gpu_turbo.node.common import atomic
from tests.controller.test_migration import Nodes
from gpu_turbo.controller.transport import RPCError, Transport, Unreachable
from tests.controller.test_controller import ControllerFixture


class FinalReview(ControllerFixture):
    def test_probe_outage_keeps_held_and_new_submissions(self):
        parent, = self.call("submit", "-H", "a", "--", "true")["jobs"]
        child, = self.call("submit", "-H", "b", "--after", parent["id"], "--", "true")["jobs"]
        self.t.sims["a"].jobs[parent["id"]]["state"] = "succeeded"
        status = self.client.status

        def outage(h):
            snap = status(h)
            if h == "b":
                snap["gpus"] = [dict(c, healthy=False, free_mib=None, used_mib=None) for c in snap["gpus"]]
            return snap

        with patch.object(self.client, "status", side_effect=outage):
            self.pump()
            self.assertNotIn(child["id"], self.t.sims["b"].jobs)
            self.client.retry(child["request_id"])
            self.assertNotIn(child["id"], local.outcomes())
            new, = self.call("submit", "-H", "b", "--", "true")["jobs"]
        self.pump()
        for jid in (child["id"], new["id"]):
            self.assertIn(jid, self.t.sims["b"].jobs)

    def test_stale_policy_never_replayed(self):
        rpc = self.t.rpc
        sent = []

        def record(h, req):
            if req["op"] == "set_policy":
                sent.append(req["args"]["policy"]["gpus_allowed"])
            return rpc(h, req)

        admin = AdminClient(self.client.config, self.t)
        self.assertFalse(hasattr(self.client, "push_policy"))
        with patch.object(self.t, "admin", side_effect=Unreachable("ssh failed")):
            with self.assertRaises(Unreachable):
                admin.push_policy("a")
        self.assertFalse(self.client.pending())
        # An earlier release may already have left an obsolete policy on disk.
        req = dict(v=1, req_id="old-policy", op="set_policy", args=dict(policy=self.client.policy("a")))
        path = self.client.outbox / "old-policy.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(dict(host="a", request=req)))
        before = path.read_bytes()
        self.client.config["hosts"]["a"]["gpus_allowed"] = [0]
        with patch.object(self.t, "rpc", side_effect=record), patch.object(self.t, "admin") as manage:
            self.pump()
            entry, = self.client.pending_summary()
            self.assertFalse(entry["replayable"])
            with self.assertRaisesRegex(local.Failure, "management request"):
                self.client.retry(req["req_id"])
            manage.assert_not_called()
        self.assertEqual(sent, [])
        self.assertEqual(path.read_bytes(), before)

    def test_denied_exec_removed_before_replay(self):
        jid = self.call("reserve", "-H", "a")["jobs"][0]["id"]
        rpc = self.t.rpc

        def denied(h, req):
            if req["op"] == "exec":
                raise RPCError(dict(code="invalid_request", message="reserve is not claimable"))
            return rpc(h, req)

        with patch.object(self.t, "rpc", side_effect=denied):
            self.assertEqual(self.call("exec", jid, "--", "true", code=125)["error"], "reserve is not claimable")
        self.assertEqual(self.client.pending(), [])

    def test_same_version_warns_until_explicit_deploy(self):
        self.t.hashes["a"] = "other build"
        self.client.metadata.clear()
        with patch("gpu_turbo.controller.client.content_hash", side_effect=lambda: self.build):
            for self.build in ("cache", "checkout") * 3:
                warning = self.client.status("a")["warning"]
                self.assertIn("管理员", warning)
                self.assertNotIn("fleet deploy", warning)
            self.assertNotIn(("a", "upload"), self.t.calls)
            self.assertNotIn(("a", "shutdown"), self.t.calls)
        self.assertFalse(hasattr(self.client, "deploy"))
        admin = AdminClient(self.client.config, self.t)
        self.assertTrue(admin.deploy("a", False)["uploaded"])
        self.client.metadata.clear()
        self.assertNotIn("warning", self.client.status("a"))

    def test_launcher_ignores_project_modules(self):
        gtb = Path(__file__).resolve().parents[2] / "plugins/gpu-turbo/bin/gtb"
        for name in ("queue", "json"):
            (self.dir / (name + ".py")).write_text("raise RuntimeError('project module imported')")
        for args in (["--help"], ["hook", "--host", "claude", "SessionStart"]):
            proc = subprocess.run([str(gtb)] + args, input="{}", text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_follow_spaces_ssh_calls(self):
        jid = self.call("submit", "-H", "a", "--", "true")["jobs"][0]["id"]
        self.t.sims["a"].jobs[jid]["state"] = "succeeded"
        transport = Transport(self.client.config)
        times = []
        rpc_call = self.t.rpc
        run = subprocess.run

        def launch(args, **kwargs):
            if args[0] == "ssh":
                times.append(time.monotonic())
                return subprocess.CompletedProcess(args, 0, stdout=b"")
            return run(args, **kwargs)

        def traced(h, req):
            transport.shell(h, "true")
            return rpc_call(h, req)

        with patch.object(subprocess, "run", side_effect=launch), patch.object(self.t, "rpc", side_effect=traced):
            self.call("logs", "-f", jid)
        self.assertEqual(len(times), 2)
        self.assertGreaterEqual(times[1] - times[0], 0.99)

    def test_submit_returns_while_pump_locked(self):
        with local.lock(local.paths()[1] / "pump.lock"), patch("subprocess.Popen") as launch:
            local.save_cache(dict(local.cache(), ts=time.time() - 21))
            self.assertIn("id", self.call("submit", "--", "true")["jobs"][0])
            launch.assert_not_called()


class DatabaseReview(ControllerFixture):
    transport = Nodes

    def test_redirect_replay_preserves_split_dependencies(self):
        submitted = self.call("submit", "--", "parent")["jobs"][0]
        source = submitted["host"]
        dest = "b" if source == "a" else "a"
        other = self.call("submit", "-H", source, "--", "other")["jobs"][0]
        submit = self.t.rpc

        def drop(h, req):
            if req["op"] == "submit":
                raise Unreachable("offline")
            return submit(h, req)

        with patch.object(self.t, "rpc", side_effect=drop):
            out = self.call("submit", "--after", submitted["id"] + "," + other["id"],
                            "--", "child", code=125)
        child = out["undelivered"][0]["id"]
        self.t.now += 61
        moved = self.client.write(source, "migrate_out", id=submitted["id"], successor="next", to=dest)["job"]
        self.pump()
        self.assertEqual(self.client.local_jobs()[child]["state"], "undelivered")
        rid = out["undelivered"][0]["request_id"]
        with self.assertRaisesRegex(local.Failure, "migration in progress"):
            self.client.retry(rid)
        self.assertEqual(self.client.local_jobs()[child]["request_id"], rid)
        migration.finish(self.client, source, moved)
        reply = self.call("retry", rid, code=125)
        self.assertEqual(reply["state"], "held")
        job = self.client.local_jobs()[child]
        self.assertEqual(reply["result"]["jobs"][0]["request_id"], job["request_id"])
        self.assertEqual((job["state"], job["after"]), ("held", ["next", other["id"]]))
        local.job_index([dict(id="next", host=dest)])
        for h, jid in [(source, other["id"]), (dest, "next")]:
            with closing(self.t.db(h)) as db:
                db.execute("UPDATE jobs SET state='succeeded' WHERE id=?", (jid,))
        self.pump()
        self.assertEqual(self.client.local_jobs()[child]["state"], "held")
        self.client.retry(job["request_id"])
        self.assertEqual(self.client.info(child)[1]["job"]["state"], "queued")

    def test_withdraw_pending_batch_member_and_held(self):
        host = "a"
        rpc_call = self.t.rpc
        def dropped(h, req):
            if req["op"] == "submit":
                raise Unreachable("offline before send")
            return rpc_call(h, req)
        with patch.object(self.t, "rpc", side_effect=dropped):
            out = self.call("submit", "-H", host, "--array", "1-2", "--", "true", code=125)
        cancelled, sibling = [j["id"] for j in out["undelivered"]]
        original = self.client.pending()[0][1]["request"]
        held = self.call("submit", "-H", "b", "--after", sibling, "--", "child")["jobs"][0]["id"]
        self.client.metadata.clear()
        self.t.offline.add(host)
        reply = self.call("cancel", cancelled, held, code=125)
        self.assertEqual(reply["ids"], [held])
        self.assertIn("outbox", reply["errors"][cancelled])
        self.t.offline.clear()
        self.pump()
        pending = {r["op"]: r["request"] for r in self.client.pending_summary()}
        self.assertEqual(set(pending), {"cancel", "submit"})
        self.client.retry(pending["cancel"])
        self.assertEqual([r["request"] for r in self.client.pending_summary()], [pending["submit"]])
        self.client.retry(pending["submit"])
        self.client.invoke(host, original)
        self.pump()
        for jid in (cancelled, held):
            self.assertEqual(self.client.info(jid)[1]["job"]["state"], "cancelled")
        self.assertEqual(self.client.read(host, "info", id=cancelled)["runs"], [])
        self.assertEqual(self.client.read(host, "info", id=sibling)["job"]["state"], "queued")
        self.assertFalse(self.client.pending())

        # An unacknowledged job that already finished keeps its host's actual outcome.
        spec = dict(original["args"]["jobs"][0], id="already-done", run_ids=["done0", "done1", "done2"])
        entry = self.client.enqueue(host, "submit", jobs=[spec])
        self.client.invoke(host, entry[1]["request"])
        with closing(self.t.db(host)) as db:
            db.execute("UPDATE jobs SET state='succeeded' WHERE id='already-done'")
        self.call("cancel", "already-done")
        self.assertEqual(self.client.info("already-done")[1]["job"]["state"], "succeeded")

    def test_default_cpu_recomputed_on_destination(self):
        self.t.sims["a"].external[0] = [24000]
        self.t.sims["b"].ncores = 6
        self.client.write("a", "submit", jobs=[dict(id="cpu-default", kind="batch", command="true",
                          project="p", owner=dict(session="s", controller=socket.gethostname()), res=dict(exclusive=True),
                          variants={h: dict(cwd="/") for h in ("a", "b")}, retries_oom=0, run_ids=["run"])])
        self.t.tick("a")
        self.t.now += 61
        self.t.start_on.add("b")
        self.pump()
        self.assertEqual(self.client.info("cpu-default")[0], "a")
        migration.migrate(self.client, local.cache()["hosts"])
        job = self.client.info("cpu-default")[1]["job"]
        self.assertEqual((job["host"], job["res"]["cpus"], job["granted_cpus"]), ("b", None, 3))
        with closing(self.t.db("b")) as db:
            launch, = db.execute("SELECT launch FROM runs").fetchone()
        self.assertEqual(json.loads(launch)["env"]["GPU_TURBO_CPUS"], "3")


class PumpCost(ControllerFixture):
    def test_hundred_jobs_five_hosts(self):
        hosts = list("abcde")
        cfg = dict(self.client.config, hosts={h: dict(ssh=[h]) for h in hosts})
        atomic(local.paths()[0], cfg)  # The local cache filters out unconfigured hosts.
        nodes = Nodes(cfg)
        client = Client(cfg, nodes)
        owner = dict(session="s", controller=socket.gethostname())
        specs = [dict(id="j%d" % i, kind="reserve", owner=dict(owner), project="p",
                      res=dict(exclusive=True), variants={h: dict(cwd="/") for h in hosts}) for i in range(100)]
        with closing(nodes.db("a")) as db:
            rpc.submit(db, specs, nodes.sims["a"].policy, nodes.now)
        nodes.sims["a"].external[0] = [24000]
        nodes.now += 61
        local.save_cache(dict(local.cache(), ts=0))
        client.pump()
        self.assertFalse(any(op in rpc.WRITES for _, op in nodes.calls))
        migration.migrate(client, local.cache()["hosts"])
        handshakes = Counter(h for h, op in nodes.calls if op == "hello")
        self.assertTrue(all(n <= 1 for n in handshakes.values()), handshakes)
        counts = Counter(op for _, op in nodes.calls if op not in ("meta", "hello"))
        with closing(nodes.db("a")) as db:
            moved, = db.execute("SELECT count(*) FROM jobs WHERE state='moved'").fetchone()
        self.assertEqual(moved, 5)
        self.assertEqual(counts["status"], len(hosts))
        self.assertLessEqual(sum(counts.values()), 2 * len(hosts) + moved * 3, counts)
