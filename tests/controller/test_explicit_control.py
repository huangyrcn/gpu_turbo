"""Controller safety invariants with two projects, two hosts and no real SSH."""
import json
import os
import subprocess
import time
from unittest.mock import patch

from gpu_turbo.controller import local
from gpu_turbo.controller.transport import Unreachable
from gpu_turbo.node import rpc
from gpu_turbo.node.common import VERSION
from tests.controller.test_controller import ControllerFixture


class ExplicitControl(ControllerFixture):
    def offline_submit(self, name, *options):
        real = self.t.rpc

        def offline(h, req):
            if req["op"] == "submit":
                raise Unreachable("simulated disconnect")
            return real(h, req)

        with patch.object(self.t, "rpc", side_effect=offline):
            out = self.call("submit", "-H", "b", "--project", name, *options, "--", "echo private-argument", code=125)
        return out["undelivered"]

    def test_capabilities_without_configuration(self):
        unused = self.dir / "unconfigured"
        with patch.dict(os.environ, GPU_TURBO_CTL_HOME=str(unused)), \
                patch("gpu_turbo.cli.Client", side_effect=AssertionError("not offline")):
            caps = self.call("capabilities")
        self.assertEqual(caps["version"], VERSION)
        self.assertFalse(any(value for key, value in caps.items() if key.startswith("auto_")))
        self.assertFalse(caps["query_starts_daemon"])
        self.assertFalse(unused.exists())

    def test_cached_sample_never_contacts_node_or_advertises_slots(self):
        self.t.calls.clear()
        out = self.call("status", "a", "--cached")
        self.assertEqual(out["source"], "cache")
        self.assertEqual(set(out["hosts"]), {"a"})
        self.assertNotIn("idle", out)
        self.assertIn("CACHE a", self.call("status", "a", "--cached", as_json=False))
        self.assertEqual(self.t.calls, [])

    def test_stale_observations_never_send_another_project(self):
        item, = self.call("submit", "-H", "a", "--project", "A", "--", "true")["jobs"]
        jid = item["id"]
        missing, = self.offline_submit("B")
        pending, = self.client.pending()
        before = pending[0].read_bytes()
        self.t.calls.clear()
        with patch.object(subprocess, "Popen", side_effect=AssertionError("unexpected process")):
            for cmd in (["status", "a"], ["ps", "--project", "A"], ["info", jid], ["why", jid],
                        ["logs", jid], ["capacity"], ["events"], ["pending"], ["pump"]):
                with self.subTest(command=cmd):
                    local.save_cache(dict(local.cache(), ts=time.time()-70))
                    self.call(*cmd)
            self.call("wait", jid, "--timeout", "0", code=124)
            self.call("wait", missing["id"], code=125)
        self.assertEqual(pending[0].read_bytes(), before)
        self.assertFalse(self.t.sims["b"].jobs)
        self.assertFalse({op for h, op in self.t.calls} & (rpc.WRITES | {"upload", "cron", "ensure"}))

    def test_single_retry_preserves_original_batch_and_no_secret_output(self):
        batch = self.offline_submit("B", "--array", "1-2")
        other, = self.offline_submit("C")
        rid = batch[0]["request_id"]
        self.assertEqual([j["request_id"] for j in batch], [rid, rid])
        info = self.call("pending", "--project", "B")
        row, = info["requests"]
        self.assertNotIn("private-argument", json.dumps(info))
        self.assertEqual(row["jobs"], [j["id"] for j in batch])
        self.call("retry", "../" + rid, code=2)
        self.assertEqual(self.call("retry", rid)["state"], "delivered")
        self.call("retry", rid, code=2)
        self.assertEqual(set(self.t.sims["b"].jobs), set(row["jobs"]))
        self.assertIn(("b", rid), self.t.replays)
        self.assertEqual([r["request"] for r in self.call("pending")["requests"]], [other["request_id"]])

    def test_explanation_keeps_reason_separate_from_later_sample(self):
        item, = self.call("submit", "-H", "a", "--gpus", "0", "--cpus", "2", "--mem", "10G", "--", "true")["jobs"]
        jid = item["id"]
        self.t.sims["a"].jobs[jid].update(blocked_reason="cgroup memory limit", blocked_reason_at=1234)
        snap = self.client.status("a")
        snap["mem"].update(cgroup_free_mib=24000, cgroup_room_detail={
            "group": "user.slice", "limit_mib": 460800, "current_mib": 450000, "clean_cache_mib": 13200})
        with patch.object(self.client, "status", return_value=snap):
            out = self.call("why", jid)
            self.assertEqual(out["requested"]["mem_mib"], 10240)
            self.assertEqual(out["reason_at"], 1234)
            self.assertEqual(out["sample"]["memory"]["cgroup_free_mib"], 24000)
            self.assertIn("user.slice", self.call("why", jid, as_json=False))
        self.assertNotIn("private-argument", json.dumps(out))

    def test_ordinary_paths_reject_management_even_with_old_switch(self):
        with patch.dict(os.environ, GTB_ALLOW_FLEET_ADMIN="1"):
            for cmd in (["deploy", "a"], ["autostart", "on", "a"], ["uninstall", "a"]):
                self.call("fleet", *cmd, code=2)
        with patch("gpu_turbo.node.daemon.ensure", side_effect=AssertionError("unexpected wake")):
            for op in rpc.ADMIN:
                req = dict(v=1, op=op, args={}, req_id="r-admin")
                self.assertEqual(rpc.handle(self.dir, req)["error"]["code"], "forbidden")
                with self.assertRaises(local.Failure):
                    self.client.write("a", op)
            self.assertEqual(rpc.handle(self.dir, dict(v=1, op="submit", args={}), admin=True)["error"]["code"],
                             "forbidden")
        self.assertFalse(self.client.pending())

    def test_policy_authority_negotiated_without_local_override(self):
        transport = self.t.rpc
        self.t.sims["a"].policy["cpu_reserve"] = 11
        def negotiated(h, req):
            if req["op"] == "hello":
                return dict(transport(h, req), capabilities=["readonly", "node_policy", "admin"])
            if req["op"] == "submit":
                self.assertNotIn("policy_hash", req["client"])
            return transport(h, req)
        with patch.object(self.t, "rpc", side_effect=negotiated):
            self.call("submit", "-H", "a", "--", "true")
        self.assertEqual(self.t.sims["a"].policy["cpu_reserve"], 11)
        self.assertNotIn(("a", "set_policy"), self.t.calls)

    def test_legacy_wire_revision_is_limited_to_the_compatible_node(self):
        self.t.versions["a"] = "0.2.25"
        self.client.metadata.clear()
        with patch.object(self.t, "rpc", wraps=self.t.rpc) as send:
            self.call("submit", "-H", "a", "--", "true")
        msg, = [c.args[1] for c in send.call_args_list if c.args[1]["op"] == "submit"]
        self.assertEqual((msg["client"]["version"], msg["client"]["build_version"]), ("0.2.25", VERSION))
        self.assertIn("policy_hash", msg["client"])
