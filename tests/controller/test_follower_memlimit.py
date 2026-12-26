import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from gpu_turbo.controller.client import Client
from gpu_turbo.controller.transport import RPCError
from gpu_turbo.node.common import policy, policy_hash
from gpu_turbo.controller import local

HOME = Path("/node/.local/state/gpu-turbo")
CONFIG = dict(version=1, defaults={}, hosts=dict(a=dict(ssh=["a"], mem_limit_mib=None, reserve_empty=2)))


class Node:
    """Checks the hash the way node/rpc.py does; `flips` changes the limit before a given call."""

    def __init__(self, **changes):
        self.policy = dict(policy(HOME, local.overrides(CONFIG, "a")), **changes)
        self.ran, self.seen, self.flips = [], [], {}

    def remote(self, h, op, *args, data=None):
        if op == "meta":
            return dict(home="/node", version="0.2.25", content_hash="x")
        return dict(daemon=True, ssh=True, flock=True, crontab=True, nvidia_smi=True, mps_control=True, python=[3, 12], version="0.2.25")

    def rpc(self, h, req):
        if len(self.seen) in self.flips:
            self.policy["mem_limit_mib"] = self.flips[len(self.seen)]
        self.seen.append(req["op"])
        sent = req["client"].get("policy_hash")
        if req["op"] != "hello" and sent is not None and sent != policy_hash(self.policy):
            raise RPCError(dict(code="policy_mismatch", message="push policy"))
        self.ran.append((req["op"], req.get("req_id")))
        if req["op"] == "status":
            return dict(policy=dict(self.policy, gpu_cap_state={}))
        if req["op"] == "hello":
            return dict(policy_hash=policy_hash(self.policy))
        return dict(ids=["j"])


class MemLimit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, GPU_TURBO_CTL_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)

    def client(self, **changes):
        node = Node(**changes)
        return Client(CONFIG, node), node

    def writes(self, node):
        return [r for r in node.ran if r[0] == "cancel"]

    def test_any_limit_is_accepted_without_waiting(self):
        for limit in (358400, 491520, 1, None):
            with self.subTest(limit=limit), patch("time.sleep", side_effect=AssertionError("waited")):
                client, node = self.client(mem_limit_mib=limit)
                client.write("a", "cancel", id="j")
                client.write("a", "cancel", id="j")
                self.assertEqual(len(self.writes(node)), 2)
                self.assertNotIn("set_policy", node.seen)
                self.assertLessEqual(node.seen.count("status"), 1)
                self.assertTrue(client.doctor("a")["policy_hash"])

    def test_write_runs_once_with_its_own_req_id(self):
        client, node = self.client(mem_limit_mib=358400)
        req = client.request("a", "cancel", dict(id="j"), True)
        client.invoke("a", req)
        self.assertEqual(self.writes(node), [("cancel", req["req_id"])])

    def test_limit_changing_again_is_followed(self):
        client, node = self.client(mem_limit_mib=358400)
        client.write("a", "cancel", id="j")
        node.policy["mem_limit_mib"] = 491520
        client.write("a", "cancel", id="j")
        node.policy["mem_limit_mib"] = None
        client.write("a", "cancel", id="j")
        self.assertEqual(len(self.writes(node)), 3)

    def test_limit_flipping_between_check_and_resend_is_retried(self):
        client, node = self.client(mem_limit_mib=358400)
        node.flips = {2: 491520}
        with patch("time.sleep") as sleep:
            client.write("a", "cancel", id="j")
        self.assertEqual(sleep.call_count, 1)
        self.assertEqual(len(self.writes(node)), 1)

    def test_other_differences_are_still_refused(self):
        for changes in (dict(reserve_empty=0), dict(gpus_allowed=[1]), dict(scratch="/x", mem_limit_mib=358400)):
            with self.subTest(changes=changes), patch("time.sleep"):
                client, node = self.client(**changes)
                with self.assertRaises(RPCError) as caught:
                    client.write("a", "cancel", id="j")
                self.assertEqual(caught.exception.kind, "policy_mismatch")
                self.assertEqual(self.writes(node), [])
                self.assertFalse(client.doctor("a")["policy_hash"])


if __name__ == "__main__":
    unittest.main()
