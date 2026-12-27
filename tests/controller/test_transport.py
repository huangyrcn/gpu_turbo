from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import hashlib
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

from gpu_turbo.controller.admin import AdminClient, AdminTransport
from gpu_turbo.controller.local import Failure
from gpu_turbo.controller.transport import RPCError, SSH, Transport, Unreachable, archive, content_hash
from gpu_turbo.node import store
from gpu_turbo.node.common import VERSION, acquire


class TransportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # The SSH stub shares HOME with the client. Keep its simulated node
        # state separate from the controller's local channel locks.
        env = patch.dict(os.environ, PATH=tmp.name + os.pathsep + os.environ["PATH"], HOME=tmp.name,
                         GPU_TURBO_CTL_HOME=str(self.root / "controller"))
        env.start()
        self.addCleanup(env.stop)
        self.t = Transport(dict(hosts=dict(h=dict(ssh=["primary", "backup"]))))

    def ssh(self, script):
        stub = self.root / "ssh"
        stub.write_text("#!/bin/sh\nfor arg do prev=$last; last=$arg; done\n" + script)
        stub.chmod(0o755)

    def test_read_uses_isolated_adapter_and_never_falls_back_to_node_rpc(self):
        self.ssh('case "$last" in "python3 -IBS -c "*) exec /bin/sh -c "$last";; *) touch "$HOME/fallback"; exit 1;; esac\n')
        code = self.root / ".local/share/gpu-turbo/gpu_turbo.pyz"
        code.parent.mkdir(parents=True)
        code.write_bytes(archive())
        state = self.root / ".local/state/gpu-turbo"
        req = dict(v=1, op="list", args={}, client=dict(version="9.9.9"))
        with self.assertRaisesRegex(Unreachable, "offline"):
            self.t.rpc("h", req)
        self.assertFalse(state.exists())
        with closing(store.connect(state)) as db, acquire(state / "daemon.lock"):
            self.assertEqual(self.t.rpc("h", req), {"jobs": []})
            with self.assertRaisesRegex(RPCError, "unsupported query protocol"):
                self.t.rpc("h", dict(req, v=2))
            self.assertFalse((state / "wake").exists())
            self.assertFalse(db.execute("SELECT * FROM requests").fetchall())
        self.assertFalse((self.root / "fallback").exists())

    def test_timeout_tries_alias_and_json_ignores_banner(self):
        self.ssh("""if [ "$prev" = primary ]; then exec sleep 5; fi
echo motd
echo 123
echo '{"ok":true}'
echo logout
""")
        shell = self.t.shell
        with patch.object(self.t, "shell", side_effect=lambda h, cmd, data: shell(h, cmd, data, 2)):
            self.assertEqual(self.t.json("h", "rpc"), {"ok": True})
        self.assertIn("ServerAliveInterval=15", SSH)
        self.assertIn("ServerAliveCountMax=2", SSH)

    def test_truncation_repair_equal_version_and_no_downgrade(self):
        self.ssh('exec /bin/sh -c "$last"\n')
        code = self.root / ".local/share/gpu-turbo/gpu_turbo.pyz"
        data = archive()
        with self.assertRaises(Failure):
            self.t.remote("h", "upload", VERSION, content_hash(), data=data)
        self.assertFalse(code.exists())
        self.t = AdminTransport(self.t.config)
        self.assertTrue(self.t.remote("h", "upload", VERSION, content_hash(), data=data))
        before = code.read_bytes()
        with self.assertRaisesRegex(Unreachable, "hash mismatch"):
            self.t.remote("h", "upload", VERSION, hashlib.sha256(data + b"new build").hexdigest(),
                          data=data[:len(data)//2])
        self.assertEqual(code.read_bytes(), before)
        self.assertFalse(self.t.remote("h", "upload", "0.2.5", "older", data=b"invalid"))
        code.write_bytes(b"broken pyz")
        self.assertIsNone(self.t.remote("h", "meta")["version"])
        self.assertTrue(self.t.remote("h", "upload", VERSION, content_hash(), data=data))
        # This modifies the installed archive hash while keeping its readable version.
        with code.open("ab") as f:
            f.write(b"old content")
        self.assertEqual(self.t.remote("h", "meta")["version"], VERSION)
        self.assertTrue(self.t.remote("h", "upload", VERSION, content_hash(), data=data))
        self.assertEqual(code.read_bytes(), before)

    def deployment(self, existing=True):
        # Exercise the actual upload, metadata, confirmation and read adapter
        # in a temporary HOME. Simulate only the lifecycle of the lock holder.
        self.ssh('case "$last" in *" node ensure"|*" node admin") exit 1;; esac\nexec /bin/sh -c "$last"\n')
        stack = ExitStack()
        self.addCleanup(stack.close)
        state = self.root / ".local/state/gpu-turbo"
        stack.enter_context(closing(store.connect(state)))
        client = AdminClient(dict(self.t.config, defaults={}))
        holder, generation = None, 0

        def start(h):
            nonlocal holder, generation
            if holder is None:
                generation += 1
                holder = stack.enter_context(acquire(state / "daemon.lock"))
                holder.seek(0)
                holder.truncate()
                holder.write(str(generation))
                holder.flush()

        def shutdown(h, req):
            nonlocal holder
            self.assertEqual(req["op"], "shutdown")
            holder.close()
            holder = None
            return dict(shutdown=True)

        if existing:
            code = self.root / ".local/share/gpu-turbo/gpu_turbo.pyz"
            code.parent.mkdir(parents=True)
            code.write_bytes(archive() + b"old build")
            start("h")
        stack.enter_context(patch.object(client.transport, "ensure", side_effect=start))
        stack.enter_context(patch.object(client.transport, "admin", side_effect=shutdown))
        return client

    def test_deploy_recovers_lost_upload_without_accepting_old_daemon(self):
        client = self.deployment()
        t = client.transport
        # An upload committed on the node, but the SSH reply never arrived.
        self.assertTrue(t.remote("h", "upload", VERSION, content_hash(), data=archive()))
        self.assertTrue(t.remote("h", "meta")["restart_required"])
        with self.assertRaises(Failure):
            self.t.remote("h", "confirm_deploy", content_hash())
        with patch.object(client, "stop"), self.assertRaisesRegex(Unreachable, "not confirmed"):
            client.deploy("h")
        self.assertTrue(t.remote("h", "meta")["restart_required"])
        self.assertFalse(client.deploy("h")["uploaded"])
        self.assertFalse(t.remote("h", "meta")["restart_pending"])
        self.assertFalse(client.deploy("h")["uploaded"])
        t.admin.assert_called_once()

    def test_deploy_recovers_lost_hello_without_second_restart(self):
        client = self.deployment()
        with patch.object(client, "read", side_effect=Unreachable("lost reply")), self.assertRaises(Unreachable):
            client.deploy("h")
        meta = client.transport.remote("h", "meta")
        self.assertTrue(meta["restart_pending"])
        self.assertFalse(meta["restart_required"])
        self.assertFalse(client.deploy("h")["uploaded"])
        self.assertFalse(client.transport.remote("h", "meta")["restart_pending"])
        client.transport.admin.assert_called_once()

    def test_fresh_deploy_never_requests_shutdown(self):
        client = self.deployment(existing=False)
        self.assertTrue(client.deploy("h")["uploaded"])
        self.assertFalse(client.transport.remote("h", "meta")["restart_pending"])
        client.transport.admin.assert_not_called()

    def test_uninstall_removes_cron_and_code_before_shutdown(self):
        self.ssh('exec /bin/sh -c "$last"\n')
        code = self.root / ".local/share/gpu-turbo/gpu_turbo.pyz"
        code.parent.mkdir(parents=True)
        code.write_bytes(archive())
        cron = self.root / "crontab"
        cron.write_text('#!/bin/sh\ntest -f "$HOME/.local/share/gpu-turbo/gpu_turbo.pyz" || exit 1\n'
                        'if [ "$1" = -l ]; then echo "old # gpu-turbo"; else cat > "$HOME/cron-remaining"; fi\n')
        cron.chmod(0o755)
        state = self.root / ".local/state/gpu-turbo"
        state.mkdir(parents=True)
        (state / "daemon.lock").touch()
        with closing(sqlite3.connect(str(state / "state.db"))) as db:
            db.execute("CREATE TABLE meta (key PRIMARY KEY, value)")
            db.execute("BEGIN IMMEDIATE")
            client = AdminClient(self.t.config)
            client.meta("h")
            with patch.object(client, "read", return_value=dict(jobs=[])), ThreadPoolExecutor() as pool:
                result = pool.submit(client.uninstall, "h", False)
                try:
                    end = time.monotonic() + 4
                    while code.exists() and time.monotonic() < end:
                        time.sleep(.02)
                    self.assertFalse(code.exists())
                    self.assertEqual((self.root / "cron-remaining").read_text(), "")
                    self.assertFalse(db.execute("SELECT * FROM meta").fetchall())
                finally:
                    db.commit()
                self.assertTrue(result.result()["uninstalled"])
            self.assertIsNotNone(db.execute("SELECT value FROM meta WHERE key='shutdown'").fetchone())
