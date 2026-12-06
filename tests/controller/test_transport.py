from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

from gpu_turbo.controller.client import Client
from gpu_turbo.controller.transport import SSH, Transport, Unreachable, archive, content_hash
from gpu_turbo.node.common import VERSION


class TransportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, PATH=tmp.name + os.pathsep + os.environ["PATH"], HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        self.t = Transport(dict(hosts=dict(h=dict(ssh=["primary", "backup"]))))

    def ssh(self, script):
        stub = self.root / "ssh"
        stub.write_text("#!/bin/sh\nfor arg do prev=$last; last=$arg; done\n" + script)
        stub.chmod(0o755)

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
            client = Client(self.t.config, self.t)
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
