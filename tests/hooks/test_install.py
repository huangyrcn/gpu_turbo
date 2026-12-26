import contextlib
import io
import os
from pathlib import Path
import shlex
import tempfile
import unittest
from unittest import mock

from gpu_turbo import install


class InstallTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="gtb-home-")
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.bindir = self.home / ".local/bin"
        env = mock.patch.dict(os.environ, HOME=tmp.name, PATH=str(self.bindir) + os.pathsep + "/usr/bin:/bin")
        env.start()
        self.addCleanup(env.stop)
        self.calls = []
        call = mock.patch.object(install.subprocess, "call", side_effect=lambda cmd: self.calls.append(cmd) or 0)
        call.start()
        self.addCleanup(call.stop)

    def run_install(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = install.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_refuses_to_overwrite_foreign_files(self):
        self.bindir.mkdir(parents=True)
        (self.bindir / "gpu-turbo").write_text("#!/bin/sh\necho someone else\n")
        code, out, err = self.run_install("--agent", "claude")
        self.assertEqual(code, 1)
        self.assertIn("gpu-turbo", err)
        self.assertEqual((self.bindir / "gpu-turbo").read_text(), "#!/bin/sh\necho someone else\n")
        self.assertFalse(os.path.lexists(str(self.bindir / "gtb")))
        os.symlink(str(install.PLUGIN / "bin/gtb"), str(self.bindir / "gtb"))
        (self.bindir / "gpu-turbo").unlink()
        self.assertEqual(self.run_install()[0], 1)
        self.assertTrue((self.bindir / "gtb").is_symlink())

    def test_writes_launchers_and_only_prints_commands(self):
        for _ in range(2):  # 第二次覆盖自己写的启动脚本
            code, out, _ = self.run_install()
            self.assertEqual(code, 0)
        for name in ("gtb", "gpu-turbo"):  # 两个都直接指向 bin/gtb，不经插件里的软链
            path = self.bindir / name
            self.assertTrue(os.access(str(path), os.X_OK))
            self.assertIn('exec %s "$@"' % shlex.quote(str(install.PLUGIN / "bin/gtb")), path.read_text())
        for line in ("claude plugin marketplace add %s" % install.REPO, "claude plugin install gpu-turbo@gpu-turbo",
                     "codex plugin add gpu-turbo@gpu-turbo", "agy plugin install %s" % install.PLUGIN):
            self.assertIn(line, out)
        self.assertEqual(self.calls, [])

    def test_admin_is_opt_in(self):
        self.assertEqual(self.run_install()[0], 0)
        admin = self.bindir / "gtb-admin"
        self.assertFalse(admin.exists())
        self.assertEqual(self.run_install("--admin")[0], 0)
        self.assertTrue(os.access(admin, os.X_OK))
        self.assertIn("bin/gtb-admin", admin.read_text())

    def test_apply_runs_the_printed_commands(self):
        code, out, _ = self.run_install("--agent", "agy", "--apply")
        self.assertEqual((code, self.calls), (0, [["agy", "plugin", "install", str(install.PLUGIN)]]))
        self.assertNotIn("Claude Code", out)

    def test_refuses_a_plugin_cache_copy_unless_forced(self):
        cache = self.home / ".codex/plugins/cache/gpu-turbo/gpu-turbo/0.1.0"
        with mock.patch.object(install, "PLUGIN", cache), mock.patch.object(install, "REPO", cache.parents[1]):
            code, _, err = self.run_install("--agent", "codex")
            self.assertEqual(code, 1)
            self.assertIn("从仓库检出目录运行", err)
            self.assertFalse(self.bindir.exists())
            self.assertEqual(self.run_install("--agent", "codex", "--force")[0], 0)
        self.assertIn(str(cache / "bin/gtb"), (self.bindir / "gtb").read_text())
