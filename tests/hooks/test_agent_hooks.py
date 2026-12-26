"""Every legacy hook must pass through without consuming events or injecting instructions."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from gpu_turbo import cli

PLUGIN = Path(__file__).resolve().parents[2] / "plugins/gpu-turbo"
FIXTURES = Path(__file__).resolve().parent / "fixtures"


def fixture(host, name):
    return json.loads((FIXTURES / host / (name + ".json")).read_text())


def with_command(host, data, command):
    if host == "agy":
        data["toolCall"]["args"]["CommandLine"] = command
    else:
        data["tool_input"]["command"] = command
    return data


def run(host, event, data):
    out, err = StringIO(), StringIO()
    with patch("sys.stdin", StringIO(json.dumps(data))), redirect_stdout(out), redirect_stderr(err), \
            patch.object(cli, "Client", side_effect=AssertionError("hook created client")), \
            patch("subprocess.Popen", side_effect=AssertionError("hook started process")):
        code = cli.main(["hook", "--host", host, event])
    return code, out.getvalue(), err.getvalue()


class RetiredHooks(unittest.TestCase):
    def test_manifests_register_no_handlers(self):
        self.assertFalse(json.loads((PLUGIN / "hooks/hooks.json").read_text())["hooks"])
        self.assertNotIn("hooks", json.loads((PLUGIN / ".codex-plugin/plugin.json").read_text()))
        self.assertFalse(json.loads((PLUGIN / "hooks.json").read_text())["gpu-turbo"])

    def test_all_legacy_events_are_noops(self):
        for path in FIXTURES.glob("*/*.json"):
            with self.subTest(fixture=path.name):
                self.assertEqual(run(path.parent.name, path.stem.split("-")[0],
                                     json.loads(path.read_text())), (0, "", ""))
