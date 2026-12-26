"""Explicit maintenance entry point. An SSH login with a full shell is still privileged."""
import argparse
import json
import sys

from gpu_turbo.node.common import VERSION, policy_hash
from gpu_turbo.node.rpc import ADMIN
from .client import Client, version
from .local import Failure, uid
from .transport import CONTROL, NODE, Transport, archive, content_hash


class AdminTransport(Transport):
    REMOTE_OPS = Transport.REMOTE_OPS | {"upload", "confirm_deploy", "cron", "stopped", "uninstall"}

    def ensure(self, host):
        self.shell(host, NODE + "ensure")

    def admin(self, host, req):
        if req["op"] not in ADMIN:
            raise Failure("not a management operation", 2)
        return self.exchange(host, NODE + "admin", req, CONTROL)


class AdminClient(Client):
    def __init__(self, config=None, transport=None):
        super().__init__(config, transport)
        if transport is None:
            self.transport = AdminTransport(self.config)

    def manage(self, host, op, **args):
        req = dict(v=1, op=op, args=args, req_id=uid("r"), client=dict(version=VERSION))
        return self.transport.admin(host, req)

    def push_policy(self, h):
        return self.manage(h, "set_policy", policy=self.policy(h))

    def stop(self, h):
        self.manage(h, "shutdown")
        self.transport.remote(h, "stopped")

    def deploy(self, h, autostart=False):
        # Replacing the executable never implicitly replaces the policy.
        t = self.transport
        meta = t.remote(h, "meta")
        current = meta["version"]
        uploaded = False
        replaced_live = False
        if (current is None or version(current) <= version(VERSION)) and meta["content_hash"] != content_hash():
            uploaded = t.remote(h, "upload", VERSION, content_hash(), data=archive())
            replaced_live = uploaded and meta["content_hash"] and meta.get("daemon", True)
            # An alternate SSH route might have already installed this build
            # before returning a lost response. Re-read even for a no-op upload.
            meta = t.remote(h, "meta")
            if meta["content_hash"] != content_hash():
                raise Failure(h + ": node package changed during deployment")
        self.metadata[h] = meta
        if meta.get("restart_pending") and meta["content_hash"] != content_hash():
            raise Failure(h + ": pending deployment belongs to another build")
        if meta.get("restart_required", replaced_live):
            self.stop(h)
        t.ensure(h)
        hello = self.read(h, "hello")
        if hello.get("v") != 1:
            raise Failure("incompatible node protocol")
        if not hello.get("daemon_alive") or hello.get("content_hash", meta["content_hash"]) != meta["content_hash"]:
            raise Failure(h + ": node deployment not confirmed")
        if meta.get("restart_pending"):
            t.remote(h, "confirm_deploy", meta["content_hash"])
        if autostart:
            t.remote(h, "cron", "on")
        return dict(version=self.meta(h)["version"], uploaded=uploaded, policy_changed=False,
                    matches_local=hello["policy_hash"] == policy_hash(self.policy(h)))

    def uninstall(self, h, force):
        if not force and self.read(h, "list")["jobs"]:
            raise Failure(h + " has active jobs")
        self.transport.remote(h, "cron", "off")
        self.transport.remote(h, "uninstall")
        self.metadata.pop(h, None)
        return dict(uninstalled=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gtb-admin", description="显式维护单个计算节点")
    sub = parser.add_subparsers(dest="op", required=True)
    for op in ("deploy", "policy", "autostart", "uninstall", "start"):
        cmd = sub.add_parser(op)
        cmd.add_argument("host")
        if op == "deploy":
            cmd.add_argument("--autostart", action="store_true")
        elif op == "policy":
            cmd.add_argument("--apply", action="store_true", help="确认将这台主机的本地策略写到节点")
        elif op == "autostart":
            cmd.add_argument("mode", choices=["on", "off"])
        elif op == "uninstall":
            cmd.add_argument("--force", action="store_true")
    a = parser.parse_args(argv)
    try:
        client = AdminClient()
        h, = client.select([a.host])
        if a.op == "deploy":
            result = client.deploy(h, a.autostart)
        elif a.op == "policy":
            if a.apply:
                result = client.push_policy(h)
            else:
                result = dict(current=client.read(h, "status")["policy"], proposed=client.policy(h))
        elif a.op == "autostart":
            result = client.transport.remote(h, "cron", a.mode)
        elif a.op == "start":
            client.transport.ensure(h)
            result = client.read(h, "hello")
        else:
            result = client.uninstall(h, a.force)
        print(json.dumps({h: result}, ensure_ascii=False))
    except (Failure, ValueError, OSError) as exc:
        print("gtb-admin: " + str(exc), file=sys.stderr)
        return getattr(exc, "code", 2)
    return 0
