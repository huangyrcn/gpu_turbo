import argparse
import json
import os
import sqlite3
import sys

from .node import daemon, rpc
from .node.common import home_dir, identifier, node_command, service_env
from .node.supervisor import supervise


def main():
    if sys.argv[1:2] != ["node"]:
        from .cli import main as cli
        return cli()
    parser = argparse.ArgumentParser(prog="gpu-turbo")
    node = parser.add_subparsers(dest="entry", required=True).add_parser("node")
    verbs = node.add_subparsers(dest="verb", required=True)
    for verb in ("rpc", "admin", "ensure"):
        verbs.add_parser(verb)
    verbs.add_parser("daemon").add_argument("--detach", action="store_true")
    verbs.add_parser("supervise").add_argument("run_id", type=identifier)
    args = parser.parse_args()
    if args.verb in ("rpc", "admin"):
        try:
            response = rpc.handle(home_dir(), json.load(sys.stdin), admin=args.verb == "admin")
        except (ValueError, TypeError, KeyError) as exc:
            response = rpc.error("invalid_request", str(exc))
        except sqlite3.OperationalError as exc:
            if str(exc) != "database is locked":
                raise
            response = rpc.error("busy", str(exc))
        print(json.dumps(response))
        return
    try:
        home = home_dir()
    except ValueError as exc:
        parser.error(str(exc))
    if args.verb == "supervise":
        env = service_env()
        if len(env) != len(os.environ):
            os.execve(sys.executable, node_command("supervise", args.run_id), env)
        supervise(home, args.run_id)
    else:
        if args.verb == "daemon" and "GPU_TURBO_NONCE" not in os.environ:
            env = service_env()
            if len(env) != len(os.environ):
                os.execve(sys.executable, node_command(*sys.argv[2:]), env)
            daemon.run(home, args.detach)
        elif not daemon.ensure(home):
            print("daemon not running; wake requested", file=sys.stderr)
            return 125


if __name__ == "__main__":
    sys.exit(main())
