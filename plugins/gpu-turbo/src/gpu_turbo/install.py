"""gtb install：在 ~/.local/bin 放 gtb / gpu-turbo 启动脚本，打印各宿主的安装命令（--apply 时代为执行）。"""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

PLUGIN = Path(__file__).resolve().parents[2]
REPO = PLUGIN.parents[1]
MARK = "# gpu-turbo launcher, written by gtb install"
STEPS = {
    "claude": ("Claude Code", [["claude", "plugin", "marketplace", "add", str(REPO)],
                               ["claude", "plugin", "install", "gpu-turbo@gpu-turbo"]]),
    "codex": ("Codex", [["codex", "plugin", "marketplace", "add", str(REPO)],
                        ["codex", "plugin", "add", "gpu-turbo@gpu-turbo"]]),
    "agy": ("Antigravity", [["agy", "plugin", "install", str(PLUGIN)]]),
}
NOTES = {}


def ours(path):
    return path.is_file() and not path.is_symlink() and MARK in path.read_text(errors="replace")


def main(argv):
    parser = argparse.ArgumentParser(prog="gtb install")
    parser.add_argument("--admin", action="store_true", help="另装节点管理命令 gtb-admin")
    parser.add_argument("--agent", choices=["claude", "codex", "agy", "all"], default="all")
    parser.add_argument("--apply", action="store_true", help="执行打印出的安装命令")
    parser.add_argument("--force", action="store_true", help="这份插件不在仓库检出目录里也照样安装")
    args = parser.parse_args(argv)
    # 宿主的插件缓存只复制插件目录、按版本分目录：启动脚本指向那里，宿主升级或清缓存后就失效
    if not (REPO / ".claude-plugin/marketplace.json").is_file() and not args.force:
        print("gtb install: %s 不在 gpu-turbo 仓库的检出目录里（像是宿主的插件缓存或安装副本），"
              "启动脚本指向它会在宿主升级后失效。请从仓库检出目录运行 plugins/gpu-turbo/bin/gtb install；"
              "确实要用这一份就加 --force。" % PLUGIN, file=sys.stderr)
        return 1
    bindir = Path.home() / ".local/bin"
    launchers = [bindir / "gtb", bindir / "gpu-turbo"]
    if args.admin:
        launchers.append(bindir / "gtb-admin")
        if not (PLUGIN / "bin/gtb-admin").is_file():
            print("gtb install: missing gtb-admin launcher", file=sys.stderr)
            return 1
    foreign = [str(path) for path in launchers if os.path.lexists(str(path)) and not ours(path)]
    if foreign:
        print("gtb install: 已存在且不是 gtb install 写的，不覆盖：%s" % ", ".join(foreign), file=sys.stderr)
        return 1
    bindir.mkdir(parents=True, exist_ok=True)
    for path in launchers:
        target = PLUGIN / "bin" / ("gtb-admin" if path.name == "gtb-admin" else "gtb")
        path.write_text("#!/bin/sh\n%s\nexec %s \"$@\"\n" % (MARK, shlex.quote(str(target))))
        path.chmod(0o755)
        print("%s -> %s" % (path, target))
    if str(bindir) not in os.environ.get("PATH", "").split(os.pathsep):
        print("注意：%s 不在 PATH 上，把它加进 shell 配置后 agent 才能直接运行 gtb。" % bindir)
    for agent in STEPS if args.agent == "all" else [args.agent]:
        title, commands = STEPS[agent]
        print("\n%s:" % title)
        for command in commands:
            print("  " + " ".join(shlex.quote(word) for word in command))
            if args.apply and subprocess.call(command) != 0:
                print("gtb install: 命令失败，停在这里。", file=sys.stderr)
                return 1
        if agent in NOTES:
            print("  # " + NOTES[agent])
    if not args.apply:
        print("\n上面的命令没有执行。确认后自己运行，或者加 --apply 让 gtb install 代为执行。")
    return 0
