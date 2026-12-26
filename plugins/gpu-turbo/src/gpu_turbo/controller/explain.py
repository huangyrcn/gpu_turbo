"""Describe one job without attempting placement, recovery, or replay."""
from datetime import datetime, timezone

from .transport import Unreachable


def explain(client, jid):
    host, item = client.info(jid)
    job = item["job"]
    res = job.get("res", {})
    result = dict(id=job["id"], host=host, state=job["state"],
                  requested={key: res.get(key) for key in ("cpus", "mem_mib", "gpus", "vram_mib")},
                  reason=job.get("blocked_reason") or job.get("reason") or job["state"],
                  reason_at=job.get("blocked_reason_at"))
    pending = item.get("pending_request") or job.get("request_id")
    if pending:
        result["request_id"] = pending
    if host is None:
        if pending:
            result["reason"] = ("等待前置任务" if job["state"] == "held" else "尚未确认送达") + "，请核对 gtb pending 中的 " + pending
        return result
    if job["state"] != "queued":
        return result
    # The scheduler can retain a reason for 30 s. Show the new sample separately,
    # never present it as measurements from the instant the job was blocked.
    try:
        snap = client.status(host)
    except Unreachable as exc:
        result["sample_error"] = str(exc)
        return result
    mem = snap.get("mem", {})
    fields = ("free_mib", "available_mib", "headroom_mib", "cgroup_limit_mib", "cgroup_free_mib",
              "cgroup_growth_mib", "cgroup_room_detail", "committed_mib", "commit_limit_mib",
              "reserved_unused_mib", "elastic_unused_mib", "limit_mib", "limit_free_mib", "pause_reason")
    cap = snap.get("policy", {}).get("gpu_cap_state", {})
    result["sample"] = dict(ts=snap["ts"], cpu_free=snap["cpu"]["free"],
                            memory={k: mem[k] for k in fields if k in mem},
                            cards={k: cap[k] for k in ("cap", "max", "leased", "empty", "hold") if k in cap})
    return result


def render(out):
    def stamp(ts):
        return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds")

    lines = ["%s @ %s  %s" % (out["id"], out["host"] or "local", out["state"])]
    if out["reason_at"]:
        lines.append("调度记录 " + stamp(out["reason_at"]))
    lines.append(str(out["reason"]))
    request = out["requested"]
    if request.get("mem_mib"):
        lines.append("申请主机内存 %.1f GiB" % (request["mem_mib"] / 1024))
    sample = out.get("sample")
    if sample:
        mem = sample["memory"]
        vals = [name + " %.1f GiB" % (mem[k] / 1024) for k, name in (
            ("available_mib", "整机可用"), ("cgroup_free_mib", "控制组余量"), ("free_mib", "可调度"))
            if mem.get(k) is not None]
        detail = mem.get("cgroup_room_detail")
        if detail:
            vals.append("%s 阈值 %.1f GiB，已扣除缓存 %.1f GiB" %
                        (detail["group"], detail["limit_mib"] / 1024, detail["clean_cache_mib"] / 1024))
        lines.append("另取样本 %s，CPU 可用 %.1f 核，%s" % (stamp(sample["ts"]), sample["cpu_free"], "，".join(vals)))
    if "sample_error" in out:
        lines.append(out["sample_error"])
    return "\n".join(lines)
