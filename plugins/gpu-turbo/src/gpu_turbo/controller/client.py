import os
from pathlib import Path
import time

from gpu_turbo.kernel.lifecycle import UNSUCCESSFUL
from gpu_turbo.node.query import READS
from gpu_turbo.node.common import VERSION, atomic, check, policy, policy_hash, read_json
from . import local, placement
from .local import Failure, lock, paths, uid
from .transport import RPCError, Transport, Unreachable, content_hash, parallel


REPLAYABLE = {"submit", "exec", "cancel", "release", "migrate_done"}


def version(value):
    return tuple(map(int, value.split(".")))


class Client:
    def __init__(self, config=None, transport=None):
        self.config = local.fleet() if config is None else config
        self.transport = transport or Transport(self.config)
        self.hosts = list(self.config["hosts"])
        self.metadata = {}
        self.node_hashes = {}
        self.hellos = {}
        self.outbox = paths()[1] / "outbox"

    def select(self, names):
        for h in names:
            check(h in self.hosts, "unknown host " + h)
        return names or self.hosts

    def meta(self, h):
        if h not in self.metadata:
            self.metadata[h] = self.transport.remote(h, "meta")
        return self.metadata[h]

    def policy(self, h):
        return policy(Path(self.meta(h)["home"]) / ".local/state/gpu-turbo", local.overrides(self.config, h))

    def capabilities(self, h):
        if h not in self.hellos:
            hello = self.transport.rpc(h, dict(v=1, op="hello", args={}, client=dict(version=VERSION)))
            if hello.get("v") != 1:
                raise RPCError(dict(code="version_mismatch", message=h + ": incompatible node protocol"))
            self.hellos[h] = hello
        return self.hellos[h]

    def request(self, h, op, args, write=False):
        req = dict(v=1, op=op, args=args, client=dict(version=VERSION, content_hash=content_hash()))
        if write and op not in ("set_policy", "shutdown"):
            # New nodes own the policy. Legacy nodes retain the original pin,
            # including the memory-limit exception, until an explicit upgrade.
            installed = self.meta(h)["version"]
            if not installed:
                raise Unreachable(h + ": node package is not installed")
            if version(installed) < (0, 3, 0) or "node_policy" not in self.capabilities(h).get("capabilities", []):
                req["client"]["policy_hash"] = policy_hash(self.policy(h))
        if write:
            req["req_id"] = uid("r")
        return req

    # Allow transient policy changes to settle without pushing local settings.
    # The node rejected the operation before execution. Keep the same request ID.
    POLICY_RETRY_S = (2, 4, 8, 16)

    # Follow the node's host memory limit. The node still checks every other field.
    def node_policy_hash(self, h):
        client = dict(version=VERSION, content_hash=content_hash())  # no policy_hash: never a mismatch
        status = self.transport.rpc(h, dict(v=1, op="status", args={}, client=client))
        return policy_hash(dict(self.policy(h), mem_limit_mib=status["policy"].get("mem_limit_mib")))

    def rpc(self, h, req):
        if "policy_hash" not in req["client"]:
            return self.transport.rpc(h, req)
        if h in self.node_hashes:
            req = dict(req, client=dict(req["client"], policy_hash=self.node_hashes[h]))
        try:
            return self.transport.rpc(h, req)
        except RPCError as exc:
            if exc.kind != "policy_mismatch":
                raise
            try:
                current = self.node_policy_hash(h)
            except RPCError:
                raise exc
            if current == req["client"]["policy_hash"]:
                raise
        # The rejected request did not run, so it is resent unchanged (same req_id for writes).
        result = self.transport.rpc(h, dict(req, client=dict(req["client"], policy_hash=current)))
        self.node_hashes[h] = current
        return result

    def invoke(self, h, req):
        if req["op"] in ("set_policy", "shutdown"):
            raise Failure("management operation refused by the experiment client", 2)
        client = dict(req["client"], version=VERSION, content_hash=content_hash())
        if "req_id" in req and self.meta(h)["version"] == "0.2.25":
            # This specific node release compares the v1 payload revision numerically.
            # No new verbs or resource fields may be routed through this adapter.
            if req["op"] not in REPLAYABLE:
                raise Failure("operation not supported by legacy node", 2)
            client.update(version="0.2.25", build_version=VERSION)
        req = dict(req, client=client)
        for wait in self.POLICY_RETRY_S + (None,):
            try:
                return self.rpc(h, req)
            except RPCError as exc:
                # The follower never auto-deploys or overwrites shared settings.
                if exc.kind == "version_mismatch":
                    raise RPCError(dict(code="version_mismatch", message=h + ": 节点版本与本地 gtb " + VERSION +
                                        " 不一致；本机不自动部署，先对齐本地版本")) from exc
                if exc.kind != "policy_mismatch":
                    raise
                if wait is None:
                    raise RPCError(dict(code="policy_mismatch", message=h + ": 主机策略与本地 fleet.json 不一致（mem_limit_mib 以外的项），"
                                        "等待约 30 秒仍未恢复；本机不推送策略，按服务器 "
                                        "~/.local/state/gpu-turbo/policy.json 更新 fleet.json")) from exc
                time.sleep(wait)

    def read(self, h, op, **args):
        if op not in READS:
            raise Failure("not a query", 2)
        return self.invoke(h, self.request(h, op, args))

    def enqueue(self, h, op, routing=None, req_id=None, outbox_key=None, **args):
        if op not in REPLAYABLE:
            raise Failure("not a replayable operation", 2)
        req = self.request(h, op, args, True)
        if req_id is not None:
            req["req_id"] = req_id
        return self.save_request(h, req, routing, outbox_key)

    def save_request(self, h, req, routing=None, outbox_key=None):
        path = self.outbox / ((outbox_key or req["req_id"]) + ".json")
        record = dict(host=h, request=req)
        if req["op"] in ("exec", "cancel", "release"):
            record["session"] = req["args"].get("requested_by") or local.identity(os.getcwd())[1]
        if routing is not None:
            record["routing"] = routing
        with lock(self.outbox / ".lock"):
            if outbox_key and path.exists():
                return path, read_json(path)
            atomic(path, record)
        return path, record

    def advance_held(self, path, record, snapshots, parents):
        spec, = record["request"]["args"]["jobs"]
        states, unavailable = [], []
        for jid in spec["after"]:
            try:
                if parents is None:
                    _, parent = self.info(jid)
                else:
                    key = jid
                    while key in parents and parents[key]["state"] in ("migrating", "moved"):
                        key = parents[key]["successor"]
                    if key not in parents:
                        states.append("unknown")
                        continue
                    parent = dict(job=parents[key])
            except Failure as exc:
                unavailable.append(str(exc))
                continue
            state = parent["job"]["state"]
            if state in UNSUCCESSFUL:
                local.outcomes(spec, None, "cancelled", "dep_failed")
                self.forget(path)
                return
            states.append(state)
        if unavailable:
            raise Failure(", ".join(unavailable))
        if not all(state == "succeeded" for state in states):
            return
        variants = {h: variant for h, variant in spec["variants"].items() if h in self.hosts}
        if not variants:
            return
        job = dict(spec, after=[], variants=variants)
        try:
            host, = placement.plan(self, [job], snapshots)
        except Failure as exc:
            if exc.code != 126:
                raise
            local.outcomes(spec, None, "rejected", str(exc))
            self.forget(path)
            return
        req = self.request(host, "submit", dict(jobs=[job]), True)
        req["req_id"] = record["request"]["req_id"]
        record = dict(host=host, request=req)
        # Persist the chosen destination before the first RPC, even if its response is lost.
        with lock(self.outbox / ".lock"):
            atomic(path, record)
        return record

    def deliver(self, entry, snapshots=None, parents=None, *, replay=False):
        path, record = entry
        if record.get("state") == "held":
            record = self.advance_held(path, record, snapshots, parents)
            if record is None:
                return
        if record["request"]["op"] not in REPLAYABLE:
            raise Failure("not a replayable request")
        try:
            result = self.invoke(record["host"], record["request"])
        except (Unreachable, RPCError) as exc:
            if isinstance(exc, RPCError) and exc.kind not in ("busy", "daemon_not_running", "policy_mismatch", "version_mismatch"):
                if record["request"]["op"] == "submit":
                    for job in record["request"]["args"]["jobs"]:
                        if not job.get("prev"):
                            local.outcomes(job, record["host"], "rejected", str(exc))
                elif replay and record["request"]["op"] in ("exec", "cancel", "release"):
                    req = record["request"]
                    jid = req["args"].get("id")
                    cached = local.cache()["hosts"].get(record["host"], {})
                    job = next((j for j in cached.get("jobs", []) if j["id"] == jid), {})
                    sid = record.get("session") or job.get("session") or local.identity(os.getcwd())[1]
                    event = dict(kind="request.rejected", host=record["host"], session=sid, job=jid,
                                 project=job.get("project"), group=job.get("group"), data=dict(op=req["op"], reason=str(exc)))
                    local.rejected_request(req["req_id"], event)
                self.forget(path)
                raise
            message = str(exc) + "；已记入 outbox，不要重新提交。核对 gtb pending 中的请求 " + record["request"]["req_id"]
            if isinstance(exc, RPCError):
                raise RPCError(dict(code=exc.kind, message=message)) from exc
            raise Unreachable(message) from exc
        for j in result.pop("redirects", []):
            if j["state"] == "migrating":
                raise Failure("cancellation pending: migration in progress for " + j["id"])
            current, = self.write(j["to"], "cancel", id=j["successor"],
                                  requested_by=record["request"]["args"].get("requested_by"))["ids"]
            local.replace_jobs(j["session"], {j["id"]}, current)
            local.finish_cached_jobs(record["host"], [j["id"]], "moved")
            if current not in result["ids"]:
                result["ids"].append(current)
        op = record["request"]["op"]
        if op in ("cancel", "release"):
            local.finish_cached_jobs(record["host"], result["ids"], "cancelled" if op == "cancel" else "released")
        if record["request"]["op"] == "submit":
            specs = record["request"]["args"]["jobs"]
            if ({j["id"] for j in specs} != {j.get("id") for j in result.get("jobs", [])} or
                    any(j.get("status") not in ("accepted", "duplicate", "rejected") for j in result["jobs"])):
                raise Failure("incomplete submit response；已记入 outbox，不要重新提交")
            by_id = {j["id"]: j for j in specs}
            located = []
            for item in result["jobs"]:
                spec = by_id[item["id"]]
                if item["status"] == "rejected" and "successor" in item:
                    self.hold_redirect(record, spec, item)
                    continue
                if item["status"] == "rejected":
                    if not spec.get("prev"):
                        local.outcomes(spec, record["host"], "rejected", item["reason"])
                else:
                    with local.session(spec["owner"]["session"]) as session:
                        hosts = session["submitted_hosts"].setdefault(spec["project"], [])
                        host = item.get("host", record["host"])
                        session.setdefault("job_hosts", {})[spec["id"]] = host
                        session["submitted_at"] = time.time()
                        located.append(dict(spec, host=host))
                        if host not in hosts:
                            hosts.append(host)
            local.clear_rejections([j["id"] for j in located])
            local.job_index(located)
            if snapshots is not None:
                for spec in located:
                    snap = snapshots[spec["host"]]
                    if snap.get("deployed") and not any(j["id"] == spec["id"] for j in snap["jobs"]):
                        snap["jobs"].append(placement.simulation(spec, snap, time.time()))
        self.forget(path)
        return result

    def hold_redirect(self, record, spec, item):
        # A changed dependency is not permission to deliver to a different host.
        # Persist the replacement before removing the original request.
        routing = record["routing"]
        variants = routing["variants"][spec["id"]]
        after = []
        for dep in spec["after"]:
            key, host = dep, record["host"]
            if item["reason"] == "dependency " + dep + " is moved":
                key, host = item["successor"], item["to"]
            try:
                host, parent = self.dependency(key, host)
                key = parent["id"]
            except Unreachable:
                if item["reason"] == "dependency " + dep + " is migrating":
                    key = item["successor"]
                host = None
            after.append(key)
        new = dict(spec, variants=variants, after=after)
        rid = uid("r", [record["request"]["req_id"], spec["id"], after])
        self.hold(new, rid)
        item.clear()
        item.update(id=spec["id"], status="held", host=None, request_id=rid)

    def dependency(self, jid, preferred=None):
        host, item = self.info(jid, preferred, dependency=True)
        job = item["job"]
        if job["state"] == "migrating" and host is not None:
            raise Failure("dependency migration in progress: " + jid)
        return host, job

    def forget(self, path):
        with lock(self.outbox / ".lock"):
            path.unlink(missing_ok=True)

    def write(self, h, op, **args):
        if op in REPLAYABLE:
            return self.deliver(self.enqueue(h, op, **args))
        return self.invoke(h, self.request(h, op, args, True))

    def pending(self):
        with lock(self.outbox / ".lock"):
            return [(p, read_json(p)) for p in sorted(self.outbox.glob("*.json"))]

    def pending_summary(self):
        """Describe scope before retrying. Never print commands, credentials or environment."""
        rows = []
        for _, record in self.pending():
            req = record["request"]
            jobs = req["args"].get("jobs", [])
            rows.append(dict(request=req["req_id"], op=req["op"], host=record["host"],
                             state=record.get("state", "undelivered"),
                             projects=sorted({j["project"] for j in jobs}),
                             jobs=[j["id"] for j in jobs] or [req["args"].get("id")],
                             replayable=req["op"] in REPLAYABLE))
        return rows

    def retry(self, rid):
        # Look up by the persisted ID, never by a user-provided pathname. Withdrawal
        # can change the ID of the remaining batch while keeping the same file.
        with lock(paths()[1] / "pump.lock"):
            matches = [entry for entry in self.pending() if entry[1]["request"]["req_id"] == rid]
            if len(matches) != 1:
                raise Failure("expected exactly one pending request: " + rid, 2)
            path, record = matches[0]
            h, req = record["host"], record["request"]
            if req["op"] not in REPLAYABLE:
                raise Failure("refusing to replay a management request")
            if h is not None and h not in self.hosts:
                raise Failure("host no longer configured: " + h)
            if record.get("state") == "held":
                spec, = req["args"]["jobs"]
                snapshots = self.snapshots([k for k in spec["variants"] if k in self.hosts])
                result = self.deliver((path, record), snapshots)
            else:
                result = self.deliver((path, record), replay=True)
            if result is None:
                return dict(request=rid, state="held" if path.exists() else "not_submitted")
            states = {row["status"] for row in result.get("jobs", [])}
            state = "held" if "held" in states else "rejected" if "rejected" in states else "delivered"
            return dict(request=rid, state=state, result=result)

    def hold(self, spec, rid=None):
        rid = rid or uid("r")
        record = dict(host=None, state="held", request=dict(req_id=rid, op="submit", args=dict(jobs=[spec])))
        local.job_index([spec])
        with lock(self.outbox / ".lock"):
            atomic(self.outbox / (rid + ".json"), record)
        return rid

    def local_jobs(self):
        rows = {k: dict(v["job"], ended_at=v["event"]["ts"]) for k, v in local.outcomes().items()}
        for _, record in self.pending():
            if record["request"]["op"] == "submit":
                for j in record["request"]["args"]["jobs"]:
                    rows[j["id"]] = dict(j, host=record["host"], request_id=record["request"]["req_id"],
                                         state=record.get("state", "undelivered"))
        return rows

    def cancel_pending(self, jid, sid):
        with lock(paths()[1] / "pump.lock"):
            for path, record in self.pending():
                req = record["request"]
                if req["op"] != "submit":
                    continue
                specs = req["args"]["jobs"]
                job = next((j for j in specs if j["id"] == jid), None)
                if job is None:
                    continue
                host = record["host"]
                if host is not None:
                    # A lost submit response may already have started this job.
                    cancel = self.save_request(host, dict(req, op="cancel", req_id=uid("r", ["withdraw", jid]),
                                                          args=dict(id=jid, pending_job=job, requested_by=sid)))
                    local.job_index([dict(job, host=host)])
                else:
                    local.outcomes(job, None, "cancelled", "cancelled", requested_by=sid)
                remaining = [j for j in specs if j["id"] != jid]
                with lock(self.outbox / ".lock"):
                    if remaining:
                        req.update(req_id=uid("r", [req["req_id"], jid]), args=dict(jobs=remaining))
                        atomic(path, record)
                    else:
                        path.unlink(missing_ok=True)
                if host is not None:
                    self.deliver(cancel)
                return True
        return False

    def group(self, group):
        pages = parallel(self.hosts, lambda h: self.deployed(h, "list", group=group, all=True))
        errors = [r["unreachable"] for r in pages.values() if "unreachable" in r]
        if errors:
            raise Failure(", ".join(errors))
        jobs = {j["id"]: (h, j) for h, r in pages.items() for j in r.get("jobs", [])}
        for j in self.local_jobs().values():
            if j["group"] == group:
                jobs.setdefault(j["id"], (j["host"], j))
        successors = {j["successor"] for _, j in jobs.values() if j["state"] in ("migrating", "moved")}
        if not jobs:
            raise Failure("unknown group " + group)
        return [item for jid, item in jobs.items() if jid not in successors]

    def targets(self, ids):
        for target in ids:
            if target.startswith("g-"):
                for host, job in self.group(target):
                    yield job["id"], host
            else:
                yield target, None

    def parents(self, targets):
        resolved, pending = {}, self.local_jobs()
        for jid, _ in self.targets(targets):
            if jid in pending and pending[jid]["state"] != "rejected":
                host, job = None, pending[jid]
            else:
                host, job = self.dependency(jid)
            resolved[job["id"]] = host, job
        return resolved

    def doctor(self, h):
        p = self.policy(h)
        checks = self.transport.remote(h, "doctor")
        hello = self.read(h, "hello") if checks["daemon"] else {}
        live = hello.get("policy_hash")
        checks["capabilities"] = hello.get("capabilities", [])
        checks["node_policy"] = "node_policy" in checks["capabilities"]
        checks["policy_hash"] = bool(live and (checks["node_policy"] or live == policy_hash(p) or live == self.node_policy_hash(h)))
        accel = p.get("accelerator", "auto")
        if accel == "npu":
            smi_ok = bool(checks.get("npu_smi"))
        elif accel == "nvidia":
            smi_ok = bool(checks.get("nvidia_smi"))
        else:
            smi_ok = bool(checks.get("nvidia_smi") or checks.get("npu_smi"))
        checks["ok"] = all(checks[k] for k in ("ssh", "flock", "daemon", "crontab", "policy_hash")) and smi_ok
        checks["ok"] &= checks["python"] >= [3, 8] and hello.get("v") == 1
        is_npu = (accel == "npu") or (accel == "auto" and bool(checks.get("npu_smi")) and not bool(checks.get("nvidia_smi")))
        if p.get("mps") and not is_npu:
            checks["ok"] &= checks.get("mps_control", False)
        self.build_warning(h, checks, checks)
        return checks

    def build_warning(self, h, meta, result):
        if meta["version"] == VERSION and meta["content_hash"] != content_hash():
            result["warning"] = "版本相同，宿主机代码内容不同。请联系管理员核对节点包 " + h

    def status(self, h):
        if self.meta(h)["version"] is None:
            raise Unreachable(h + ": node package is not installed")
        result = dict(self.read(h, "status"), deployed=True)
        self.build_warning(h, self.meta(h), result)
        return result

    def snapshots(self, hosts):
        requested_at = time.time()
        snapshots = parallel(hosts, self.status)
        local.update_snapshots(snapshots, requested_at)
        return snapshots

    def footer_hosts(self, project, state, refresh):
        cache = local.cache()
        snaps = cache["hosts"]
        recent = local.recent_hosts(cache)
        if not refresh or state["idle_acked"]:
            return recent
        used = set(state["submitted_hosts"].get(project, []))
        eligible = used | set(local.project_hosts(project))
        stale = [h for h in self.hosts if h in eligible and h not in recent and
                 snaps.get(h, {}).get("deployed", h in used)]
        if stale:
            def snapshot(h):
                # A footer reads an installed node. It never probes a bare host or starts an upgrade.
                return dict(self.rpc(h, self.request(h, "status", {})), deployed=True)
            now = time.time()
            return local.update_snapshots(parallel(stale, snapshot, deadline=time.monotonic() + 3), now)
        return recent

    def deployed(self, h, op, **args):
        if self.meta(h)["version"] is not None:
            return self.read(h, op, **args)
        raise Unreachable(h + ": node package is not installed")

    def event_pages(self, h, cursor, **filters):
        result = []
        while True:
            page = self.read(h, "events", cursor=cursor, limit=500, **filters)["events"]
            result.extend(page)
            if len(page) < 500:
                return result
            cursor = page[-1]["id"]

    def pump(self):
        with lock(paths()[1] / "pump.lock", blocking=False) as acquired:
            if not acquired:
                return
            cache = local.cache()
            if time.time() - cache["ts"] < 20:
                return
            # Refresh observations only. Neither forgotten requests nor work on other
            # projects may be advanced by a query, a waiter or a legacy timer.
            requested_at = time.time()
            snaps = parallel(self.hosts, self.status)
            deployed = [h for h, s in snaps.items() if s.get("deployed")]
            pages = parallel(deployed, lambda h: self.event_pages(h, cache["event_heads"].get(h, 0)))
            heads, routes, moves = {}, [], []
            for h, events in pages.items():
                if not isinstance(events, list):
                    continue
                local.publish_events(h, events)
                for e in events:
                    if e["job"]:
                        routes.append(dict(id=e["job"], host=h))
                    if e["kind"] == "job.moved" and "successor" in e["data"]:
                        successor = e["data"]["successor"]
                        routes.extend([dict(id=e["job"], successor=successor),
                                       dict(id=successor, host=e["data"]["to"], prev=e["job"])])
                        moves.append(e)
                if events:
                    heads[h] = events[-1]["id"]
            index = local.job_index(routes + [j for s in snaps.values() for j in s.get("jobs", [])])
            for event in moves:
                jid = event["job"]
                while index.get(jid, {}).get("successor") in index:
                    jid = index[jid]["successor"]
                if jid != event["job"]:
                    local.replace_jobs(event["session"], {event["job"]}, jid, index[jid]["host"])
            local.update_snapshots(snaps, requested_at, heads)

    def info(self, jid, preferred=None, dependency=False):
        local_job = self.local_jobs().get(jid)
        if local_job:
            check_host = local_job["state"] in ("rejected", "undelivered") or local_job.get("prev")
            if not check_host or local_job["host"] not in self.hosts:
                return None, dict(job=local_job, runs=[], leases=[])
            preferred = preferred or local_job["host"]
        index = local.job_index()
        original, chain = jid, []
        while index.get(jid, {}).get("successor") in index:
            chain.append(jid)
            jid = index[jid]["successor"]
            preferred = None
        h = preferred or index.get(jid, {}).get("host")
        if not h:
            h = next((h for h, snap in local.cache()["hosts"].items()
                      if any(j["id"] == jid for j in snap.get("jobs", []))), None)
        if not h:
            # Older controllers kept locations in session event pages, even after a job finished.
            sid = local.identity(os.getcwd())[1]
            h = local.read_session_location(sid, jid)
            if h:
                local.job_index([dict(id=jid, host=h)])
            elif len(self.hosts) == 1:
                h, = self.hosts
        if not h:
            raise Failure("unknown job " + jid + " in local cache; refresh with gtb ps --all --history")
        if h not in self.hosts:
            raise Failure("host %s for %s is no longer in fleet.json" % (h, jid))
        try:
            item = self.read(h, "info", id=jid)
        except RPCError as exc:
            if local_job and exc.kind == "invalid_request" and str(exc) == "unknown job " + jid:
                return None, dict(job=local_job, runs=[], leases=[])
            raise
        if local_job and local_job.get("request_id"):
            item["pending_request"] = local_job["request_id"]
        while item["job"]["state"] in ("migrating", "moved"):
            j = item["job"]
            if j["to"] not in self.hosts:
                if dependency:
                    local.job_index([dict(id=j["successor"], host=j["to"])])
                    return None, dict(job=dict(j, id=j["successor"]))
                if j["state"] == "migrating":
                    break
                raise Unreachable("unknown destination " + j["to"])
            try:
                next_item = self.read(j["to"], "info", id=j["successor"])
            except Unreachable:
                if dependency:
                    local.job_index([dict(id=j["successor"], host=j["to"])])
                    return None, dict(job=dict(j, id=j["successor"]))
                if j["state"] == "migrating":
                    break
                raise
            except RPCError as exc:
                if (j["state"] == "migrating" and exc.kind == "invalid_request"
                        and str(exc) == "unknown job " + j["successor"]):
                    break
                raise
            chain.append(j["id"])
            h, item = j["to"], next_item
        if chain:
            item["was"] = original
            local.replace_jobs(item["job"]["session"], set(chain), item["job"]["id"], h)
            item["chain"] = chain + [item["job"]["id"]]
        return h, item
