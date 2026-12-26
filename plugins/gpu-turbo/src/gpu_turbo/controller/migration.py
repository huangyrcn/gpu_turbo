import socket
import sys
import time

from gpu_turbo import kernel
from .local import Failure, uid
from .placement import simulation


def successor_spec(job, successor):
    fields = ("group", "array_index", "name", "project", "profile", "owner", "kind", "command", "variants",
              "after", "res", "tags", "priority", "time_limit_s", "idle_timeout_s", "retries_oom", "claim_ttl_s",
              "enqueued_at", "attempt", "retry_gpu_uuid")
    spec = {k: job[k] for k in fields}
    if job.get("default_cpus"):
        spec["res"] = dict(spec["res"], cpus=None)
    spec.update(id=successor, prev=job["id"], declared_vram_mib=job.get("declared_vram_mib", job["res"]["vram_mib"]))
    if "pending_oom_cap" in job:
        spec["pending_oom_cap"] = job["pending_oom_cap"]
    if job["kind"] == "batch":
        # On a return hop the original run IDs are still reserved on this host.
        spec["run_ids"] = [uid("r", [successor, i]) for i in range(job["retries_oom"] + 1)]
    return spec


def fits(spec, snap):
    now = time.time()
    candidate = simulation(spec, snap, now)

    def grants(jobs):
        plan = kernel.schedule(dict(snap, jobs=jobs), snap, snap["policy"], now)
        return {g["job"]: sorted((l["reserved_mib"] for l in g["leases"]), reverse=True) for g in plan["grants"]}

    after = grants(snap["jobs"] + [candidate])
    if candidate["id"] not in after:
        return False
    for jid, sizes in grants(snap["jobs"]).items():
        if jid not in after or len(after[jid]) < len(sizes) or any(a < b for a, b in zip(after[jid], sizes)):
            return False
    return True


def finish(client, source, job):
    dest = job["to"]
    spec = successor_spec(job, job["successor"])
    # Unknown delivery reuses the pending request. A confirmed rejection needs a new
    # request ID because the destination retains its original response for 24 hours.
    result, = client.write(dest, "submit", outbox_key="submit-" + spec["id"], jobs=[spec])["jobs"]
    if result["status"] == "rejected":
        raise Failure(spec["id"] + ": " + result["reason"])
    client.write(source, "migrate_done", req_id="moved-" + spec["id"], id=job["id"])


def migrate(client, snaps):
    jobs = [(h, j) for h, s in snaps.items() for j in s.get("jobs", [])]
    for source, job in sorted(jobs, key=lambda pair: pair[1]["state"] != "migrating"):
        try:
            if job["state"] == "migrating":
                dest = job["to"]
                if not snaps.get(dest, {}).get("deployed"):
                    continue
                spec = successor_spec(job, job["successor"])
            # Local follower patch: only start migrations for jobs submitted from this machine;
            # other controllers move their own jobs. Rolling forward "migrating" jobs stays shared.
            elif (job["state"] == "queued" and not job["pinned"] and len(job["hosts"]) > 1
                  and (job.get("owner") or {}).get("controller") == socket.gethostname()
                  and snaps[source]["ts"] - job["arrived_at"] > 60):
                successor = uid("j")
                spec = successor_spec(job, successor)
                dest = next((h for h in job["hosts"] if h != source and snaps.get(h, {}).get("deployed")
                             and fits(spec, snaps[h])), None)
                if dest is None:
                    continue
                job = client.write(source, "migrate_out", id=job["id"], to=dest, successor=successor)["job"]
                if job is None:
                    continue
                spec = successor_spec(job, job["successor"])
            else:
                continue
            # The next decision must account for this submission even if its acknowledgement is lost.
            target = snaps[dest]
            if not any(j["id"] == spec["id"] for j in target["jobs"]):
                target["jobs"].append(simulation(spec, target, time.time()))
            finish(client, source, job)
            snaps[source]["jobs"] = [j for j in snaps[source]["jobs"] if j["id"] != job["id"]]
        except Failure as exc:
            print(str(exc), file=sys.stderr)
