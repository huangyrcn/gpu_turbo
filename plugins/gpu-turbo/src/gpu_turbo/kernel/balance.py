"""Spread simultaneous grants without revisiting admission or moving running jobs."""


def _cohort(job):
    res = job["res"]
    if (job.get("kind") != "batch" or res["gpus"] != [1, 1] or not res["vram_mib"]
            or res["exclusive"] or res["light"] or job["retry_gpu_uuid"] or job["starving"]
            or job.get("prev") or job.get("attempt")):
        return None
    return (job["project"], job.get("session"), job.get("group"), job["arrived_at"], job["priority"],
            res["vram_mib"], res.get("fixed_vram"), res["cpus"], res.get("fixed_cpus"),
            res["mem_mib"], res.get("fixed_mem"), res.get("mps"))


def balance_new_cards(before, cards, grants, jobs, packed):
    """Only the grants leave this scheduling pass. Its queue, drains and card set stay fixed."""
    if len(grants) < 4 or len(before) < 2:
        return
    groups = {}
    for old in before:
        if old["leases"] or old.get("drain_job") or not old.get("name"):
            continue
        card = cards[old["index"], old["uuid"]]
        if card["class"] != "own":
            continue  # excludes external, unused, exclusive, unhealthy and draining cards
        leases = card["leases"]
        keys = [None if l["job"] in packed else _cohort(jobs[l["job"]]) for l in leases]
        if None in keys:
            continue
        # Pin each opener and every other request shape, including later large grants.
        movable = [l for l, key in zip(leases[1:], keys[1:]) if key == keys[0]]
        group = (card["name"], card["total_mib"], keys[0])
        groups.setdefault(group, []).append((card, movable))

    for peers in groups.values():
        if len(peers) > 1:
            _spread(peers, grants)


def _spread(peers, grants):
    size = peers[0][0]["leases"][0]["reserved_mib"]
    load = [len(card["leases"]) for card, _ in peers]
    free = [card["sched_free_mib"] for card, _ in peers]
    indices = range(len(peers))
    while True:
        src = max((i for i in indices if peers[i][1]), key=load.__getitem__, default=None)
        dst = min((i for i in indices if free[i] >= size), key=load.__getitem__, default=None)
        if src is None or dst is None or load[src] <= load[dst] + 1:
            break
        # Move the last additional grant first. Copy it so candidate snapshots stay intact.
        lease = peers[src][1].pop()
        card = peers[dst][0]
        grants[lease["job"]]["leases"] = [dict(lease, gpu_index=card["index"], gpu_uuid=card["uuid"])]
        load[src] -= 1
        load[dst] += 1
        free[src] += size
        free[dst] -= size
