"""Admission on occupied cards using a rolling high-water mark of external memory."""

MAX_GAP = 120
ACCOUNTING_GRACE = 60
NEW_PROCESS_WAIT = 60
GROWTH_WAIT = 30


def _push(history, now, window, size):
    # Decreasing maxima, with the newest timestamp for ties.
    return [[t, n] for t, n in history if now - t <= window and n > size] + [[now, size]]


def _reused(prior, app):
    return bool(prior.get("start") and app.get("start") and prior["start"] != app["start"])


def _track(card, old, bad, now, window):
    # String keys survive SQLite JSON round trips. Keep a known birth time
    # through /proc permission failures, but never merge two known identities.
    previous = old.get("processes", {})
    processes = {}
    changed = False
    for app in card["external"]:
        pid = str(app["pid"])
        prior = previous.get(pid, {})
        if _reused(prior, app):
            prior = {}
            changed = True
        new = not prior and app["pid"] not in old.get("pids", ())
        size = max(app["used_mib"], app.get("high_mib", 0))
        history = _push(prior.get("history", ()), now, window, size)
        hold = now + NEW_PROCESS_WAIT if new and old else prior.get("hold", now)
        baseline = prior.get("baseline", size)
        if size > baseline + .05 * card["total_mib"]:
            hold = max(hold, now + GROWTH_WAIT)
            baseline = size
        processes[pid] = dict(start=app.get("start") or prior.get("start"), history=history,
                              hold=hold, baseline=min(baseline, history[0][1]))
    for pid, prior in previous.items():
        if pid in processes:
            continue
        if not bad and (pid in card.get("departed", ()) or prior.get("missing")):
            changed = True
        else:
            processes[pid] = dict(prior, missing=not bad)
    return processes, changed


def observe(cards, policy, state, now):
    window = policy["gpu_cap_share"]["steady_s"]
    previous = state.get("peaks", {})
    if not 0 <= now - state.get("ts", now) <= MAX_GAP or state.get("window") != window:
        previous = {}
    peaks = {}
    for card in cards:
        used = card["external_mib"]
        if not card["healthy"] or used is None or used <= policy["clean_threshold_mib"]:
            continue
        uuid = card["uuid"]
        old = previous.get(uuid, {})
        expired = old.get("bad") and now - old["good"] > ACCOUNTING_GRACE
        if old.get("total") != card["total_mib"] or expired:
            old = {}
        bad = used - sum(a["used_mib"] for a in card["external"]) > policy["clean_threshold_mib"]
        if bad and (not old or now - old["good"] > ACCOUNTING_GRACE):
            continue

        processes, changed = _track(card, old, bad, now, window)
        # Total use guards against unexplained memory without charging the same
        # bytes twice. A confirmed departure invalidates only the old group total.
        history = _push(() if changed else old.get("history", ()), now, window, used)
        budget = max(history[0][1], sum(proc["history"][0][1] for proc in processes.values()))
        growth = now if changed else old.get("growth", old.get("hold", now))
        baseline = used if changed else old.get("baseline", used)
        if used > baseline + .05 * card["total_mib"]:
            growth = max(growth, now + GROWTH_WAIT)
            baseline = used
        hold = max([growth] + [proc["hold"] for proc in processes.values()])
        peaks[uuid] = dict(total=card["total_mib"], since=old.get("since", now),
                           good=old["good"] if bad else now, bad=bad, processes=processes,
                           history=history, peak_mib=budget, hold=hold, growth=growth,
                           baseline=min(baseline, history[0][1]))
    return dict(ts=now, window=window, peaks=peaks)


def allowance(card, state, window, ours, margin):
    record = state.get("peaks", {}).get(card["uuid"])
    if not record or state["ts"] - record["since"] < window:
        return 0, "collecting external GPU memory peak for %d s" % window
    processes = record.get("processes", {})
    if record["bad"] or any(str(a["pid"]) not in processes or _reused(processes[str(a["pid"])], a)
                            for a in card["external"]):
        return 0, "waiting for GPU process accounting"
    if state["ts"] < record["hold"]:
        return 0, "new external process or rising GPU memory"
    # A fresh read-only probe may be newer than the last scheduling tick.
    growth = sum(max(0, max(a["used_mib"], a.get("high_mib", 0))
                     - processes[str(a["pid"])]["history"][0][1]) for a in card["external"])
    peak = max(record["history"][0][1], card["external_mib"],
               sum(proc["history"][0][1] for proc in processes.values()) + growth)
    # The driver-reserved portion is absent from both free and used memory.
    room = max(0, card["free_mib"] + card["used_mib"] - peak - ours - margin)
    return room, "external peak %d MiB, %d MiB free" % (peak, room)
