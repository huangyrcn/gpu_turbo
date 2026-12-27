"""Admission on occupied cards using a rolling high-water mark of external memory."""

MAX_GAP = 120
ACCOUNTING_GRACE = 60
NEW_PROCESS_WAIT = 60
GROWTH_WAIT = 30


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
        pids = sorted(a["pid"] for a in card["external"])
        bad = used - sum(a["used_mib"] for a in card["external"]) > policy["clean_threshold_mib"]
        if bad and (not old or now - old["good"] > ACCOUNTING_GRACE):
            continue

        # Keep decreasing maxima. A short mismatch still contributes the full
        # unattributed residual, and can never grant on that tick.
        history = [[ts, size] for ts, size in old.get("history", ())
                   if now - ts <= window and size > used]
        history.append([now, used])
        hold = old.get("hold", now)
        if set(pids).difference(old.get("pids", pids)):
            hold = max(hold, now + NEW_PROCESS_WAIT)
        # Pause on a new high, including a ramp over several consecutive samples.
        baseline = old.get("baseline", used)
        if used > baseline + .05 * card["total_mib"]:
            hold = max(hold, now + GROWTH_WAIT)
            baseline = used
        peaks[uuid] = dict(total=card["total_mib"], since=old.get("since", now),
                           good=old["good"] if bad else now, bad=bad, pids=pids,
                           history=history, hold=hold, baseline=min(baseline, history[0][1]))
    return dict(ts=now, window=window, peaks=peaks)


def allowance(card, state, window, ours, margin):
    record = state.get("peaks", {}).get(card["uuid"])
    if not record or state["ts"] - record["since"] < window:
        return 0, "collecting external GPU memory peak for %d s" % window
    if record["bad"] or set(a["pid"] for a in card["external"]).difference(record["pids"]):
        return 0, "waiting for GPU process accounting"
    if state["ts"] < record["hold"]:
        return 0, "new external process or rising GPU memory"
    peak = max(record["history"][0][1], card["external_mib"])
    # The driver-reserved portion is absent from both free and used memory.
    room = max(0, card["free_mib"] + card["used_mib"] - peak - ours - margin)
    return room, "external peak %d MiB, %d MiB free" % (peak, room)
