"""Optional, observation-only evaluation of external-card admission. No job or process IDs."""
import math
import sqlite3
import sys
from collections import Counter

from gpu_turbo.kernel.accounting import card_cap, unattributed, with_others
from gpu_turbo.kernel.lifecycle import request_mib
from . import store


HORIZON = 1800
MAX_GAP = 90
HISTORY = 200
MIN_WINDOWS = 20
FLOOR = 5120
KEY = "share_shadow_v1"


def predict(history, used):
    """Nearest-rank P90 of peak usage among similar starts. Input is in MiB, oldest first."""
    if len(history) < MIN_WINDOWS:
        return None
    count = max(MIN_WINDOWS, math.ceil(len(history) / 3))
    near = sorted(reversed(history), key=lambda r: abs(r[0] - used))[:count]
    peak = sorted(row[1] for row in near)[math.ceil(.9 * count) - 1]
    return max(FLOOR, ((peak - used + 511) // 512) * 512)


def finish(state, window):
    history = state["history"]
    history.append([window["start"], window["peak"]])
    del history[:-HISTORY]
    counts = state["counts"]
    counts["completed"] += 1
    for rule, budget in window["budgets"].items():
        if budget is None:
            continue  # only compare the model and paired baseline once trained
        for size, n in window["requests"]:
            counts[rule]["seen"] += n
            if size <= budget:
                counts[rule]["admitted"] += n
                if size > window["min_free"]:
                    counts[rule]["over"] += n


def update(state, status, occupied=()):
    """One non-overlapping observation per card. Mixed and missing data invalidate a window."""
    p, cards, now = status["policy"], status["gpus"], status["ts"]
    if not state or state["boot"] != status["boot_id"]:
        state = dict(boot=status["boot_id"], history=[], windows={}, ts=now,
                     counts=dict(completed=0, discarded=0, unreadable=0, **{
                         k: dict(checks=0, fits=0, seen=0, admitted=0, over=0)
                         for k in ("legacy", "fixed5", "paired5", "dynamic")}))
    windows, history = state["windows"], state["history"]
    valid = {c["uuid"]: c for c in cards if c["healthy"] and not c["leases"]
             and not unattributed(c, p)}
    for uuid, w in list(windows.items()):
        c = valid.get(uuid)
        if not c or not 0 <= now - state["ts"] <= MAX_GAP or c["total_mib"] != w["total"]:
            state["counts"]["discarded"] += 1
            state["counts"]["unreadable"] += sum(n for _, n in w["requests"])
            del windows[uuid]
            continue
        w["peak"] = max(w["peak"], c["external_mib"])
        w["min_free"] = min(w["min_free"], c["free_mib"])
        if now - w["ts"] >= HORIZON:
            finish(state, w)
            del windows[uuid]
    state["ts"] = now
    limits = card_cap(cards, p)
    share = p["gpu_cap_share"]
    steady = p["gpu_share_state"]["steady"]
    demand = Counter()
    if limits.squeeze and p["squeeze_foreign"]:
        for j in status["jobs"]:
            if (j["state"] == "queued" and j["res"]["gpus"][0] == 1 and not j["res"]["exclusive"]
                    and not j["retry_gpu_uuid"] and set(j["tags"]) <= set(p["tags"])):
                size = request_mib(j, status["profiles"])
                if size:
                    demand[size] += 1
    forecasts = {}
    for uuid, c in valid.items():
        if not with_others(c, p) or uuid not in steady or c["drain_job"]:
            continue
        if p["gpus_allowed"] is not None and c["index"] not in p["gpus_allowed"]:
            continue
        if p["gpu_share_state"]["ts"] - steady[uuid][1] < share["steady_s"]:
            continue
        used, total, free = c["external_mib"], c["total_mib"], c["free_mib"]
        if free < 2560:
            continue
        reserve = predict(history, used)
        forecasts[str(c["index"])] = reserve
        limit = int(share["ours"] * total)
        budgets = dict(legacy=min(limit, free - 2560) if used <= .6 * total else 0,
                       fixed5=min(limit, free - FLOOR),
                       paired5=None if reserve is None else min(limit, free - FLOOR),
                       dynamic=None if reserve is None else min(limit, free - reserve))
        for rule, budget in budgets.items():
            if budget is not None:
                counts = state["counts"][rule]
                counts["checks"] += sum(demand.values())
                counts["fits"] += sum(n for size, n in demand.items() if size <= budget)
        if uuid not in windows:
            windows[uuid] = dict(ts=now, start=used, peak=used, min_free=free, total=total,
                                 requests=sorted(demand.items()), budgets=budgets)
    for uuid in occupied:
        # This grant contaminates the future even if it finishes before the next tick.
        if uuid in windows:
            state["counts"]["discarded"] += 1
            state["counts"]["unreadable"] += sum(n for _, n in windows.pop(uuid)["requests"])
    state["summary"] = dict(ts=now, samples=len(history), pending=len(windows),
                            margin_mib=forecasts, **state["counts"])
    return state


def summary(db):
    try:
        data = store.meta(db, KEY, {})
        return data if isinstance(data, dict) else {}
    except (ValueError, sqlite3.Error):
        return {}


class Observer:
    """No dependency from the kernel on the observer. Reset training on daemon restart."""

    def __init__(self):
        self.state = None
        self.published = None

    def observe(self, db, status, after):
        if not (status.get("policy", {}).get("gpu_cap_share") or {}).get("shadow"):
            self.state = self.published = None
            return
        try:
            occupied = {g["uuid"] for g in after if g["leases"]}
            self.state = update(self.state, status, occupied)
            now = status["ts"]
            if self.published is None or now < self.published or now - self.published >= 60:
                with store.transaction(db, True):
                    store.put(db, KEY, self.state["summary"])
                self.published = now
        except Exception as exc:
            # This is optional telemetry after dispatch. It must never bring down the scheduler.
            if self.published is None:
                print("Shared GPU observation unavailable:", type(exc).__name__, file=sys.stderr, flush=True)
            self.state = None
            self.published = status.get("ts")
