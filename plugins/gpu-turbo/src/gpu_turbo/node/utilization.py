"""Rolling device load for placement. Only the scheduler advances the window."""
from collections import deque

WINDOW_S = 120
MAX_GAP_S = 45  # three normal idle intervals; don't bridge a probe outage


def _identity(raw, card):
    # A different set of tenants invalidates the previous load, even on the same UUID.
    procs = raw["procs"]
    return card["uuid"], frozenset((a["pid"], procs.get(str(a["pid"]), {}).get("start"))
                                   for a in card["apps"])


class LoadHistory:
    def __init__(self):
        self.windows = {}

    def observe(self, raw):
        now = raw["clock"]
        current = {}
        for card in raw["cards"]:
            card["util_avg_120s"] = None
            if not card["healthy"] or card["util"] is None or not card["uuid"]:
                continue
            key = _identity(raw, card)
            points = self.windows.get(key)
            if not points or not 0 < now - points[-1][0] <= MAX_GAP_S:
                points = deque()
            current[key] = points
            points.append((now, card["util"]))
            # Keep one boundary sample as evidence that the full interval was observed.
            cutoff = now - WINDOW_S
            while len(points) > 1 and points[1][0] <= cutoff:
                points.popleft()
            if points[0][0] <= cutoff:
                card["util_avg_120s"] = sum(u for t, u in points if t > cutoff) / (len(points) - 1)
        self.windows = current


def reuse_averages(raw, previous):
    """A fresh read-only probe can report a matching scheduler mean, never extend it."""
    if not 0 <= raw.get("clock", 0) - previous.get("clock", 0) <= MAX_GAP_S:
        return
    means = {_identity(previous, c): c["util_avg_120s"] for c in previous.get("cards", [])
             if c.get("util_avg_120s") is not None}
    for card in raw["cards"]:
        if card["healthy"] and means:
            card["util_avg_120s"] = means.get(_identity(raw, card))
