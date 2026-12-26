import copy
import json
import sqlite3
import unittest
from unittest.mock import patch

from gpu_turbo.kernel import schedule, watch_others
from gpu_turbo.node import share_shadow as shadow, store
from tests.kernel.simulator import Simulator, job


class ShadowTests(unittest.TestCase):
    def sample(self, t=0, used=6000):
        sim = Simulator(policy=dict(gpu_cap=1, gpu_cap_share=dict(
            others=.6, ours=1., steady_s=60, shadow=True)), external={0: [used]})
        snap = sim.snapshot()
        p = sim.policy
        p["gpu_share_state"] = watch_others(snap["gpus"], p, {}, t - 60)
        p["gpu_share_state"]["ts"] = t
        return dict(snap, policy=p, boot_id="boot", jobs=[job("j", 8000)], ts=t, profiles={}, last_grant_at={})

    def test_prediction_size_rounding_and_neighbors(self):
        self.assertIsNone(shadow.predict([(1024, 20480)] * 19, 1024))
        self.assertEqual(shadow.predict([(1024, 2048)] * 20, 1024), 5120)
        near = [(5000, 12000)] * 18 + [(5000, 19000)] * 2
        self.assertEqual(shadow.predict([(12000, 21000)] * 40 + near, 5000), 7168)
        self.assertEqual(shadow.predict([(5000, 22000)] * 30 + near, 5000), 7168)

    def test_predictions_are_frozen_and_use_complete_windows_only(self):
        state = shadow.update(None, self.sample())
        self.assertIsNone(state["summary"]["margin_mib"]["0"])
        for i in range(1, 30):
            state = shadow.update(state, self.sample(i * 60, 21000 if i == 2 else 6000))
        self.assertEqual(state["history"], [])
        state = shadow.update(state, self.sample(1800))
        self.assertEqual(state["history"], [[6000, 21000]])
        self.assertEqual(state["counts"]["fixed5"], dict(checks=31, fits=30, seen=1, admitted=1, over=1))
        self.assertEqual(state["counts"]["dynamic"]["seen"], 0)
        state["history"] = [[6000, 20600]] * 20
        for i in range(31, 61):
            state = shadow.update(state, self.sample(i * 60))
        self.assertEqual(state["summary"]["margin_mib"]["0"], 14848)
        self.assertEqual(state["counts"]["dynamic"]["seen"], 0)
        for i in range(61, 91):
            state = shadow.update(state, self.sample(i * 60))
        self.assertEqual(state["counts"]["dynamic"]["seen"], 1)
        self.assertEqual(state["counts"]["dynamic"]["admitted"], 0)
        self.assertEqual(state["counts"]["paired5"]["seen"], 1)
        self.assertEqual(state["counts"]["paired5"]["admitted"], 1)
        self.assertEqual(state["counts"]["fixed5"]["admitted"], 3)

    def test_drop_gaps_mixed_or_missing_samples(self):
        for case in ("gap", "mixed", "missing", "unattributed", "clock"):
            state = shadow.update(None, self.sample())
            s = self.sample(dict(gap=120, clock=-1).get(case, 30))
            g = s["gpus"][0]
            if case == "mixed":
                g["leases"] = [dict(granted_at=1)]
            elif case == "missing":
                g["healthy"] = False
            elif case == "unattributed":
                g["external"] = []
            state = shadow.update(state, s)
            self.assertEqual(state["summary"]["discarded"], 1)
            self.assertEqual(state["history"], [])

    def test_observation_cannot_change_grants(self):
        s = self.sample()
        original = copy.deepcopy(s)
        with sqlite3.connect(":memory:") as db:
            db.executescript(store.SCHEMA)
            observer = shadow.Observer()
            observer.observe(db, s, [])
            self.assertEqual(s, original)
            self.assertNotIn('"j"', json.dumps(store.meta(db, shadow.KEY)))
            self.assertEqual(shadow.summary(db)["pending"], 1)
            del original["policy"]["gpu_cap_share"]["shadow"]
            self.assertEqual(schedule(s, s, s["policy"], 0), schedule(original, original, original["policy"], 0))
            observer.observe(db, original, [])
            self.assertIsNone(observer.state)
            db.execute("UPDATE meta SET value='broken' WHERE key=?", (shadow.KEY,))
            self.assertEqual(shadow.summary(db), {})
            db.commit()
            with patch.object(store, "put", side_effect=sqlite3.OperationalError("full")):
                observer.observe(db, s, [])
            self.assertFalse(db.in_transaction)

    def test_short_grant_invalidates_window_but_records_pregrant_checks(self):
        state = shadow.update(None, self.sample(), {"GPU-0"})
        self.assertFalse(state["windows"])
        self.assertEqual(state["counts"]["fixed5"]["checks"], 1)
        self.assertEqual(state["counts"]["unreadable"], 1)
        self.assertEqual(state["counts"]["fixed5"]["seen"], 0)
        self.assertFalse(state["history"])
