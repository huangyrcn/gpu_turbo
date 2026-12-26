import copy
import unittest

from gpu_turbo.kernel import candidates, schedule
from gpu_turbo.node.utilization import LoadHistory, reuse_averages
from tests.kernel.simulator import Simulator, job


def sample(t, util=100, uuid="GPU-1", pids=(7,), start="99", healthy=True):
    return dict(clock=t, cards=[dict(uuid=uuid, healthy=healthy, util=util,
                                     apps=[dict(pid=i) for i in pids])],
                procs={str(i): dict(start=start) for i in pids})


class LoadTests(unittest.TestCase):
    def setUp(self):
        self.history = LoadHistory()

    def observe(self, *args, **kwargs):
        raw = sample(*args, **kwargs)
        self.history.observe(raw)
        return raw["cards"][0]["util_avg_120s"]

    def test_full_interval_left_edge_and_zero(self):
        for t in (0, 20, 40, 60, 80, 100):
            self.assertIsNone(self.observe(t, 100 if t == 0 else 0))
        self.assertEqual(self.observe(120, 0), 0)
        self.assertEqual(self.observe(140, 60), 10)
        for t in range(160, 1200, 20):
            self.observe(t)
        self.assertEqual(len(next(iter(self.history.windows.values()))), 7)

    def test_missing_bad_or_changed_samples_invalidate_history(self):
        for changed in (dict(uuid="GPU-2"), dict(pids=(8,)), dict(start="100"),
                        dict(healthy=False), dict(util=None), dict(pids=())):
            self.setUp()
            for t in range(0, 121, 30):
                value = self.observe(t)
            self.assertEqual(value, 100)
            self.assertIsNone(self.observe(130, **changed))
            self.assertIsNone(self.observe(140))
        self.history.observe(dict(clock=160, cards=[]))
        self.assertEqual(self.history.windows, {})

    def test_long_gap_backwards_clock_and_process_order(self):
        for t in range(0, 120, 20):
            self.observe(t, pids=(1, 2))
        self.assertEqual(self.observe(120, pids=(2, 1)), 100)
        self.assertIsNone(self.observe(180, pids=(1, 2)))
        for t in range(210, 301, 30):
            value = self.observe(t, pids=(1, 2))
        self.assertEqual(value, 100)
        self.assertIsNone(self.observe(280, pids=(1, 2)))

    def test_status_reuses_only_matching_means_and_preserves_instant_util(self):
        for t in range(0, 121, 15):
            prev = sample(t, 0)
            self.history.observe(prev)
        saved = copy.deepcopy(prev)
        for probe, expected in [(sample(128), 0), (sample(128, pids=(9,)), None),
                                (sample(200), None), (sample(128, healthy=False), None)]:
            reuse_averages(probe, prev)
            self.assertEqual(probe["cards"][0].get("util_avg_120s"), expected)
            self.assertEqual(probe["cards"][0]["util"], 100)
        self.assertEqual(prev, saved)

    def test_external_placement_uses_history_after_warmup(self):
        sim = Simulator([8192, 8192], external={0: [2048, 3072]})
        sim.submit(job("one"))
        status = sim.snapshot()
        a, b = status["gpus"]
        a.update(util=0, util_avg_120s=None)
        b.update(util=90)
        state = dict(jobs=list(sim.jobs.values()), profiles={}, last_grant_at={})

        def pick():
            plan = schedule(state, status, sim.policy, 0)
            return plan["grants"][0]["leases"][0]["gpu_index"]

        self.assertEqual(pick(), 0)
        a.update(util_avg_120s=90)
        b.update(util_avg_120s=0)
        self.assertEqual(pick(), 1)
        b.update(util_avg_120s=90)  # tied mean: best fit
        self.assertEqual(pick(), 1)
        sim.jobs["one"]["res"]["vram_mib"] = 3000
        self.assertEqual(pick(), 0)  # smaller card cannot fit

    def test_own_before_external_and_clean_order_independent_of_average(self):
        sim = Simulator([8192] * 4, external={0: [0, 0, 0, 1024]})
        sim.submit(job("first"))
        sim.submit(job("second"))
        sim.step(0)
        gpus = sim.snapshot()["gpus"]
        self.assertEqual([g["class"] for g in gpus], ["own", "own", "clean", "ext"])
        for card, value in zip(gpus, [70, 40, 99, 0]):
            card["util_avg_120s"] = value
        def order(**kwargs):
            return [c["index"] for c in candidates(job("next", **kwargs), gpus, {}, sim.policy, 1)]
        self.assertEqual(order(), [2, 1, 0, 3])
        self.assertEqual(order(light=True), [1, 0, 3, 2])
        self.assertEqual(order(exclusive=True), [2])
        self.assertEqual(order(gpus=(2, 2)), [2, 1, 0])
