import unittest

from gpu_turbo.kernel import candidates, mark_capped, schedule, watch_others
from .simulator import job, Simulator


class SharedAdmission(unittest.TestCase):
    def capped(self, external, others=.6):
        return Simulator(policy=dict(gpu_cap=1, gpu_cap_share=dict(ours=1., others=others, steady_s=60)),
                         external=external)

    def test_late_arrival_and_changing_external_load(self):
        sim = self.capped({0: [0], 10: [4096], 50: [7000], 115: [15500], 220: [11000]})
        sim.submit(job("first"), duration=9000)
        sim.step(0)
        sim.submit(job("second"), duration=9000)
        for t in (10, 50, 109):
            self.assertIn("memory of others changed", sim.step(t)["queue"]["second"]["blocked_reason"])
            self.assertEqual(mark_capped(sim.snapshot()["gpus"], sim.policy)[0]["sched_free_mib"], 0)
        sim.step(110)
        sim.submit(job("third"), duration=9000)
        for t in (115, 180):
            self.assertIn("over 60%", sim.step(t)["queue"]["third"]["blocked_reason"])
            self.assertEqual(sim.started, ["first", "second"])
        sim.step(220)
        sim.step(279)
        self.assertEqual(len(sim.started), 2)
        sim.step(280)
        self.assertEqual(sim.started, ["first", "second", "third"])

    def test_one_at_a_time_until_real_usage_is_visible(self):
        for sim in (self.capped({0: [4000]}), Simulator(external={0: [4000]})):
            sim.submit(job("a"), duration=500, curve=(0, 0, 500))
            sim.submit(job("b"), duration=500)
            sim.submit(job("c"), duration=500)
            sim.step(0)
            start = 60 if sim.policy.get("gpu_cap_share") else 0
            if start:
                sim.step(start)
            self.assertEqual(sim.started, ["a"])
            result = sim.step(start + 1)
            self.assertIn("waiting for GPU memory sample", result["queue"]["b"]["blocked_reason"])
            self.assertEqual(mark_capped(sim.snapshot()["gpus"], sim.policy)[0]["sched_free_mib"], 0)
            sim.step(start + 2)
            self.assertEqual(sim.started, ["a", "b"])
            sim.step(start + 3)
            self.assertEqual(sim.started, ["a", "b", "c"])

    def test_internal_jobs_keep_parallel_start_and_external_cards_do_not_expand_ranges(self):
        sim = Simulator([24576, 24576], external={0: [3000, 0]})
        sim.submit(job("a", gpus=(1, 2), light=True))
        grant, = sim.step(0)["grants"]
        self.assertEqual([l["gpu_index"] for l in grant["leases"]], [0])
        sim = Simulator()
        for name in "abc":
            sim.submit(job(name))
        self.assertEqual(len(sim.step(0)["grants"]), 3)

    def test_unattributed_memory_and_bad_samples_do_not_accrue_steady_time(self):
        sim = self.capped({0: [6000]})
        card, = sim.snapshot()["gpus"]
        state = watch_others([card], sim.policy, {}, 0)
        for bad in [dict(card, external=[]), dict(card, healthy=False)]:
            next_state = watch_others([bad], sim.policy, state, 70)
            self.assertFalse(next_state["steady"])
            self.assertEqual(watch_others([card], sim.policy, next_state, 71)["steady"]["GPU-0"][1], 71)
        sim.policy["gpu_share_state"] = watch_others([card], sim.policy, state, 70)
        self.assertFalse(candidates(job("a"), [dict(card, external=[])], {}, sim.policy, 71))
        self.assertEqual(watch_others([card], sim.policy, state, -3)["steady"]["GPU-0"][1], -3)

    def test_unattributed_card_does_not_hold_host_resources_for_an_impossible_drain(self):
        sim = Simulator([24576, 16384], external={0: [5000, 0]}, mem=65000, ncores=16)
        snap = sim.snapshot()
        snap["gpus"][0]["external"] = []
        jobs = [job("a", 16000, cpus=8, mem_mib=30000, starving=True, skipped_since=1),
                job("b", 1000, cpus=9, mem_mib=32000)]
        result = schedule(dict(jobs=jobs, profiles={}, last_grant_at={}), snap, sim.policy, 999)
        self.assertFalse(result["drains"])
        self.assertEqual([g["job"] for g in result["grants"]], ["b"])

    def test_five_gib_is_the_total_once_per_card(self):
        sim = self.capped({0: [16000]}, others=1.)
        sim.policy["foreign_headroom_mib"] = 4608
        sim.step(0)
        sim.submit(job("a", vram=2048), duration=100, curve=(1024,))
        sim.step(60)
        sim.step(61)
        card, = mark_capped(sim.snapshot()["gpus"], sim.policy)
        free = 24576 - 192 - 16000 - 5120 - 2048
        self.assertEqual(card["sched_free_mib"], free)
        self.assertTrue(candidates(job("b", free), [card], {}, sim.policy, 61))
        self.assertFalse(candidates(job("c", free + 1), [card], {}, sim.policy, 61))
