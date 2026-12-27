"""Exercise replacement by attrition, with no changes to running allocations."""
import copy
import unittest

from gpu_turbo.kernel import schedule
from .simulator import Simulator, job


def cluster(keep=1):
    # All ten cards start occupied by other users. Open the base five, then
    # a different card goes idle. The last GTB job on GPU 0 ends at t=720.
    policy = dict(gpu_cap=5, foreign_headroom_mib=4608,
                  gpu_cap_extra=dict(keep_empty=[keep] * 4, empty_s=0, cpu_max=1),
                  gpu_cap_share=dict(ours=1., others=1., steady_s=600, peak=True))
    sim = Simulator([24576] * 10, policy, ncores=128,
                    external={0: [4096] * 10, 630: [4096] * 9 + [0]})
    for t in range(0, 600, 30):
        sim.step(t)
    for i in range(5):
        sim.submit(job("old%d" % i, 3072, enqueued_at=600),
                   duration=120 if i == 0 else 9000, curve=(2400,))
    for t in (600, 615, 630):
        sim.step(t)
    return sim


def placement(sim):
    return {l["job"]: l["gpu_index"] for l in sim.leases}


class NaturalRotation(unittest.TestCase):
    def test_wait_for_last_resident_then_use_the_spare(self):
        sim = cluster()
        original = placement(sim)
        self.assertEqual(set(original.values()), set(range(5)))
        sim.submit(job("next"), duration=900)
        sim.step(660)
        self.assertEqual(placement(sim), dict(original, next=1))
        self.assertEqual(sim.policy["gpu_cap_state"]["cap"], 5)
        self.assertFalse(sim.drains)
        sim.submit(job("after"))
        sim.step(720)
        del original["old0"]
        self.assertEqual(placement(sim), dict(original, next=1, after=9))
        self.assertEqual(len(set(placement(sim).values())), 5)

    def test_vanished_spare_and_immediate_expansion(self):
        for empty, keep, expected in ((0, 1, 0), (2, 1, 8), (1, 0, 9)):
            with self.subTest(empty=empty, keep=keep):
                sim = cluster(keep)
                sim.external[660] = [4096] * (10 - empty) + [0] * empty
                sim.submit(job("next"))
                sim.step(660)
                self.assertEqual(placement(sim)["next"], expected)

    def test_only_legal_slot_is_never_withheld(self):
        sim = cluster()
        sim.external[660] = [4096] + [16000] * 8 + [0]
        sim.submit(job("next", 3072))
        sim.step(660)
        self.assertEqual(placement(sim)["next"], 0)

    def test_finish_less_crowded_card_first_and_break_ties_by_load(self):
        sim = cluster()
        snap = sim.snapshot()
        # The first two cards tie on tenant count. All others have more
        # resident jobs. GPU 1 has the lowest average utilization.
        for i, c in enumerate(snap["gpus"][:5]):
            if i >= 2:
                c["leases"].append(dict(c["leases"][0], job="extra%d" % i))
                c["util_avg_120s"] = 99
            else:
                c["util_avg_120s"] = 70 + i
        # GPU 0 is already busier than GPU 1 by the rolling mean, though its
        # instantaneous sample says otherwise. No change needed for one grant.
        snap["gpus"][0].update(util=0, util_avg_120s=80)
        state = dict(jobs=list(sim.jobs.values()) + [job("next")], profiles={}, last_grant_at={})
        plan = schedule(state, snap, sim.policy, 630, inspect_job="next")
        self.assertEqual([c["index"] for c in plan["grants"][0]["candidates"]], [1, 0, 2, 3, 4])
        # Once GPU 1 gets a job, defer 0 instead of giving it a second job.
        state["jobs"].append(job("other", enqueued_at=1))
        plan = schedule(state, snap, sim.policy, 630)
        self.assertEqual([g["leases"][0]["gpu_index"] for g in plan["grants"]], [1, 2])

    def test_fully_subscribed_round_keeps_normal_order(self):
        sim = cluster()
        for n in range(5):
            sim.submit(job("next%d" % n))
        plan = sim.step(660)
        self.assertEqual([g["leases"][0]["gpu_index"] for g in plan["grants"]], list(range(5)))
        self.assertFalse(plan["drains"])

    def test_protect_later_large_request(self):
        sim = cluster()
        # Card 0 has a tighter fit and is selected first. Only 1 has room
        # for the second request; it cannot take two new jobs in this pass.
        sim.leases[0]["reserved_mib"] = 10000
        sim.submit(job("first", 2048, enqueued_at=640))
        sim.submit(job("second", 11000, enqueued_at=645))
        sim.external[660] = [4096] * 2 + [16000] * 7 + [0]
        result = sim.step(660)
        self.assertEqual([g["job"] for g in result["grants"]], ["first", "second"])
        self.assertEqual((placement(sim)["first"], placement(sim)["second"]), (0, 1))

    def test_stale_ready_does_not_rotate_or_reserve(self):
        sim = cluster()
        snap = sim.snapshot()
        state = dict(jobs=list(sim.jobs.values()) + [job("next")], profiles={}, last_grant_at={})
        before = copy.deepcopy((state, snap, sim.policy))
        plan = schedule(state, snap, sim.policy, 630, inspect_job="next")
        self.assertEqual([c["index"] for c in plan["grants"][0]["candidates"]], [1, 2, 3, 4, 0])
        self.assertEqual(before, (state, snap, sim.policy))
        for changed in (dict(healthy=False), dict(external_mib=500), dict(drain_job="other")):
            with self.subTest(changed=changed):
                updated = copy.deepcopy(snap)
                updated["gpus"][-1].update(changed)
                plan = schedule(state, updated, sim.policy, 630)
                self.assertEqual(plan["grants"][0]["leases"][0]["gpu_index"], 0)
