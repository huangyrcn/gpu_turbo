import copy
import random
import unittest
from collections import Counter

from gpu_turbo.kernel import schedule
from .simulator import Simulator, job


def burst(n, **options):
    return [job("a%02d" % i, 1400, **options) for i in range(n)]


def snapshot(n, **options):
    sim = Simulator([24576] * n, ncores=128, **options)
    snap = sim.snapshot()
    for card in snap["gpus"]:
        card["name"] = "same-model"
    return snap, sim.policy


def plan(snap, policy, jobs, distinct=False):
    if distinct:
        snap = dict(snap, gpus=[dict(c, name=c["uuid"]) for c in snap["gpus"]])
    return schedule(dict(jobs=jobs, profiles={}, last_grant_at={}), snap, policy, 900)


def counts(result):
    return Counter(l["gpu_index"] for g in result["grants"] if g["job"].startswith("a")
                   for l in g["leases"])


class BatchBalance(unittest.TestCase):
    def test_only_change_device_fields_of_additional_grants(self):
        snap, policy = snapshot(4)
        specs = burst(25)
        before = copy.deepcopy((snap, specs))
        result = plan(snap, policy, specs)
        self.assertEqual(counts(result), {0: 7, 1: 6, 2: 6, 3: 6})
        self.assertEqual([g["leases"][0]["gpu_index"] for g in result["grants"][:4]], list(range(4)))
        self.assertEqual(before, (snap, specs))
        self.assertEqual(plan(snap, policy, specs), result)
        original = plan(snap, policy, specs, distinct=True)
        self.assertEqual(counts(original), {0: 17, 1: 6, 2: 1, 3: 1})
        for old, new in zip(original["grants"], result["grants"]):
            lease = new["leases"][0]
            self.assertEqual(lease["gpu_uuid"], "GPU-%d" % lease["gpu_index"])
            old["leases"][0].update(gpu_index=lease["gpu_index"], gpu_uuid=lease["gpu_uuid"])
        self.assertEqual(original, result)

    def test_large_job_keeps_its_place(self):
        snap, policy = snapshot(4)
        specs = burst(25) + [job("z", 20480)]
        result = plan(snap, policy, specs)
        self.assertEqual([g["job"] for g in result["grants"]], [s["id"] for s in specs])
        self.assertEqual(counts(result), {0: 8, 1: 8, 2: 2, 3: 7})
        self.assertEqual(result["grants"][-1], plan(snap, policy, specs, distinct=True)["grants"][-1])

    def test_nonmatching_or_protected_jobs_stay_put(self):
        snap, policy = snapshot(2)
        for change in (dict(project="q"), dict(session="other"), dict(group="other"), dict(arrived_at=100),
                       dict(fixed_vram=True), dict(mem_mib=1024), dict(kind="reserve"), dict(light=True),
                       dict(starving=True), dict(prev="old"), dict(retry_gpu_uuid="GPU-0"), dict(gpus=(1, 2))):
            with self.subTest(change=change):
                jobs = burst(9)
                jobs[1] = job("a01", 1400, **change)
                self.assertEqual(plan(snap, policy, jobs), plan(snap, policy, jobs, distinct=True))
        # Keep explicit packing for a waiting whole-card job, even if it can't start this round.
        specs = burst(25) + [job("z", gpus=(3, 3), exclusive=True)]
        self.assertEqual(counts(plan(snap, policy, specs)), {0: 17, 1: 8})

    def test_capacity_caps_and_drains(self):
        snap, policy = snapshot(4, policy=dict(gpu_cap=2))
        # The second GPU can hold just two small jobs. Never use a third to spread load.
        snap["gpus"][1].update(free_mib=2800 + policy["vram_margin_mib"])
        self.assertEqual(counts(plan(snap, policy, burst(10))), {0: 8, 1: 2})
        snap, policy = snapshot(2)
        specs = burst(7) + [job("z", 23000, skipped_since=1)]
        result = plan(snap, policy, specs)
        self.assertEqual(result["drains"], {"GPU-1": "z"})
        self.assertEqual(counts(result), {0: 6, 1: 1})
        snap["gpus"][1]["total_mib"] += 1024
        self.assertEqual(counts(plan(snap, policy, burst(7))), {0: 6, 1: 1})

    def test_resident_and_external_cards_do_not_receive_moves(self):
        sim = Simulator([24576] * 4, ncores=128, external={0: [0, 0, 0, 4096]})
        sim.submit(job("old", 2048))
        sim.step(0)
        snap = sim.snapshot()
        for card in snap["gpus"]:
            card["name"] = "same-model"
        result = plan(snap, sim.policy, burst(12))
        self.assertEqual(counts(result), {1: 6, 2: 6})

    def test_seeded_unbalanced_capacities_keep_the_grant_set(self):
        rng = random.Random(73)
        for _ in range(60):
            n = rng.randint(2, 6)
            snap, policy = snapshot(n)
            for card in snap["gpus"]:
                card["free_mib"] -= rng.randrange(16000)
            jobs = burst(rng.randint(6, 30)) + [job("z", rng.randint(10000, 22500))]
            baseline = plan(snap, policy, jobs, distinct=True)
            result = plan(snap, policy, jobs)
            self.assertEqual([g["job"] for g in result["grants"]], [g["job"] for g in baseline["grants"]])
            self.assertEqual(result["queue"], baseline["queue"])
            self.assertEqual(counts(baseline).keys(), counts(result).keys())
            self.assertLessEqual(max(counts(result).values()), max(counts(baseline).values()))
            free = [card["free_mib"] - policy["vram_margin_mib"] for card in snap["gpus"]]
            for grant in result["grants"]:
                lease, = grant["leases"]
                free[lease["gpu_index"]] -= lease["reserved_mib"]
            self.assertGreaterEqual(min(free), 0)
