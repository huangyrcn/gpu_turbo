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


class StartupAdmission(unittest.TestCase):
    def warm(self, fixed=True, profile=None, seconds=30, **changes):
        from gpu_turbo.kernel.accounting import startup_checks
        sim = Simulator(policy=dict(gpu_cap=1, foreign_headroom_mib=4608,
                                    gpu_cap_share=dict(ours=1., others=1., steady_s=60, peak=True)),
                        external={0: [15000]})
        sim.submit(job("a", 2048, fixed_vram=fixed), duration=1000, curve=(0,))
        sim.step(0)
        sim.step(60)
        sim.now = 60 + seconds
        sim.jobs["a"].update(declared_vram_mib=2048, observed_cpus=0., observed_rss_mib=40,
                             gpus=[0], run="r")
        sim.jobs["a"].update(changes)
        sim.leases[0].update(started_at=60)
        sim.profiles["p/a"] = profile or {}
        cards = sim.snapshot()["gpus"]
        cards[0].pop("gpu_pending", None)  # no CUDA process, unlike simulator's zero-sized process
        startup_checks(cards, sim.jobs, sim.profiles, sim.now)
        sim.policy["gpu_share_state"] = watch_others(cards, sim.policy, sim.policy["gpu_share_state"], sim.now)
        return sim, cards

    def test_full_reservation_and_only_one_addition(self):
        for fixed, history in [(True, {}), (False, dict(peaks=[1800], startup_project="p"))]:
            sim, cards = self.warm(fixed, history)
            free = 24576 - 192 - 15000 - 5120 - 2048
            self.assertEqual(mark_capped(cards, sim.policy)[0]["sched_free_mib"], free)
            self.assertFalse(candidates(job("big", free+1), cards, {}, sim.policy, sim.now))
            snap = dict(sim.snapshot(), gpus=cards)
            result = schedule(dict(jobs=[sim.jobs["a"], job("b", 512), job("c", 512)],
                                   profiles=sim.profiles, last_grant_at={}), snap, sim.policy, sim.now)
            self.assertEqual([g["job"] for g in result["grants"]], ["b"])
            self.assertIn("(multiple)", result["queue"]["c"]["blocked_reason"])
            snap["mem"]["pause_reason"] = "memory pressure"
            result = schedule(dict(jobs=[job("d")], profiles={}, last_grant_at={}), snap, sim.policy, sim.now)
            self.assertIn("memory pressure", result["queue"]["d"]["blocked_reason"])

    def test_unverified_or_missing_usage_blocks(self):
        cases = [dict(seconds=29), dict(fixed=False), dict(fixed=False, profile=dict(peaks=[1200])),
                 dict(fixed=False, profile=dict(peaks=[2000], startup_project="p")),
                 dict(fixed=False, profile=dict(peaks=[1000], startup_project="q")),
                 dict(profile=dict(startup_failed=True)), dict(profile=dict(no_shrink=True)),
                 dict(profile=dict(peaks=[2050])), dict(observed_rss_mib=0), dict(state="orphaned"),
                 dict(kind="reserve"), dict(retry_gpu_uuid="GPU-1"), dict(declared_vram_mib=None),
                 dict(gpus=[0, 1]), dict(intent="cancelled")]
        for kwargs in cases:
            with self.subTest(**kwargs):
                sim, cards = self.warm(**kwargs)
                self.assertFalse(candidates(job("b"), cards, {}, sim.policy, sim.now))
                self.assertEqual(mark_capped(cards, sim.policy)[0]["sched_free_mib"], 0)

    def test_partial_sample_disappeared_process_and_growth(self):
        from gpu_turbo.kernel.accounting import startup_checks
        sim, cards = self.warm()
        for peak, pending, why in [(0, ["a"], "sampling"), (500, [], "disappeared")]:
            cards[0]["leases"][0]["peak_mib"] = peak
            cards[0]["gpu_pending"] = pending
            startup_checks(cards, sim.jobs, sim.profiles, sim.now)
            self.assertEqual(cards[0]["startup_checks"]["a"], why)
            self.assertFalse(candidates(job("b"), cards, {}, sim.policy, sim.now))
        sim, cards = self.warm()
        sim.policy["gpu_share_state"]["peaks"]["GPU-0"]["hold"] = sim.now + 1
        self.assertFalse(candidates(job("b"), cards, {}, sim.policy, sim.now))


class RollingPeak(unittest.TestCase):
    def setUp(self):
        self.sim = Simulator(policy=dict(gpu_cap=1, foreign_headroom_mib=4608,
                                         gpu_cap_share=dict(ours=1., others=1., steady_s=120, peak=True)),
                             external={0: [15000]})
        self.p = self.sim.policy
        self.card, = self.sim.snapshot()["gpus"]

    def sample(self, ts, used=15000, residual=0, pid=1, healthy=True):
        c = dict(self.card, used_mib=used, free_mib=24576 - 192 - used,
                 external_mib=used, external=[dict(pid=pid, used_mib=used-residual)], healthy=healthy)
        self.p["gpu_share_state"] = watch_others([c], self.p, self.p.get("gpu_share_state", {}), ts)
        return mark_capped([c], self.p)[0]

    def test_transient_mismatch_blocks_only_current_tick_and_charges_peak(self):
        self.sample(0)
        self.sample(80, 12000)
        self.assertEqual(self.sample(120, 16000, 1800)["sched_free_mib"], 0)
        c = self.sample(130, 12000)
        self.assertEqual(c["sched_free_mib"], 24576 - 192 - 16000 - 5120)
        self.assertTrue(candidates(job("small", 1260), [c], {}, self.p, 130))
        self.assertFalse(candidates(job("large", 3500), [c], {}, self.p, 130))
        self.assertEqual(self.sample(240, 12000)["sched_free_mib"], c["sched_free_mib"])
        self.assertEqual(self.sample(241, 12000)["sched_free_mib"], c["sched_free_mib"] + 4000)

    def test_accounting_timeout_fault_gap_and_clock(self):
        self.sample(0)
        self.sample(90)
        self.sample(115, residual=900)
        self.assertFalse(self.sample(151, residual=900)["sched_free_mib"])
        self.assertFalse(self.sample(152)["sched_free_mib"])
        self.assertGreater(self.sample(272)["sched_free_mib"], 0)
        self.assertFalse(self.sample(273, healthy=False)["healthy"])
        self.assertFalse(self.sample(274)["sched_free_mib"])
        self.assertFalse(self.sample(395)["sched_free_mib"])
        self.assertFalse(self.sample(300)["sched_free_mib"])

    def test_new_process_ramp_and_growth_hold(self):
        self.sample(0)
        self.assertFalse(self.sample(120, pid=2)["sched_free_mib"])
        self.assertFalse(self.sample(179, pid=2)["sched_free_mib"])
        self.assertGreater(self.sample(180, 15900, pid=2)["sched_free_mib"], 0)
        self.assertFalse(self.sample(181, 16500, pid=2)["sched_free_mib"])
        self.assertGreater(self.sample(211, 16500, pid=2)["sched_free_mib"], 0)

    def test_own_reservation_is_charged_once_and_new_grants_stagger(self):
        self.sim.external[120] = [12000]
        self.sim.step(0)
        self.sim.step(60)
        for name in "abc":
            self.sim.submit(job(name, 2000), duration=500, curve=(750,))
        self.sim.step(120)
        self.assertEqual(self.sim.started, ["a"])
        self.sim.step(121)
        self.assertEqual(self.sim.started, ["a", "b"])
        result = self.sim.step(122)
        self.assertIn("external peak 15000 MiB, 264 MiB free", result["queue"]["c"]["blocked_reason"])
        self.assertEqual(mark_capped(self.sim.snapshot()["gpus"], self.p)[0]["sched_free_mib"], 264)

    def processes(self, ts, readings, departed=(), extra=0):
        import json
        apps = [dict(pid=pid, start=start, used_mib=mib) for pid, start, mib in readings]
        used = sum(a["used_mib"] for a in apps) + extra
        c = dict(self.card, external=apps, used_mib=used, free_mib=24576-192-used,
                 external_mib=used, departed=[str(pid) for pid in departed])
        state = watch_others([c], self.p, self.p.get("gpu_share_state", {}), ts)
        self.p["gpu_share_state"] = json.loads(json.dumps(state))
        return mark_capped([c], self.p)[0]["sched_free_mib"]

    def test_independent_highs_exit_and_expiration(self):
        self.processes(0, [(1, '1', 11000), (2, '2', 4000)])
        self.processes(60, [(1, '1', 5000), (2, '2', 9500)])
        free = 24576 - 192 - 5120
        self.assertEqual(self.processes(120, [(1, '1', 5000), (2, '2', 4000)]), 0)
        self.assertEqual(self.processes(121, [(2, '2', 4000)], [1]), free - 9500)
        self.assertEqual(self.processes(181, [(2, '2', 4000)]), free - 4000)

    def test_missing_pid_needs_confirmation_and_reattachment_keeps_high(self):
        pair = [(1, None, 11000), (2, None, 4000)]
        self.processes(0, pair)
        self.processes(100, pair)
        full = 24576 - 192 - 5120 - 15000
        self.assertEqual(self.processes(120, pair[1:]), full)
        self.assertEqual(self.processes(121, [(1, None, 2000), pair[1]]), full)
        self.assertFalse(self.processes(122, pair[1:], extra=3000))
        self.assertEqual(self.processes(123, pair[1:]), full)
        self.assertEqual(self.processes(124, pair[1:]), full + 11000)

    def test_recycled_pid_restarts_brief_hold_and_not_window(self):
        self.processes(0, [(3, '100', 17000)])
        self.processes(110, [(3, None, 17000)])
        self.assertFalse(self.processes(120, [(3, '200', 5000)]))
        self.assertFalse(self.processes(179, [(3, '200', 5000)]))
        self.assertEqual(self.processes(180, [(3, '200', 5000)]), 24576-192-5120-5000)

    def test_upgrade_keeps_prior_window_and_fallback(self):
        old = dict(since=0, good=110, bad=False, hold=0, total=24576, baseline=15000,
                   history=[[110, 15000]], pids=[1, 2])
        self.p['gpu_share_state'] = dict(ts=110, window=120, peaks={'GPU-0': old})
        value = self.processes(120, [(1, '1', 8000), (2, '2', 4000)])
        self.assertEqual(value, 24576-192-5120-15000)
        self.assertEqual(self.processes(121, [(2, '2', 4000)], [1]), 24576-192-5120-4000)

    def test_external_high_does_not_offset_own_reservations(self):
        from gpu_turbo.kernel import parse_gpus, account_gpus
        raw = parse_gpus("GPU-0,1,12000", "0,GPU-0,card,24576,10000,14384,90", "GPU-0,1,10000", "")
        c, = account_gpus(raw, [], {"1": dict(start="123")}, {}, self.p)
        app, = c["external"]
        self.assertEqual((app["start"], app["used_mib"], app["high_mib"]), ("123", 10000, 12000))
        s = watch_others([c], self.p, {}, 0)
        self.assertEqual(s["peaks"]["GPU-0"]["peak_mib"], 12000)
