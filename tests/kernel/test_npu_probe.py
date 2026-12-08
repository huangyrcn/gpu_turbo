import unittest

from gpu_turbo.kernel import account_gpus, exit_state, parse_gpus, parse_npus, schedule
from gpu_turbo.kernel.probe import npu_empty
from .simulator import POLICY, job


A3_4DIE_MAP = """\
NPU ID                         Chip ID                        Chip Logic ID                  Chip Name
0                              0                              0                              Ascend910_9391
0                              1                              1                              Ascend910_9391
0                              2                              -                              Mcu
1                              0                              2                              Ascend910_9391
1                              1                              3                              Ascend910_9391
1                              2                              -                              Mcu
"""

A3_4DIE_INFO = """\
+------------------------------------------------------------------------------------------------+
| npu-smi 25.5.5                   Version: 25.5.5                                               |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip  Phy-ID              | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     Ascend910           | OK            | 320.4       42                0    / 0             |
| 0     0                   | 0000:01:00.0  | 25          0    / 0          3276 / 65536         |
+------------------------------------------------------------------------------------------------+
| 0     Ascend910           | OK            | -           41                0    / 0             |
| 1     1                   | 0000:02:00.0  | 0           0    / 0          3100 / 65536         |
+===========================+===============+====================================================+
| 1     Ascend910           | OK            | 318.0       43                0    / 0             |
| 0     2                   | 0000:41:00.0  | 80          0    / 0          40960/ 65536         |
+------------------------------------------------------------------------------------------------+
| 1     Ascend910           | OK            | -           42                0    / 0             |
| 1     3                   | 0000:42:00.0  | 0           0    / 0          0    / 65536         |
+===========================+===============+====================================================+
+---------------------------+---------------+----------------------------------------------------+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |
+===========================+===============+====================================================+
| 0       0                 | 1001          | python                   | 1000                    |
| 1       0                 | 2002          | vllm                     | 38000                   |
+===========================+===============+====================================================+
"""

A3_CONTAINER_MAP_5COL = """\
NPU ID                         Chip ID                        Chip Logic ID                  Chip Phy-ID                    Chip Name
7                              0                              0                              14                             Ascend910_9391
7                              1                              1                              15                             Ascend910_9391
7                              2                              -                              -                              Mcu
"""

# Real npu-smi 25.5.5 output format from a 2-die Ascend 910C A3 container on NPU 7.
A3_CONTAINER_INFO = """\
+------------------------------------------------------------------------------------------------+
| npu-smi 25.5.5                   Version: 25.5.5                                               |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip  Phy-ID              | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 7     Ascend910           | OK            | 638.1       58                0    / 0             |
| 0     14                  | 0000:0B:00.0  | 100         0    / 0          59864/ 65536         |
+------------------------------------------------------------------------------------------------+
| 7     Ascend910           | OK            | -           58                0    / 0             |
| 1     15                  | 0000:0A:00.0  | 100         0    / 0          51485/ 65536         |
+===========================+===============+====================================================+
+---------------------------+---------------+----------------------------------------------------+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |
+===========================+===============+====================================================+
| 7       0                 | 394643        | python                   | 56766                   |
| 7       1                 | 394644        | python                   | 48664                   |
+===========================+===============+====================================================+
"""

NPU_910B_MAP = """\
NPU ID                         Chip ID                        Chip Logic ID                  Chip Name
0                              0                              0                              Ascend 910B3
0                              1                              -                              Mcu
1                              0                              1                              Ascend 910B3
1                              1                              -                              Mcu
"""

NPU_910B_INFO_VGROUP = """\
+----------------------------------------------------------------------------------------------------+
| npu-smi 24.1.rc2                 Version: 24.1.rc2                                                 |
+---------------------------+---------------+--------------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)   |
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)           |
+===========================+===============+========================================================+
| 0     910B3               | OK            | 92.5        35                0    / 0                |
| 0                         | 0000:C1:00.0  | 0           1583 / 15035      3327 / 65536            |
+===========================+===============+========================================================+
| 1     910B3               | OK            | 91.2        34                0    / 0                |
| 0                         | 0000:81:00.0  | 45          1583 / 15035      32768/ 65536            |
+===========================+===============+========================================================+
+---------------------------+---------------+--------------------------------------------------------+
| NPU     Chip              | Process id    | Process name             | vgroup id  | Memory(MB)     |
+===========================+===============+========================================================+
| No running processes found in NPU 0                                                                |
+===========================+===============+========================================================+
| 1       0                 | 23456         | python3                  | -          | 29410          |
+===========================+===============+========================================================+
"""

HEADER_ONLY_MAP = """\
NPU ID                         Chip ID                        Chip Logic ID                  Chip Name
"""

HEADER_ONLY_INFO = """\
+------------------------------------------------------------------------------------------------+
| npu-smi 25.5.5                   Version: 25.5.5                                               |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip  Phy-ID              | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
"""


class NpuProbeTests(unittest.TestCase):
    def test_a3_four_dies_isomorphic_cards(self):
        cards = parse_npus(A3_4DIE_MAP, A3_4DIE_INFO, A3_4DIE_INFO)
        self.assertEqual(len(cards), 4)
        expected_keys = {"index", "uuid", "name", "total_mib", "used_mib", "free_mib", "util", "healthy", "drain_job", "apps"}
        for card in cards:
            self.assertEqual(set(card.keys()), expected_keys)
        self.assertEqual([(c["index"], c["uuid"], c["name"], c["healthy"]) for c in cards], [
            (0, "NPU-0-0-0", "Ascend910_9391", True),
            (1, "NPU-0-1-1", "Ascend910_9391", True),
            (2, "NPU-1-0-2", "Ascend910_9391", True),
            (3, "NPU-1-1-3", "Ascend910_9391", True),
        ])
        self.assertEqual([(c["total_mib"], c["used_mib"], c["free_mib"], c["util"]) for c in cards], [
            (65536, 3276, 62260, 25),
            (65536, 3100, 62436, 0),
            (65536, 40960, 24576, 80),
            (65536, 0, 65536, 0),
        ])
        self.assertEqual(cards[0]["apps"], [{"pid": 1001, "used_mib": 1000, "util": None}])
        self.assertEqual(cards[1]["apps"], [])
        self.assertEqual(cards[2]["apps"], [{"pid": 2002, "used_mib": 38000, "util": None}])
        self.assertEqual(cards[3]["apps"], [])

    def test_a3_container_five_col_map_and_real_npu_smi_25_5(self):
        cards = parse_npus(A3_CONTAINER_MAP_5COL, A3_CONTAINER_INFO, A3_CONTAINER_INFO)
        self.assertEqual(len(cards), 2)
        self.assertEqual([(c["index"], c["uuid"], c["name"], c["total_mib"], c["used_mib"], c["free_mib"], c["util"], c["healthy"])
                          for c in cards], [
            (0, "NPU-7-0-0", "Ascend910_9391", 65536, 59864, 5672, 100, True),
            (1, "NPU-7-1-1", "Ascend910_9391", 65536, 51485, 14051, 100, True),
        ])
        self.assertEqual(cards[0]["apps"], [{"pid": 394643, "used_mib": 56766, "util": None}])
        self.assertEqual(cards[1]["apps"], [{"pid": 394644, "used_mib": 48664, "util": None}])

    def test_910b_single_die_hbm_and_vgroup_table(self):
        cards = parse_npus(NPU_910B_MAP, NPU_910B_INFO_VGROUP, NPU_910B_INFO_VGROUP)
        self.assertEqual([(c["index"], c["uuid"], c["name"], c["total_mib"], c["used_mib"], c["free_mib"], c["util"], c["healthy"])
                          for c in cards], [
            (0, "NPU-0-0-0", "Ascend 910B3", 65536, 3327, 62209, 0, True),
            (1, "NPU-1-0-1", "Ascend 910B3", 65536, 32768, 32768, 45, True),
        ])
        self.assertEqual(cards[0]["apps"], [])
        self.assertEqual(cards[1]["apps"], [{"pid": 23456, "used_mib": 29410, "util": None}])

    def test_310p_ddr_fallback_and_separate_npu_chip_process_columns(self):
        info_m = "NPU ID   Chip ID   Chip Logic ID   Chip Name\n0   0   0   Ascend310P3\n"
        info = """\
+------------------------------------------------------------------------------------------------+
| npu-smi 23.0.rc3                 Version: 23.0.rc3                                             |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     310P3               | OK            | 25.1        40                0    / 0             |
| 0                         | 0000:05:00.0  | 12          1024 / 21527      0    / 0             |
+===========================+===============+====================================================+
+---------------------------+---------------+----------------------------------------------------+
| NPU | Chip | Process id | Process name | vgroup id | Memory(MB) |
+===========================+===============+====================================================+
| 0   | 0    | 5555       | infer        | 0         | 512        |
+===========================+===============+====================================================+
"""
        card, = parse_npus(info_m, info, info)
        self.assertEqual((card["total_mib"], card["used_mib"], card["free_mib"], card["util"], card["healthy"]),
                         (21527, 1024, 20503, 12, True))
        self.assertEqual(card["apps"], [{"pid": 5555, "used_mib": 512, "util": None}])

    def test_two_sample_process_bracket_and_accounting_schedule(self):
        info1 = A3_4DIE_INFO.replace(
            "| 0       0                 | 1001          | python                   | 1000                    |",
            "| 0       0                 | 7             | python                   | 1000                    |\n"
            "| 0       0                 | 8             | python                   | 100                     |\n"
            "| 0       0                 | 9             | python                   | 50                      |",
        )
        info2 = A3_4DIE_INFO.replace("3276 / 65536", "1450 / 65536").replace(
            "| 0       0                 | 1001          | python                   | 1000                    |",
            "| 0       0                 | 7             | python                   | 1300                    |\n"
            "| 0       0                 | 8             | python                   | 90                      |\n"
            "| 0       0                 | 10            | python                   | 400                     |",
        )
        cards = parse_npus(A3_4DIE_MAP, info1, info2)
        self.assertEqual(cards[0]["used_mib"], 1450)
        self.assertEqual(cards[0]["free_mib"], 65536 - 1450)
        self.assertEqual(cards[0]["apps"], [
            {"pid": 7, "used_mib": 1000, "util": None},
            {"pid": 8, "used_mib": 90, "util": None},
            {"pid": 9, "used_mib": 0, "util": None},
            {"pid": 10, "used_mib": 0, "util": None},
        ])
        lease = dict(job="mine", project="p", gpu_uuid="NPU-0-0-0", gpu_index=0,
                     exclusive=False, reserved_mib=2000, observed_mib=200, peak_mib=200)
        pol = dict(POLICY, clean_threshold_mib=512, gpus_allowed=[0, 1, 2, 3])
        accounted = account_gpus(cards, [lease],
                                 {"7": {"nonce": "active"}, "8": {"nonce": "stale", "user": "other"}},
                                 {"active": "mine"}, pol)
        self.assertEqual(accounted[0]["class"], "own")
        self.assertEqual(accounted[0]["leases"][0]["observed_mib"], 1000)
        self.assertIsNone(accounted[0]["leases"][0]["util"])
        # residual = 1450 - (1000 + 90) = 360; external_mib = 360 + 90 = 450
        self.assertEqual(accounted[0]["external_mib"], 450)
        self.assertEqual([(x["pid"], x["used_mib"]) for x in accounted[0]["external"]], [(8, 90), (9, 0), (10, 0)])
        # Die 3 is clean (0 used); schedule a 1-die job onto die 3.
        snap = dict(gpus=accounted, cpu=dict(ncores=16, free=16), mem=dict(free_mib=65536))
        result = schedule(dict(jobs=[job("train", 16000)], profiles={}, last_grant_at={}), snap, pol, 10)
        self.assertEqual(len(result["grants"]), 1)
        self.assertEqual(result["grants"][0]["leases"][0]["gpu_index"], 3)
        self.assertEqual(result["grants"][0]["leases"][0]["gpu_uuid"], "NPU-1-1-3")

    def test_unhealthy_missing_and_corrupted_dies(self):
        baseline = parse_npus(A3_4DIE_MAP, A3_4DIE_INFO, A3_4DIE_INFO)
        baseline[1]["drain_job"] = "j-big"

        # 1. Health != OK on die (0, 1) leaves other dies healthy.
        warn_info = A3_4DIE_INFO.replace("| 0     Ascend910           | OK            | -",
                                         "| 0     Ascend910           | Warning       | -")
        cards = parse_npus(A3_4DIE_MAP, warn_info, warn_info, previous=baseline)
        self.assertEqual([c["healthy"] for c in cards], [True, False, True, True])
        self.assertEqual(cards[1]["drain_job"], "j-big")

        # 2. HBM NA / NA on die (0, 1) marks it unhealthy and falls back to previous total_mib.
        na_hbm = A3_4DIE_INFO.replace("3100 / 65536", "NA / NA")
        cards = parse_npus(A3_4DIE_MAP, na_hbm, na_hbm, previous=baseline)
        self.assertEqual([c["healthy"] for c in cards], [True, False, True, True])
        self.assertEqual(cards[1]["total_mib"], 65536)
        self.assertIsNone(cards[1]["free_mib"])

        # 3. Trailing NA after Memory-Usage (missing HBM column) marks die unhealthy.
        trailing_na = NPU_910B_INFO_VGROUP.replace("3327 / 65536", "NA          ")
        cards_b = parse_npus(NPU_910B_MAP, trailing_na, trailing_na)
        self.assertEqual([c["healthy"] for c in cards_b], [False, True])

        # 4. AICore = NA on die (0, 1) marks it unhealthy.
        na_util = A3_4DIE_INFO.replace("| 1     1                   | 0000:02:00.0  | 0",
                                       "| 1     1                   | 0000:02:00.0  | NA")
        cards = parse_npus(A3_4DIE_MAP, na_util, na_util, previous=baseline)
        self.assertEqual([c["healthy"] for c in cards], [True, False, True, True])
        self.assertIsNone(cards[1]["util"])

        # 5. Corrupted process row for die (1, 0) marks ONLY die (1, 0) unhealthy.
        bad_proc = A3_4DIE_INFO.replace("| 1       0                 | 2002          | vllm                     | 38000                   |",
                                        "| 1       0                 | 2002          | vllm                     | \ufffd                   |")
        cards = parse_npus(A3_4DIE_MAP, bad_proc, A3_4DIE_INFO, previous=baseline)
        self.assertEqual([c["healthy"] for c in cards], [True, True, False, True])

        # 5b. Unattributable corrupted process row fails closed on ALL dies.
        unattr_proc = A3_4DIE_INFO.replace("| 1       0                 | 2002          | vllm                     | 38000                   |",
                                           "| bad     chip              | 2002          | vllm                     | 38000                   |")
        cards = parse_npus(A3_4DIE_MAP, unattr_proc, A3_4DIE_INFO, previous=baseline)
        self.assertEqual([c["healthy"] for c in cards], [False, False, False, False])

        # 5c. Impossible HBM reading (used > total) marks die unhealthy.
        over_hbm = A3_4DIE_INFO.replace("3100 / 65536", "70000 / 65536")
        cards = parse_npus(A3_4DIE_MAP, over_hbm, over_hbm, previous=baseline)
        self.assertEqual([c["healthy"] for c in cards], [True, False, True, True])
        self.assertEqual(cards[1]["total_mib"], 65536)
        self.assertIsNone(cards[1]["used_mib"])

        # 6. Die (1, 1) disappears from both info -m and info -> recovered from previous as unhealthy.
        trimmed_map = "\n".join(line for line in A3_4DIE_MAP.splitlines() if not line.startswith("1                              1"))
        cards = parse_npus(trimmed_map, A3_4DIE_INFO, A3_4DIE_INFO, previous=baseline)
        self.assertEqual([c["healthy"] for c in cards], [True, True, True, False])
        self.assertEqual((cards[3]["uuid"], cards[3]["total_mib"], cards[3]["free_mib"]), ("NPU-1-1-3", 65536, None))

        # 7. Probe failure (None) preserves all previous cards as unhealthy, while CPU jobs still schedule.
        for args in [(None, A3_4DIE_INFO, A3_4DIE_INFO), (A3_4DIE_MAP, None, A3_4DIE_INFO),
                     (A3_4DIE_MAP, A3_4DIE_INFO, None), (None, None, None)]:
            failed = parse_npus(*args, previous=baseline)
            self.assertEqual([c["healthy"] for c in failed], [False, False, False, False])
            self.assertEqual([c["uuid"] for c in failed], ["NPU-0-0-0", "NPU-0-1-1", "NPU-1-0-2", "NPU-1-1-3"])
        acc = account_gpus(parse_npus(None, None, None, previous=baseline), [], {}, {}, POLICY)
        snap = dict(gpus=acc, cpu=dict(ncores=8, free=8), mem=dict(free_mib=8192))
        res = schedule(dict(jobs=[job("npu"), job("cpu", gpus=(0, 0))], profiles={}, last_grant_at={}), snap, POLICY, 0)
        self.assertEqual([g["job"] for g in res["grants"]], ["cpu"])
        self.assertIn("npu", res["queue"])

    def test_duplicate_logic_id_fails_closed(self):
        dup_map = """\
NPU ID   Chip ID   Chip Logic ID   Chip Name
0        0         0               Ascend910_9391
0        1         0               Ascend910_9391
"""
        cards = parse_npus(dup_map, A3_4DIE_INFO, A3_4DIE_INFO)
        self.assertEqual(len(cards), 1)
        self.assertFalse(cards[0]["healthy"])

    def test_fallback_uuid_and_uuid_validation(self):
        # Unavailable NPU ID / Chip ID falls back to NPU-<logic_id>.
        fallback_map = "NPU ID   Chip ID   Chip Logic ID   Chip Name\n-        -         0               Ascend910B3\n"
        cards = parse_npus(fallback_map, NPU_910B_INFO_VGROUP, NPU_910B_INFO_VGROUP)
        self.assertEqual(len(cards), 1)
        self.assertEqual((cards[0]["index"], cards[0]["uuid"], cards[0]["healthy"]), (0, "NPU-0", True))

        # Shared UUID validation in parse_gpus accepts NPU-... and rejects malformed IDs.
        good = parse_gpus("", "0, NPU-0-0-0, Ascend910_9391, 65536, 0, 65536, 0", "", "")
        self.assertTrue(good[0]["healthy"])
        bad = parse_gpus("", "0, NPU-\ufffd, Ascend910_9391, 65536, 0, 65536, 0", "", "")
        self.assertFalse(bad[0]["healthy"])
        bad_empty = parse_gpus("", "0, NPU-, Ascend910_9391, 65536, 0, 65536, 0", "", "")
        self.assertFalse(bad_empty[0]["healthy"])

    def test_a3_sixteen_dies_numeric_sort_and_single_col_npu_proc_table(self):
        map_lines = ["NPU ID   Chip ID   Chip Logic ID   Chip Name"]
        info_lines = [
            "+------------------------------------------------------------------------------------------------+",
            "| npu-smi 25.5.5                   Version: 25.5.5                                               |",
            "+---------------------------+---------------+----------------------------------------------------+",
            "| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|",
            "| Chip  Phy-ID              | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |",
            "+===========================+===============+====================================================+",
        ]
        for npu_id in range(8):
            for chip_id in range(2):
                logic_id = npu_id * 2 + chip_id
                map_lines.append("%d   %d   %d   Ascend910_9391" % (npu_id, chip_id, logic_id))
                info_lines.append("| %d     Ascend910           | OK            | 310.0       45                0    / 0             |" % npu_id)
                info_lines.append("| %d     %d                  | 0000:0%d:00.0  | %d          0    / 0          1024 / 65536         |" % (
                    chip_id, logic_id, npu_id, logic_id))
                info_lines.append("+------------------------------------------------------------------------------------------------+")
            map_lines.append("%d   2   -   Mcu" % npu_id)
        info_lines.extend([
            "| NPU                       | Process id    | Process name             | Process memory(MB)      |",
            "+===========================+===============+====================================================+",
            "| 5                         | 8888          | python3                  | 4096                    |",
            "+===========================+===============+====================================================+",
        ])
        cards = parse_npus("\n".join(map_lines), "\n".join(info_lines), "\n".join(info_lines))
        self.assertEqual([c["index"] for c in cards], list(range(16)))
        self.assertEqual(cards[10]["uuid"], "NPU-5-0-10")
        self.assertEqual(cards[10]["apps"], [{"pid": 8888, "used_mib": 4096, "util": None}])
        self.assertEqual(cards[15]["uuid"], "NPU-7-1-15")
        self.assertTrue(all(c["healthy"] for c in cards))

    def test_npu_empty_and_ascend_oom(self):
        self.assertTrue(npu_empty("", "", ""))
        self.assertTrue(npu_empty(HEADER_ONLY_MAP, HEADER_ONLY_INFO, HEADER_ONLY_INFO))
        self.assertFalse(npu_empty(None, "", ""))
        self.assertFalse(npu_empty("dcmi error", "dcmi error", "dcmi error"))
        self.assertFalse(npu_empty(A3_4DIE_MAP, A3_4DIE_INFO, A3_4DIE_INFO))
        for tail in ["RuntimeError: NPU out of memory. Tried to allocate 2.00 GiB",
                     "torch.npu.OutOfMemoryError: NPU OOM", "ACL_ERROR_RT_MEMORY_ALLOCATION"]:
            self.assertEqual(exit_state(1, tail), "oom")
            self.assertEqual(exit_state(0, tail), "succeeded")
        self.assertEqual(exit_state(1, "OOM killer"), "failed")


if __name__ == "__main__":
    unittest.main()
