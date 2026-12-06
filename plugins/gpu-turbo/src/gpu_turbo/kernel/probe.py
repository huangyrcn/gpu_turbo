import csv
import re


def _fields(line):
    try:
        return [s.strip() for s in next(csv.reader([line], skipinitialspace=True, strict=True))]
    except csv.Error:
        # 损坏的 CSV 仍可能保有卡号或 UUID。
        return [s.strip() for s in line.split(",", 2)[:2]]


def _number(text):
    return int(text) if text.isascii() and text.isdecimal() else None


def _apps(text):
    samples, bad = {}, set()
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = _fields(line)
        uuid = fields[0]
        if len(fields) != 3:
            bad.add(uuid)
            continue
        pid, used = map(_number, fields[1:])
        if pid is None or used is None:
            bad.add(uuid)
            continue
        samples[uuid, pid] = used
    return samples, bad


def _pmon(text):
    values = {}
    for line in (text or "").splitlines():
        fields = line.split()
        if len(fields) >= 4:
            index, pid = map(_number, fields[:2])
            if index is not None and pid is not None:
                values[index, pid] = _number(fields[3])
    return values


def parse_gpus(apps1, gpu, apps2, pmon, previous=()):
    first, bad_first = _apps(apps1 or "")
    second, bad_second = _apps(apps2 or "")
    bad = bad_first | bad_second
    utils = _pmon(pmon)
    by_index = {g["index"]: g for g in previous}
    by_uuid = {g["uuid"]: g for g in previous}
    cards = {}
    for line in (gpu or "").splitlines():
        if not line.strip():
            continue
        fields = _fields(line)
        uuid = fields[1] if len(fields) > 1 else None
        index = _number(fields[0])
        valid_index = index is not None
        if not valid_index:
            if uuid not in by_uuid:
                continue
            index = by_uuid[uuid]["index"]
        valid_uuid = uuid is not None and re.fullmatch(r"GPU-[0-9a-fA-F]+(?:-[0-9a-fA-F]+)*", uuid) is not None
        name = fields[2] if len(fields) > 2 else None
        numbers = list(map(_number, fields[3:])) if len(fields) == 7 else [None] * 4
        healthy = (valid_index and valid_uuid and name not in (None, "", "[N/A]", "[Not Supported]")
                   and "�" not in line and None not in numbers)
        if not valid_uuid:
            uuid = by_index[index]["uuid"] if index in by_index else None
        total, used, free, util = numbers
        cards[index] = dict(index=index, uuid=uuid, name=name,
                            total_mib=total, used_mib=used, free_mib=free, util=util,
                            healthy=healthy and uuid not in bad and apps1 is not None and apps2 is not None)
    seen = {c["uuid"] for c in cards.values()}
    for index, old in by_index.items():
        if index not in cards and old["uuid"] not in seen:
            cards[index] = dict(index=index, uuid=old["uuid"], name=old["name"], total_mib=old["total_mib"],
                                used_mib=None, free_mib=None, util=None, healthy=False)
        elif index in cards and cards[index]["uuid"] == old["uuid"] and cards[index]["total_mib"] is None:
            cards[index]["total_mib"] = old["total_mib"]

    # 单边出现的 PID 仍要展示，但不能用它抵扣 lease 预留。
    per_gpu = {}
    for key in sorted(first.keys() | second.keys()):
        uuid, pid = key
        per_gpu.setdefault(uuid, []).append((pid, min(first.get(key, 0), second.get(key, 0))))
    for index, card in cards.items():
        card["drain_job"] = by_uuid.get(card["uuid"], {}).get("drain_job")
        card["apps"] = [dict(pid=pid, used_mib=used, util=utils.get((index, pid)))
                        for pid, used in per_gpu.get(card["uuid"], ())]
    return [cards[i] for i in sorted(cards)]


def parse_meminfo(text):
    values = {}
    for line in text.splitlines():
        fields = line.split()
        if fields and fields[0] in ("MemTotal:", "MemAvailable:"):
            values[fields[0]] = int(fields[1]) // 1024
    return dict(total_mib=values["MemTotal:"], available_mib=values["MemAvailable:"])


def parse_stat(cpu_line, ncores):
    # guest 与 guest_nice 已包含在 user 与 nice 里。
    ticks = list(map(int, cpu_line.split()[1:9]))
    return dict(ncores=ncores, ticks=sum(ticks), idle=sum(ticks[3:5]))


def cpu_sample(previous, current, busy_ema, alpha):
    elapsed = current["ticks"] - previous["ticks"]
    if elapsed:
        busy = current["ncores"] * (1 - (current["idle"] - previous["idle"]) / elapsed)
        busy_ema += alpha * (busy - busy_ema)
    return dict(ncores=current["ncores"], busy_ema=busy_ema)
