def margin(card, policy):
    foreign = card["external_mib"] > policy["clean_threshold_mib"]
    return policy["vram_margin_mib"] + (policy["foreign_headroom_mib"] if foreign else 0)


def drained_mib(card, policy):
    return card["free_mib"] + card["used_mib"] - card["external_mib"] - margin(card, policy)


def retry_ceiling(cards, policy):
    return max((drained_mib(c, policy) for c in cards if c["allowed"] and c["healthy"]
                and c["external_mib"] <= policy["clean_threshold_mib"]), default=None)
