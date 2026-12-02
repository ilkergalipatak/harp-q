"""Input boundary and resource envelopes for fixed-horizon serving studies."""
FREE = 'free-learned'


def validate_budget(gib, arms):
    if type(gib) is not int or gib not in (2, 4) or not arms:
        raise ValueError('unregistered host budget')
    if gib == 4 and not set(arms) <= {'decode-queue', 'decode-full', 'dev-learned', FREE}:
        raise ValueError('unregistered four-GiB comparison')


def step_ids(arm, ids, predictions, start):
    if start != len(predictions) or (arm == FREE and len(ids) != 16):
        raise ValueError('invalid input boundary or prediction history')
    if not start:
        return ids[:16]
    if arm == FREE or start >= len(ids):
        return [predictions[-1]]
    return [ids[start]]
