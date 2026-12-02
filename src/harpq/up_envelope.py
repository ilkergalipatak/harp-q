"""A single-demand-step conservation bound, not an SSD or latency model."""


def price(up, other_parents, down_children, occupied_capacity, guest_target):
    """Grant perfect placement of every occupied byte; omit alignment and overhead."""
    counts = (up, other_parents, down_children, occupied_capacity, guest_target)
    if any(type(v) is not int or v < 0 for v in counts):
        raise ValueError('expected nonnegative integer bytes')
    rest = other_parents + down_children
    floor = max(0, up + rest - occupied_capacity)
    return dict(min_guest=floor, not_ruled_out_by_floor=floor <= guest_target,
                up_ceiling=occupied_capacity + guest_target - rest,
                extra_capacity_to_match=max(0, floor - guest_target))
