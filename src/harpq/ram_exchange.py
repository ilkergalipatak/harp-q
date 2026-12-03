"""An exactly funded exchange of authenticated, request-local weight extents."""


def choose_exchange(donors, group_bytes, groups):
    if not donors or any(type(n) != int or n <= 0 for n in (*donors.values(), group_bytes, groups)):
        raise ValueError("invalid donor or recipient inventory")
    states = {0: ()}
    names = tuple(donors)
    for index, size in enumerate(donors.values()):
        for used, picked in tuple(states.items()):
            total = used + size
            if total > groups * group_bytes:
                continue
            choice = picked + (index,)
            prev = states.get(total)
            if prev is None or (len(choice), choice) < (len(prev), prev):
                states[total] = choice
    paid = max(n for n in states if n % group_bytes == 0)
    if not paid:
        raise ValueError("no exactly funded groups")
    count = paid // group_bytes
    return tuple(names[i] for i in states[paid]), tuple(i*groups//count for i in range(count))


class VerifiedPairs:
    """Read-through for a single request/immutable bank. Reader authenticates on every miss."""

    def __init__(self, rows, sizes):
        rows = tuple(rows)
        if len(set(rows)) != len(rows) or any(type(r)!=int or r<0 or r%8 for r in rows):
            raise ValueError("invalid group starts")
        if len(sizes)!=2 or any(type(n)!=int or n<=0 for n in sizes):
            raise ValueError("invalid stage sizes")
        self.rows, self.sizes = frozenset(rows), tuple(sizes)
        self.clear()

    def clear(self):
        self.pending = None
        self.values = {}
        self.bytes = self.hit_bytes = self.hits = 0

    def read(self, stage, row, reader):
        if self.pending is not None and (stage, row) != (1, self.pending[0]):
            raise ValueError("unconsumed base")
        if row not in self.rows:
            return reader(stage, row)
        if (stage != 0 if self.pending is None else stage != 1):
            raise ValueError("middle requires matching base")
        pair = self.values.get(row)
        try:
            value = pair[stage] if pair is not None else bytes(reader(stage, row))
            if len(value) != self.sizes[stage]:
                raise ValueError("wrong verified stage length")
            if stage == 0:
                self.pending = (row, value)
            else:
                if pair is None:
                    self.values[row] = (self.pending[1], value)
                    self.bytes += sum(self.sizes)
                else:
                    self.hits += 1
                    self.hit_bytes += sum(self.sizes)
                self.pending = None
            return value
        except Exception:
            self.pending = None
            raise
