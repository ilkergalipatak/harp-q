"""Cache only checked projection groups; the backing readers own all integrity checks."""


class PairedAdmission:
    def read(self, stage, row):
        body = super().read(stage, row)
        if (stage == 1 and self.tail is not None and (row // 112) % 2 == 0
                and row not in self.ready):
            self.store_terminal(row)
            self.ready.add(row)
        return body


class TransientTerminal:
    """Authorize one uncached terminal immediately after its actual verified ancestors."""
    eligible_row = None

    def read(self, stage, row):
        self.eligible_row = None
        body = super().read(stage,row)
        if stage==1 and self.tail is None and (row//112)%2==0:
            self.eligible_row = row
        return body

    def take_terminal(self,row):
        if self.tail is not None or self.eligible_row!=row or row is None:
            raise ValueError("no matching verified uncached terminal")
        self.eligible_row = None
        return self.fetch_terminal(row)


class TwinAdmission:
    def get(self, group):
        _, length, offset = self.offset[group]
        if self.cache is None or offset is None:
            return self.fetch(group)
        if group not in self.ready:
            self.write_slot(offset, length, self.fetch(group))
            self.ready.add(group)
        return self.cache[offset:offset+length]
