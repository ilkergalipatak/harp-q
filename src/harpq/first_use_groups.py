"""Cache only checked projection groups; the backing readers own all integrity checks."""


class PairedAdmission:
    def read(self, stage, row):
        body = super().read(stage, row)
        if (stage == 1 and self.tail is not None and (row // 112) % 2 == 0
                and row not in self.ready):
            self.store_terminal(row)
            self.ready.add(row)
        return body


class TwinAdmission:
    def get(self, group):
        _, length, offset = self.offset[group]
        if self.cache is None or offset is None:
            return self.fetch(group)
        if group not in self.ready:
            self.write_slot(offset, length, self.fetch(group))
            self.ready.add(group)
        return self.cache[offset:offset+length]
