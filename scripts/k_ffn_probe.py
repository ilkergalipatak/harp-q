"""Untimed real block-2 FFN oracle for an isolated, same-activation replay."""
import numpy as np

ROLES = ("gate", "up", "down")
KEYS = tuple(f"blk.2.ffn_{role}.weight" for role in ROLES)


class BlockCapture:
    def __init__(self, hidden=4096, wide=14336, steps=7):
        self.hidden, self.wide, self.steps = hidden, wide, steps
        self.rows, self.pending = [], {}

    def add(self, role, x, y):
        dims = (self.wide, self.hidden) if role == "down" else (self.hidden, self.wide)
        if (len(self.rows) >= self.steps or role != ROLES[len(self.pending)] or
                any(a.shape != (n,) or a.dtype != np.float32 or not np.isfinite(a).all()
                    for a, n in zip((x, y), dims, strict=True))):
            raise ValueError("unexpected block activation or order")
        if role == "up" and not np.array_equal(x, self.pending["gate"][0]):
            raise ValueError("gate and up used different hidden states")
        self.pending[role] = (x.copy(), y.copy())
        if role == "down":
            gate, up, down = (self.pending[k] for k in ROLES)
            self.rows.append(dict(x=gate[0], gate=gate[1], up=up[1], product=down[0], y=down[1]))
            self.pending.clear()

    def arrays(self):
        if self.pending or len(self.rows) != self.steps:
            raise ValueError("incomplete decode capture")
        return {k: np.stack([row[k] for row in self.rows]) for k in self.rows[0]}

    def attach(self, engine):
        original = engine.scheduled_linear

        def capture(name, x, arm):
            y = original(name, x, arm)
            key = engine.mapping[name]
            if key in KEYS and x.numel() == x.shape[-1]:
                if key not in engine.host or engine.sources[-1] != "ram":
                    raise ValueError("not a real host projection")
                self.add(ROLES[KEYS.index(key)], x.flatten().cpu().numpy(), y.flatten().cpu().numpy())
            return y
        engine.scheduled_linear = capture

    def save(self, path):
        with path.open("xb") as f:
            np.savez(f, **self.arrays())
