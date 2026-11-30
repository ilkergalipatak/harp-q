"""Authenticated, row-contiguous K planes for a demand-only CPU/GPU split."""
from .k_anchor import WIDTH

PARENT = "73566be62780fa9041a42e7780bf818ca38b858f36b7f53d89923b8d7913fb14"


def quarters(kind, parts, rows, cols):
    widths = WIDTH.get(kind)
    if (not widths or len(parts) != len(widths) or rows <= 0 or rows % 512
            or cols <= 0 or cols % 256):
        raise ValueError("full K planes and a 128-row aligned quarter required")
    blocks = rows * (cols // 256)
    gpu, host = [], []
    for p, width in zip(parts, widths, strict=True):
        v = memoryview(p).cast("B")
        if len(v) != blocks * width:
            raise ValueError("inconsistent row plane size")
        cut = blocks // 4 * width
        gpu.append(v[:cut])
        host.append(v[cut:])
    return gpu, host


def design():
    modes = ("cpu", "serial", "overlap")
    for rep in (0, 1):
        for i, (row, history) in enumerate(((1, "own"), (3, "common"))):
            order = modes[i:] + modes[:i]
            for mode in (order if rep == 0 else reversed(order)):
                yield f"z{rep}-g4-r{row}-{history}-{mode}", row, history, "host-q8x2", 4, True
