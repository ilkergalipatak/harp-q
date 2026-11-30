"""Independent stack-distance forecast for sentence-local packed Marian W6 bands."""

LAYERS = 6
BANDS = 8
CODE = 32768
FRAME_PAIR = 40960
CAPS = {"zero": (0, 0), "narrow": (1, 2), "wide": (2, 4)}
FILE, RAM, GPU = range(3)


def sources(bands: bytes, gpu_slots: int, host_slots: int) -> bytes:
    """One sentence, time-major; a fresh history in every layer at entry."""
    if (type(bands) is not bytes or not bands or len(bands) % LAYERS
            or max(bands) >= BANDS or type(gpu_slots) is not int or type(host_slots) is not int
            or (gpu_slots, host_slots) not in CAPS.values()):
        raise ValueError("invalid band trace or unregistered residence budget")
    last = [[-1]*BANDS for _ in range(LAYERS)]
    result = bytearray()
    for i, b in enumerate(bands):
        h = last[i % LAYERS]
        # Number of distinct intervening keys, not number of intervening tokens.
        distance = BANDS if h[b] == -1 else sum(t > h[b] for t in h)
        result.append(GPU if distance < gpu_slots else RAM if distance < host_slots else FILE)
        h[b] = i
    return bytes(result)


def traffic(events: bytes) -> dict:
    if type(events) is not bytes or not events or max(events) > GPU:
        raise ValueError("invalid source trace")
    reads, ram = events.count(FILE), events.count(RAM)
    return dict(file=reads*FRAME_PAIR,h2d=(reads+ram)*CODE,reads=reads,copies=reads+ram,
                hits_gpu=events.count(GPU),hits_ram=ram)
