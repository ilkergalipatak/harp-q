"""One-shot, bounded request-private pressure fixture; never reclaim system pages."""

PAGE = 4096
TARGET = 1200 << 20
BAND = 8 << 20
MAX_PAD = 256 << 20


def pad_bytes(charge):
    if type(charge) is not int or not TARGET - MAX_PAD <= charge <= TARGET + BAND:
        raise ValueError("starting charge outside the fixed fixture range")
    return max(TARGET - charge, 0) // PAGE * PAGE
