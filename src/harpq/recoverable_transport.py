"""Page prices for the lossless HQRPAIR1 transport preflight; not a serving codec."""

PAGE = 4096


def aligned_choice(raw_size, compressed_size):
    if (type(raw_size) is not int or raw_size <= 0 or raw_size % PAGE or
            type(compressed_size) is not int or compressed_size <= 0):
        raise ValueError("expected a positive page-aligned raw extent and a nonempty encoding")
    rounded = (compressed_size + PAGE - 1) // PAGE * PAGE
    return min(raw_size, rounded), rounded < raw_size


def ideal_cache(split_cold, static_cold, cache):
    if any(type(v) is not int or v < 0 or v % PAGE for v in (split_cold, static_cold, cache)):
        raise ValueError("prices and cache must be nonnegative whole pages")
    a, b = (max(0, n - cache) for n in (split_cold, static_cold))
    return dict(cache=cache, split=a, static=b, saving_pct=100 * (b-a)/b if b else None)
