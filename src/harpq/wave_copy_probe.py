"""Packed host allocations in one miss step; no device or file operations."""
def materializations(copy_tail):
    if type(copy_tail)!=bool:raise ValueError('expected terminal materialization flag')
    return tuple(size for layer in range(32) for _ in range(14)
                 for size in ((2621440,1114112,983040) if copy_tail and not layer%2 else (2621440,1114112)))
