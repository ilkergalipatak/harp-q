"""Retire a completed startup scratch without shrinking the logical read capacity."""
import mmap


def renew(old, live_extent, page):
    size=len(old)
    if (type(old) is not mmap.mmap or page<=0 or page & (page-1) or size%page
            or not 0<live_extent<size or live_extent%page):
        raise ValueError("not an aligned startup-to-streaming handoff")
    new=mmap.mmap(-1,size)
    try:
        old.close()  # Fails when a Py_buffer is still exported: never invalidate a live CPU loan.
    except BaseException:
        new.close()
        raise
    return new
