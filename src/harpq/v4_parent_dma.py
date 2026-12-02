"""A single pinned parent source outlives every CPU optional-packet operation."""


def pack_during_upload(issue,pack,release,query=None):
    try:
        parent=issue()
        before=query() if query is not None else None
        children=pack()
        witness=(before,query()) if query is not None else None
        return parent,children,witness
    finally:
        # The uploader also fences on a failed enqueue/event-record.
        release()
