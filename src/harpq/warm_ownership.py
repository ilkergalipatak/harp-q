"""Account for cache payload pages without including another object's page boundaries."""


def interior(spans, page):
    if type(page) != int or page <= 0 or page & (page - 1):
        raise ValueError("invalid page size")
    result, end = [], 0
    for address, size in sorted(spans):
        if address <= 0 or size <= 0 or address < end:
            raise ValueError("invalid or overlapping owned bytes")
        end = address + size
        start = (address + page - 1) // page * page
        length = end // page * page - start
        if length > 0:
            result.append((start, length))
    return result


def release_deltas(rows):
    if [v['phase'] for v in rows] != ['verified-8','trim-live','drop-cache','trim-empty']:
        raise ValueError("wrong release order")
    retained = rows[0]['ram_bytes']
    if retained <= 0 or [v['ram_bytes'] for v in rows] != [retained,retained,0,0]:
        raise ValueError("cache changed during the trim control")
    return {k:a['anon']-b['anon'] for k,a,b in zip(('live_trim','drop','after_drop_trim'),
                                                   rows[:-1],rows[1:],strict=True)}
