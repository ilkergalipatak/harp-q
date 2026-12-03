"""Report non-overlapping observed intervals; do not sum nested module timings."""


def transitions(rows):
    if (len(rows)<2 or rows[0]['label']!='built' or rows[-1]['label']!='after:block'
            or any(v['ram'] for v in rows)):
        raise ValueError('incomplete or cache-confounded first-layer trace')
    return sorted((dict(start=a['label'],end=b['label'],anon=b['anon']-a['anon'],
                        heap=b['heap']-a['heap'],modules=b['modules'],libs=b['libs'])
                   for a,b in zip(rows[:-1],rows[1:],strict=True)),
                  key=lambda v:-v['anon'])
