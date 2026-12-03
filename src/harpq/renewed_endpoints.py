"""Admission coverage only, after each member has passed its independent cell audit."""


def inventory(records):
    if [r['block'] for r in records]!=list(range(8)):
        raise ValueError('missing or reordered registered pair')
    scopes=set();hosts=[];boards=[]
    for b,r in enumerate(records):
        if set(r['arms'])!={'base','serial','early'}:raise ValueError('wrong arms')
        for a in r['arms'].values():
            if list(a['rows'])!=[4,48+2*b,49+2*b] or a['scope'] in scopes:
                raise ValueError('wrong history or reused scope')
            scopes.add(a['scope']);hosts.append(a['host_bytes']);boards.append(a['board_mib'])
    return dict(distinct_scopes=len(scopes),qualified_rows=16,forwards_per_arm=144,
                peak_host=max(hosts),peak_board=max(boards),timing_cells=0)
