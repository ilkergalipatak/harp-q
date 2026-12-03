"""Locate a pressure transition without labeling a process IO byte as weight traffic."""


def locate(phases, rows):
    expected = ['python entry','imported incumbent','warm model built, before first forward',
                *['verified warm step '+str(i) for i in range(9)],'after warm unwound']
    if [v['phase'] for v in phases] != expected or not 10 <= len(rows) <= 18:
        raise ValueError('missing baseline phases or incomplete failing history')
    levels = [v['events']['high'] for v in phases]
    if levels[0] != 0 or levels[-1] <= 0 or levels != sorted(levels):
        raise ValueError('no observed clean-to-pressured transition')
    k = next(i for i,n in enumerate(levels) if n)
    for i,v in enumerate(rows):
        if ((v['row'],v['step']) != ((4,i) if i<9 else (48,i-9))
                or v['accepted'] != (i<len(rows)-1) or v['differences']):
            raise ValueError('missing, rejected or physically different control')
    end = rows[-1]
    if end['guest_delta'] <= 0 or end['events']['high'] <= 0:
        raise ValueError('not an excess guest read under pressure')
    return dict(first_high_phase=expected[k],last_clean_phase=expected[k-1],first_high=levels[k],
                clean_current=phases[k-1]['current'],first_high_current=phases[k]['current'],
                anonymous_change=phases[k]['memory']['anon']-phases[k-1]['memory']['anon'],
                row=end['row'],step=end['step'],extra_guest_bytes=end['guest_delta'],
                major_fault_delta=end['mem']['pgmajfault']-rows[-2]['mem']['pgmajfault'])
