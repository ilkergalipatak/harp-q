"""Compare a qualified decoder history independently of current paired GPU scores."""
def compare_rows(inputs, historical, current):
    counts=dict.fromkeys(('ids','capped','bands','sources','ranges_sha','file_h2d'),0)
    for src,old,new in zip(inputs,historical,current,strict=True):
        if src['id']!=old['id'] or src['src']!=new['src']:
            raise ValueError('different source/order across studies')
        for k in counts:counts[k]+=int(old[k]==new[k])
    return counts
