"""Outcome-blind article coverage for the sealed raw WikiText stream."""
from bisect import bisect_right
import re


def heading_offsets(rows):
    """Offsets into the original double-newline join; units are Unicode characters."""
    offsets = []
    titles = set()
    position = 0
    for i, row in enumerate(rows):
        title = row.strip()
        if (re.fullmatch(r'= (?![=\s]).+?(?<![=\s]) =', title) and
                (i == 0 or not rows[i-1].strip()) and i+1 < len(rows) and not rows[i+1].strip()):
            if title in titles or (not offsets and any(x.strip() for x in rows[:i])):
                raise ValueError('duplicate heading or unassigned initial content')
            offsets.append(position)
            titles.add(title)
        position += len(row)+2
    if not offsets:
        raise ValueError('no top-level article heading')
    return offsets


def coverage(cuts, starts, selected, *, block=4):
    """Half-open article spans, including the last target but never the next window."""
    if (len(cuts)<2 or any(type(v) is not int or v<0 for v in cuts) or cuts!=sorted(set(cuts))
            or any(type(s) is not int or not cuts[0]<=s<=cuts[-1]-65 for s in starts)
            or starts!=sorted(set(starts)) or not selected or list(selected)!=sorted(set(selected))
            or any(type(i) is not int or not 0<=i<len(starts) for i in selected)
            or type(block) is not int or block<=0 or len(selected)%block):
        raise ValueError('invalid document, window or block geometry')
    def touched(i, offset):
        a = bisect_right(cuts, starts[i]+offset)-1
        b = bisect_right(cuts, starts[i]+64)-1
        return range(a,b+1)
    def tally(indices, offset=0):
        hits = [0]*(len(cuts)-1)
        crossing = 0
        for i in indices:
            docs = touched(i,offset)
            crossing += len(docs)>1
            for d in docs:
                hits[d] += 1
        return dict(windows=len(indices), docs=[d for d,x in enumerate(hits) if x],
                    hits=hits, crossing=crossing)
    chosen=set(selected)
    all_rows=tally(range(len(starts))); sub=tally(selected)
    other=tally([i for i in range(len(starts)) if i not in chosen])
    blocks=[tally(selected[i:i+block])['docs'] for i in range(0,len(selected),block)]
    return dict(full=all_rows, selected=sub, decode_targets=tally(selected,17), other=other,
                selected_also_in_other_windows=sorted(set(other['docs']) & set(sub['docs'])),
                untouched_by_full=sorted(set(range(len(cuts)-1))-set(all_rows['docs'])),
                blocks=blocks, cross_block_docs=[d for d in sub['docs'] if sum(d in b for b in blocks)>1])
