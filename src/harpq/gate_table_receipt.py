"""Independent replay of the fixed two-gate direct CUDA qualification; no model dependency."""
from math import isfinite
import re


def summarize(entries):
    layers = [f'model.layers.{i}.mlp.gate_proj' for i in (1,31)]
    covers = [(case,n,d) for case,ds in (('full',(1,2,3,4)),('no-table',(4,)),
              ('no-w4',(4,)),('no-w6',(4,)),('no-w8',(4,))) for n in layers for d in ds]
    if [(v['case'],v['name'],v['request']) for v in entries] != covers:
        raise ValueError('missing, reordered or duplicated qualification')
    full = {}
    have_page, have_device = set(), set()
    for v,(case,n,d) in zip(entries,covers):
        tail = {'no-w4':1,'no-w6':2,'no-w8':3}
        used = min(d,tail.get(case,2 if case=='no-table' else 4))
        # Counts independently from 14,336 x 4,096 dimensions; one header
        # rounds each tile-row frame up by exactly one 4096-byte page.
        h2d = 14336*4096*used//4
        h2d += 14336*4096//128*2
        disk = h2d + used*112*4096
        files = [f'{n}.{k}' for k in range(used)]
        if case in tail: files.append(f'{n}.{used}')  # one failed open, zero payload
        page = send = 0
        if d>=3 and case!='no-w4' and case not in have_page:
            files.insert(2,'table.page')
            if case!='no-table':
                page=4096
                have_page.add(case)
        if used>=3 and case not in have_device:
            send=320
            have_device.add(case)
        if (v['used'],v['opens'],v['stage_h2d'],v['stage_file'],v['table_file'],v['table_h2d']) != (
                used,files,h2d,disk,page,send):
            raise ValueError('prefix, opens or transfer does not match independent bill')
        if (not re.fullmatch('[0-9a-f]{64}',v['output']) or not isfinite(v['max_abs']) or
            v['max_abs']<0 or not 0<=v['row_rel']<=1e-5):
            raise ValueError('invalid output receipt')
        if case=='full': full[n,d] = v['output']
        elif v['output'] != full[n,used]: raise ValueError('fallback differs from full-prefix output')
    if len(set(full.values()))!=8: raise ValueError('expected eight distinct live gate outputs')
    return dict(requests=len(entries),fallbacks=len(entries)-8,scalars=len(entries)*14336*4,
        max_abs=max(v['max_abs'] for v in entries),max_row_rel=max(v['row_rel'] for v in entries),
        **{k:sum(v[k] for v in entries) for k in ('stage_file','stage_h2d','table_file','table_h2d')})
