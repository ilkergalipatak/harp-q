"""Check all 32 layer plans and their original controls before interpreting scores."""
import re
from .mistral_cells import verdict


def compare(original,control,candidate):
    arms=('staticmicro','micro');changed=[]
    for record in (control,candidate):
        if tuple(b['arm'] for b in record['batches'])!=arms or set(record['windows'])!=set(arms):
            raise ValueError('missing fixed or dynamic full-model arm')
    for idx,a in enumerate(arms):
        base=next(b for b in original['batches'] if b['arm']==a)
        x=control['batches'][idx];y=candidate['batches'][idx]
        if x!=base or control['windows'][a]!=original['windows'][a]:raise ValueError('historical control differs')
        if (x['calls']!=y['calls'] or y['calls']!=224 or x['dense_file_bytes']!=y['dense_file_bytes']
                or x['dense_file_bytes']!=5396496384 or set(y['selections'])!=set(map(str,range(32)))):
            raise ValueError('mismatched full graph or bytes')
        for i in range(32):
            p=x['selections'][str(i)];q=y['selections'][str(i)]
            if (p['pages']!=q['pages'] or q['pages']!=64*64*472 or not re.fullmatch('[0-9a-f]{64}',q['hash'])
                    or not 4096<=q['ranges']<=64*64*59):raise ValueError('changed page budget or invalid plan')
            if a=='staticmicro' and p!=q:raise ValueError('fixed row selection changed')
            if a=='micro' and p['hash']!=q['hash']:changed.append(i)
    return dict(changed_dynamic_layer_hashes=changed,aligned_bytes_per_forward=x['dense_file_bytes'],
                **verdict(*(r['windows'][a] for a in arms for r in (control,candidate))))
