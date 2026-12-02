"""Independent replay of frozen stripe choices, packet prices and full-model decisions."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_ffn_floor import scope
from audit_up_importance import compare_native
from harpq.integrity import sha256_file
from harpq.pair_stripe import ENTRY, body_sizes, choose, hold
from harpq.up_importance import _compare

PIN = '8834ddecaeac75915a9e496e5168d92bb1a81216196414f48a8ceb733b64c98d'
Q4_EAGER = '24c89547d63dc64220650713314e11b44c8207634450a056cc1d3e2c4707a213'


def audit(root):
    if sha256_file(root/'summary.json')!=PIN:
        raise ValueError('different experiment')
    r=json.loads((root/'summary.json').read_text())
    if any(sha256_file(root/n)!=pin for n,pin in r['pins'].items()):
        raise ValueError('incomplete or changed evidence')
    stats=r['screen']; lang=r['language']; bank=r['manifest']; rec=lang['records']
    for obj in [r['act'],rec,{**stats['fit'],'gpu':rec['gpu']}]:
        scope(obj)
    if len({r['act']['scope'],rec['scope'],stats['fit']['scope']})!=3:
        raise ValueError('scope reuse')
    train,held=[np.load(root/n,allow_pickle=False) for n in ('train.npy','held.npy')]
    mask=choose(train)
    if (np.packbits(mask,axis=1,bitorder='little').tobytes()!=(root/'choice.bits').read_bytes() or
            bank['choice']!=r['pins']['choice.bits'] or mask.sum(1).tolist()!=stats['counts']):
        raise ValueError('choice not frozen on fit set')
    for part,x in [('train',train),('held',held)]:
        for k,v in hold(x,mask).items():
            np.testing.assert_allclose(v,stats[part][k],rtol=1e-13)
    n=mask.size
    for k,size in zip(('base.pack','res.pack','index.bin'),(*body_sizes(2048),ENTRY.size),strict=True):
        if bank['files'][k][0]!=n*size or r['bytes'][k][0]!=n*size:
            raise ValueError('unfunded or incomplete bank')
    if rec['pins']['q4']!=Q4_EAGER or not lang['math']['pass']:
        raise ValueError('full-model Q4 endpoint not qualified')
    rows={k:v['row_nll'] for k,v in lang['scores'].items()}
    out=_compare(rows,[('selected',k) for k in ('q4','flat','gate','external')])
    for k,effect in lang['effects'].items():
        compare_native(out['selected_vs_'+k],effect)
    def worst(k):
        s=out['selected_vs_'+k]
        return max(s['upper95_pct'],*s['halves'])
    advance=max(worst('flat'),worst('gate'))<0 and worst('external')<=1
    if advance!=lang['advance']:
        raise ValueError('language decision mismatch')
    h=hold(held,mask)
    return dict(gate_low=int(mask.sum()), held_gain_pct={k:100*(1-h['selected']/h[k])
                for k in ('rolled','gate_low','up_low')}, quality=out,advance=advance,
                logical_bytes=sum(x[0] for x in r['bytes'].values()),
                guest_allocated_bytes=sum(x[1] for x in r['bytes'].values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    print(json.dumps(audit(p.parse_args().archive),sort_keys=True,indent=2))
