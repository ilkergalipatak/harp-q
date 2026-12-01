"""Replay ME1 workload, bytes, numerical parity and the fixed peak allocation gate on CPU."""
import argparse
import json
from pathlib import Path

from audit_marian_bands import GPU,SEAL,read,require
from harpq.marian_encoder_stream import decision,layout,shapes
from harpq.mixtral_wsl import verify_admission


def audit(core,study,pins):
    mp,rp,sp=pins;seal=read(core/'seal.json',SEAL);m=read(study/'manifest.json',mp)
    ids=[x['src'] for x in read(core/'panel.json',seal['panel'])['test']]
    rows,n,b=layout(shapes())
    require(len(ids)==12 and m['source_ids']==ids and (m['format'],m['core'],m['config'],m['rows'])==
            ('ME1',SEAL,seal['config'],rows),'wrong model or source roster')
    require(len(m['records'])==6 and len({v['sha'] for v in m['records']})==6 and
            all(len(bytes.fromhex(v['sha']))==32 and 0<=v['crc']<2**32 and (v['payload'],v['file'])==(n,b)
                for v in m['records']),'wrong block inventory')
    arms={};base=None
    for name,pin in [('resident',rp),('stream',sp)]:
        v=read(study/(name+'.json'),pin);verify_admission(GPU,v['idle'])
        require((v['mode'],v['manifest'],v['gpu'],v['cap'],v['swap'])==(name,mp,GPU,4,0)
                and v['begin']<v['end'] and v['scope'].startswith('run-') and 0<v['host_peak']<=4<<30
                and m['common_bytes']<v['alloc']<=v['reserve'],'wrong process, scope or peak')
        require(v['slots']==[n]*(6 if name=='resident' else 1) and len(v['cases'])==len(v['bills'])==len(ids),
                'wrong slot or case count')
        totals=[0,0,0]
        for x,t,src in zip(v['cases'],v['bills'],ids,strict=True):
            require(x['ids']==src and [i for i,_ in x['layers']]==list(range(6))
                    and all(len(bytes.fromhex(h))==32 for _,h in x['layers']) and x['output']==x['layers'][-1][1],
                    'incomplete layer witnesses')
            expected=[] if name=='resident' else [[i,b,n] for i in range(6)]
            require(t['blocks']==expected and t['guest']>=len(expected)*b,'incomplete transfers')
            for i,num in enumerate((len(expected)*b,len(expected)*n,t['guest'])):totals[i]+=num
        arms[name]=dict(pin=pin,slots=v['slots'],allocated=v['alloc'],reserved=v['reserve'],host_peak=v['host_peak'],
                        file_h2d_guest=totals)
        if name=='resident':base=v
        else:require(base['end']<=v['begin'] and base['boot']==v['boot'] and base['scope']!=v['scope']
                     and (base['torch'],base['cuda'])==(v['torch'],v['cuda']),'overlap or wrong device environment')
    return dict(manifest=mp,arms=arms,sentences=len(ids),source_tokens=sum(map(len,ids)),layer_checks=6*len(ids),
                torch=v['torch'],cuda=v['cuda'],**decision(base['cases'],v['cases'],base['alloc'],v['alloc']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('core',type=Path);p.add_argument('study',type=Path)
    p.add_argument('pins',nargs=3);a=p.parse_args();print(json.dumps(audit(**vars(a)),sort_keys=True,allow_nan=False))
