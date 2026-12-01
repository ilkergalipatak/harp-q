"""Conditional traffic replay of the sealed MC1 physical pair. No delayed execution or clocks."""
import argparse
import json
from pathlib import Path
from audit_two_ready import report,read,require,ledger
from harpq.down_generation import delay_bill

PHYSICAL='208de32b0661b59088c61567ad653d6530fbba1841396116e8ca7d814e9be54b'


def screen(panels,down):
    u=down/'two-ready-mid-v1';q=read(u/'verified.json',PHYSICAL)
    require(report(panels,u,q['ledger'],mc1_down=down)==q and q['advance'])
    pins=ledger(u/'receipts.sha256',q['ledger']);caps={}
    for g in (2,4):
        endpoints={};terms=None
        for tag,v in q['periods'].items():
            if not tag.startswith(f'g{g}-'):continue
            name=tag+'/result.json';r=read(u/name,pins[name])
            require(list(map(len,r['tokens']))==[4,4] and all(2 not in t[:-1] for t in r['tokens']))
            bills=[[sum(a[i] for a in s['base']) for i in (2,3)] for s in r['steps']]
            require(all(b==bills[1] for b in bills[1:]))
            new=[bills[0],bills[1],v['optional']+v['embedding']]
            require(terms is None or terms==new);terms=new
            endpoints[r['policy']]=v['file_h2d']
        rows=[delay_bill(i,*terms) for i in range(5)]
        serial=endpoints['serial'];require(rows[0]['file_h2d']==endpoints['paired'] and rows[4]['file_h2d']==serial)
        caps[str(g)]=dict(cold=terms[0],warm=terms[1],private=terms[2],offsets=rows,
                          admit=all(10*(s-x)>=s for s,x in zip(serial,rows[2]['file_h2d'],strict=True)))
    return dict(physical=PHYSICAL,caps=caps,advance=all(v['admit'] for v in caps.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('panels',type=Path);p.add_argument('down',type=Path);a=p.parse_args()
    print(json.dumps(screen(a.panels,a.down),allow_nan=False,sort_keys=True))
