"""Decision on the frozen bank; raw pre-registered counters remain immutable."""
from hashlib import sha256
import json
from pathlib import Path
from packet_verdict import paired_result


def receipt(name, expected):
    data=Path(name).read_bytes()
    assert sha256(data).hexdigest()==expected
    return json.loads(data)


def run():
    raw=receipt('report.json','0f7f8bf0828323988ab4cf22a3bbf7ded35783c04004aecae7429474fffdee78')
    maps=receipt('maps.json',raw['maps'])
    assert [r['row'] for r in raw['records']]==list(range(4))
    out=[]
    for i,(p,m) in enumerate(zip((2,3),maps['plans'],strict=True)):
        assert len(m['pairs'])==32 and m['paid']==sum(262144*l+229376*r for l,r in m['pairs'])<=m['cap']
        totals={k:0. for k in ('static','frozen','hindsight','q4','denom')}
        panel=[]
        for row in raw['records']:
            case=row['cases'][i];den=row['denom']
            assert m['paid']==case['paid'] and m['cap']==case['cap']
            outcome=paired_result(m['pairs'],p,case['frozen'],case['static'])
            values=dict(**{k:case[k] for k in ('static','frozen','hindsight')},q4=row['q4'])
            panel.append(dict(row=row['row'],n=len(row['valid']),outcome=outcome,
                              **{k:(v/den)**.5 for k,v in values.items()}))
            for k,v in values.items():totals[k]+=v
            totals['denom']+=den
        den=totals.pop('denom')
        out.append(dict(cap=m['cap'],paid=m['paid'],requests=m['requests'],panel=panel,
                        pooled={k:(v/den)**.5 for k,v in totals.items()}))
    return dict(budgets=out,advance=all(e['outcome']=='win' for b in out for e in b['panel']))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(run(),sort_keys=True,allow_nan=False))
