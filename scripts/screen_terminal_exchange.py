"""Exact address/budget accounting. Cold donor service as proxy, never a GPU benchmark."""
import json
import os
from pathlib import Path
from audit_down_loan import load,H,jsonl
from thin_packed import placement
from ram_exchange import choose_exchange
from terminal_chain import TAIL
from terminal_exchange import exchange_bill


def screen(root):
    p=root/'profile';dl,mp,ex=(Path(os.environ[k]) for k in ('DL','MP','EX'))
    profile=load(root/'profile.json');assert profile['qualified'] and H(dl/'report.json')==profile['parent']
    assert H(mp/'down-profile.json')=='d90da7249c4c48aaf1983bb5a97b4d9f1b3fce3492dd0548cd565df4bb5b91c8'
    oldpins=load(mp/'down-profile.json')['pins'];old=mp/'down.base'
    for n in ('addresses.jsonl','common.jsonl'):assert H(old/n)==oldpins[n]
    for n in ('terminal.jsonl','addresses.jsonl','temporal.jsonl'):assert H(p/n)==profile['pins'][n]
    assert H(ex/'design.json')=='3890de80321025bec373824beba7f74f42618da70aa19fb68a888980850f7d45'
    original=load(ex/'design.json')
    cl=jsonl(old/'common.jsonl');aa=jsonl(old/'addresses.jsonl');now=jsonl(p/'addresses.jsonl')
    logs=jsonl(p/'terminal.jsonl');tr=jsonl(p/'temporal.jsonl')[9:]
    unprofiled=load(dl/'report.json')['cells']['early.0']['data']
    results=[];frozen=None
    for h,(row,calls,_) in enumerate(cl):
        assert row==40+h==logs[h][0]
        _,_,s,e,*_=aa[9*h];first=[x for x in calls if s<=x[1]<e]
        live={x[0]:x[3] for x in first};assert len(first)==len(live)==160
        gpu=placement(live,live,1024<<20);host=placement([n for n in live if n not in gpu],live,384<<20)
        assert len(host)==29 and sum(host.values())==400490496
        names,index=choose_exchange(host,3735552,448)
        assert {n:host[n] for n in names}==original['donors'] and [8*i for i in index]==original['rows']
        names,index=choose_exchange(host,TAIL,224);donors={n:host[n] for n in names}
        rows=[8*(28*(i//14)+i%14) for i in index]
        design=dict(donors=donors,rows=rows);assert frozen is None or frozen==design;frozen=design
        donor_ext=[['common',x[2],x[3]] for x in first if x[0] in donors]
        cold_ms=sum(x[-1]-x[1] for x in first if x[0] in donors)/1e6
        eliminated=0;counts=[]
        for j in range(9):
            r,pos,_,_,actual,_=now[9*h+j];assert [r,pos]==[row,j]
            assert all(actual.count(ext)==int(j==0) for ext in donor_ext)
            duration={r:b-a for tag,r,k,a,b in tr[9*h+j] if tag=='verify' and k==2}
            removed=0;rr=logs[h][2][448*j:448*(j+1)]
            for r in rows:
                v=rr[r//8];assert v['row']==r
                extent=['tail',r*122880,TAIL];miss=v['state']!='hit'
                assert actual.count(extent)==int(miss)
                if j and miss:
                    a,b,off,n=v['disk'];x,y=v['host_copy'];assert extent==['tail',off,n]
                    eliminated+=b-a+duration[r]+y-x;removed+=1
            counts.append(removed)
        bill=exchange_bill(tuple(donors.values()),len(rows),counts)
        proxy=eliminated/1e6-8*cold_ms;gate=50*unprofiled[str(row)][0]
        results.append(dict(row=row,bill=bill,cold_donor_ms=cold_ms,saved_terminal_ms=eliminated/1e6,
                            proxy_ms=proxy,five_pct_ms=gate,passes=proxy>gate))
    assert len(results)==2
    return dict(profile=H(root/'profile.json'),design=frozen,rows=results,qualifies=all(x['passes'] for x in results))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('screen requires assertions')
    print(json.dumps(screen(Path.cwd()),sort_keys=True,allow_nan=False))
