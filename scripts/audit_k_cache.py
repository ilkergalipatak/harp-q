"""Independent per-projection, per-OS-read, live-budget and paired-clock replay, without CUDA."""
import argparse,json
from fractions import Fraction
from pathlib import Path
import numpy as np
from audit_k_aux_memory import bounded,npfile,need,MANIFEST,CERT,GPU,verify_admission,sha256_file,MAPPING,OLD,CAL,check_scores

MIB=2**20


def audit(a):
    index=bounded(a.manifest,MANIFEST)['index'];ids=npfile(a.cal,CAL)
    old=bounded(a.prior/'common.json',OLD);rr=a.root/'reference';ref=json.loads((rr/'run.json').read_bytes())
    verify_admission(GPU,ref['idle'])
    need([ref[k] for k in ('gpu','seal','cal','cert')]==[GPU,MANIFEST,CAL,CERT],'invalid buffered oracle')
    row0=[npfile(a.prior/f'common-{i}.npy',s['raw']) for i,s in enumerate(old['steps'])]
    refs={0:np.stack([v[1] for v in row0]),1:npfile(rr/'scores.npy',ref['scores'])}
    def ledger(n):
        m=index[n];r,c=m['shape'];sizes=[r*c//256*w for w in ([80,64] if m['kind']=='Q4_K' else [82,64,64])]
        framed=[4096+4096*((b+4095)//4096) for b in sizes]
        need(framed==m['size'],'invalid geometry')
        return [n,len(sizes),sum(framed),sum(sizes)]
    aux=[ledger(n) for n in ('token_embd.weight','output.weight')]
    matrices=[ledger(f'blk.{i}.{role}.weight') for i in range(32) for role in MAPPING]
    need(ref['aux']==aux and len(ref['steps'])==4 and all(s['seq']==ids[1,:16+i].tolist()
         and s['traffic']==matrices for i,s in enumerate(ref['steps'])),'incomplete second full-history oracle')
    def placement(gib,extra):
        used={};occ={'ram':0,'gpu':0}
        order=sorted(matrices,key=lambda t:(-Fraction(t[2],t[3]),t[0]))
        for tier,room in [('ram',{2:384,4:2304}[gib]*MIB),('gpu',512*MIB),('gpu',extra*MIB)]:
            for n,_,_,b in order:
                if n not in used and b<=room:used[n]=tier;occ[tier]+=b;room-=b
        return used,[occ['ram'],occ['gpu']]
    out=a.root/'out';cases={};clocks={};digest={};scopes=set();plans={};expected_order=[]
    for rep in range(2):
        for gib in ((2,4) if rep==0 else (4,2)):
            for row in (0,1):
                for extra in ((0,800) if (row+rep)%2==0 else (800,0)):
                    key=f'r{rep}-g{gib}-p{row}-x{extra}';expected_order+=['START '+key,'DONE '+key]
                    p=out/key;r=json.loads((p/'run.json').read_bytes());verify_admission(GPU,r['idle'])
                    need([r[k] for k in ('mode','row','gib','extra','seal','cert','gpu','cal','empty','aux','rows')]==
                         ['packed',row,gib,extra,MANIFEST,CERT,GPU,CAL,[0,0],aux,[[19,16],[128000,128]]],'wrong request')
                    need(r['pid']>0 and r['scope'].endswith('.scope') and r['scope'] not in scopes,'reused client scope')
                    scopes.add(r['scope'])
                    slots,occ=placement(gib,extra);need(r['slots']==slots,'mismatched slot plan')
                    plans[gib,extra]=slots
                    scores=npfile(p/'scores.npy',r['scores']);q=check_scores(scores,refs[row]);need(q['positions']==4,'short history')
                    # Compare exact score files across all placements and orders of the same prompt.
                    need(r['scores']==digest.setdefault(row,r['scores']),'changing the cache changed logits')
                    need(len(r['steps'])==4 and r['setup_ns']>0,'incomplete request')
                    clocks[gib,row,rep,extra]=[];observed=[];bills=[]
                    for i,s in enumerate(r['steps']):
                        need([s[k] for k in ('input','count','token','kv','occupied')]==
                             [int(ids[row,15+i]),16 if i==0 else 1,int(scores[i].argmax()),(16+i)*262144,occ],
                             'invalid input, KV or cache population')
                        sources=[slots.get(v[0],'disk') if i else 'disk' for v in matrices]
                        expect=[[n,d,f if src=='disk' else 0,b if src!='gpu' else 0] for
                                (n,d,f,b),src in zip(matrices,sources,strict=True)]
                        need(s['sources']==sources and s['traffic']==expect,'miss/hit or actual transfer violation')
                        bill=[sum(v[j] for v in expect) for j in (2,3)];bills.append(bill)
                        rd=s['io'][1]-s['io'][0];need(rd>=bill[0] and s['ns']>0,'kernel under-accounted or no clock')
                        observed.append(rd-bill[0]);clocks[gib,row,rep,extra].append(s['ns'])
                    env=[r['initial'],*(s['scope'] for s in r['steps'])];ev=env[-1]['events']
                    need(all(s['limit']==gib*2**30 and s['swap']==0 and not s['events']['oom'] and
                             not s['events']['oom_kill'] for s in env),'invalid scope or OOM')
                    need(all(v==bills[1] for v in bills[1:]),'unstable warm bill')
                    cases[key]=dict(raw=sha256_file(p/'run.json'),peak=max(s['peak'] for s in env),
                                    peak_ok=all(s['peak']<=s['limit'] for s in env),pressure=ev['max'],
                                    projector_cold=bills[0],projector_warm=bills[1],other_reads=observed,
                                    gpu_peak=r['final'][1],setup_ns=r['setup_ns'],score_error=q['max_abs'])
    need((a.root/'batch.log').read_text().splitlines()==expected_order,'incomplete or reordered execution')
    summary={};pairs={}
    for gib in (2,4):
        small,big=plans[gib,0],plans[gib,800]
        need(all(big[k]==v for k,v in small.items()) and all(v=='gpu' for k,v in big.items() if k not in small),
             'not a pure GPU extension')
        def stat(extra):
            all_steps=[clocks[gib,row,rep,extra] for rep in range(2) for row in (0,1)]
            warm=np.array(all_steps,dtype='f8')[:,1:].flatten()/1e6
            e=cases[f'r0-g{gib}-p0-x{extra}']
            return dict(first_ms=float(np.mean([t[0] for t in all_steps])/1e6),mean_ms=float(warm.mean()),
                        p50_ms=float(np.median(warm)),p95_ms=float(np.quantile(warm,.95)),
                        file=e['projector_warm'][0],h2d=e['projector_warm'][1])
        s,b=stat(0),stat(800);ds=[s[k]-b[k] for k in ('file','h2d')]
        need(min(ds)>=760*MIB,'extra residency did not avoid the specified bytes')
        changes={f'r{rep}-p{row}':1-sum(clocks[gib,row,rep,800][1:])/sum(clocks[gib,row,rep,0][1:])
                 for rep in range(2) for row in (0,1)}
        summary[gib]=dict(small=s,big=b,saved=ds,improvement=1-b['mean_ms']/s['mean_ms'])
        pairs[gib]=changes
    return dict(cases=cases,summary=summary,pairs=pairs,warm_io_exact=all(not any(v['other_reads'][1:]) for v in cases.values()),
                host_peaks_pass=all(v['peak_ok'] for v in cases.values()),
                timing_signal=all(v['improvement']>=.1 for v in summary.values()) and
                              all(min(v.values())>0 for v in pairs.values()),physical_nand=False,total_vram_gate=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('manifest',type=Path)
    p.add_argument('cal',type=Path);p.add_argument('prior',type=Path)
    print(json.dumps(audit(p.parse_args()),sort_keys=True,allow_nan=False))
