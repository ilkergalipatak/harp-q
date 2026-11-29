"""Check whether final RAM admission avoided real warm reads without moving a GPU slot."""
import argparse,json
from pathlib import Path
from fractions import Fraction
from audit_k_aux_memory import need,npfile,GPU,verify_admission,sha256_file


def audit(root):
    primary=json.loads((root/'audit.json').read_bytes());reports={}
    for g,row in ((4,0),(2,1),(2,0),(4,1)):
        name=f'r0-g{g}-p{row}-x800';old=root/'out'/name;ref=json.loads((old/'run.json').read_bytes())
        need(sha256_file(old/'run.json')==primary['cases'][name]['raw'],'changed primary receipt')
        dest=root/f'host-{g}-p{row}';r=json.loads((dest/'run.json').read_bytes());verify_admission(GPU,r['idle'])
        for k in ('seal','cert','cal','row','extra','gib','gpu','aux','scores','rows','empty'):
            need(r[k]==ref[k],'changed request or scores')
        scores=npfile(dest/'scores.npy',r['scores'])
        need(scores.shape==(4,32000) and len(r['steps'])==4 and
             r['scope']!=ref['scope'] and r['scope'].endswith('.scope'),'not a fresh matched scope')
        slots=dict(ref['slots']);remaining=512*2**20;original=ref['steps'][0]['traffic']
        for n,_,f,b in sorted(original,key=lambda t:(-Fraction(t[2],t[3]),t[0])):
            if n not in slots and b<=remaining:slots[n]='ram';remaining-=b
        need(r['slots']==slots,'extra RAM displaced prior GPU or RAM placement')
        extra=512*2**20-remaining
        added=sum(f for n,_,f,_ in original if n in slots and n not in ref['slots'])
        occ=ref['steps'][1]['occupied'].copy();occ[0]+=extra;file=[];kernel=[];h2d=[]
        for i,(a,b) in enumerate(zip(r['steps'],ref['steps'],strict=True)):
            sources=[slots.get(n,'disk') if i else 'disk' for n,*_ in original]
            expect=[[n,d,f if s=='disk' else 0,p if s!='gpu' else 0] for (n,d,f,p),s in zip(original,sources,strict=True)]
            need(a['traffic']==expect and a['sources']==sources and a['occupied']==occ and
                 [a[k] for k in ('token','kv','input','count')]==[b[k] for k in ('token','kv','input','count')],'wrong runtime')
            file.append(sum(t[2] for t in expect));kernel.append(a['io'][1]-a['io'][0]);h2d.append(sum(t[3] for t in expect))
            need(h2d[-1]==sum(t[3] for t in b['traffic']) and
                 sum(t[2] for t in b['traffic'])-file[-1]==(added if i else 0),'wrong byte savings')
            need(kernel[-1]>=file[-1] and int(scores[i].argmax())==a['token'],'inconsistent OS or output')
        scopes=[r['initial'],*(s['scope'] for s in r['steps'])]
        strict=all(s['limit']==g*2**30 and s['peak']<=s['limit'] and s['swap']==0 and
                   not s['events']['oom'] and not s['events']['oom_kill'] for s in scopes)
        reports[f'{g}-{row}']=dict(added_ram=extra,added_slots=len(slots)-len(ref['slots']),total_slots=len(slots),
                occupied=occ,file=file,kernel=kernel,h2d=h2d,avoided_warm=added,
                strict_host=strict,peak=scopes[-1]['peak'],pressure=scopes[-1]['events']['max'],
                passed=strict and extra>0 and kernel[1:]==file[1:] and (g!=4 or file[1:]==[0]*3),
                gpu_peak=r['final'][1],raw=sha256_file(dest/'run.json'))
    return dict(cases=reports,passed=all(r['passed'] for r in reports.values()),timing_claim=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    print(json.dumps(audit(p.parse_args().root),sort_keys=True,allow_nan=False))
