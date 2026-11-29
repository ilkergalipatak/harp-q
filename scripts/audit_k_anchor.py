"""CPU replay of the explicit K-prefix traffic, numerical witnesses and paired language gates."""
import argparse,json,math
from io import BytesIO
from pathlib import Path
import numpy as np
from audit_anchor_allocation import compare,GGUF
from audit_anchor_blocks import GPU
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission
from harpq.anchor_decode_check import check_scores

MANIFEST='046f0355f5fc84ffbdc0cc7ce8c21fa39d60f7fa8471034b618390a62046432b'
REFERENCES={'wiki':'3fb0deeeafdae28da79587653dcb19c52505bd18674e75247e9a87dcf9caa988',
            'play':'d875a1018e9e4321b8dd6510ea91a9261a3cef0b67e895ec01dc677dccf8e2ae'}
MAPPING={'attn_q':'self_attn.q_proj','attn_k':'self_attn.k_proj','attn_v':'self_attn.v_proj',
         'attn_output':'self_attn.o_proj','ffn_gate':'mlp.gate_proj','ffn_up':'mlp.up_proj','ffn_down':'mlp.down_proj'}


def need(ok,msg):
    if not ok:raise ValueError(msg)


def audit(root,previous):
    m=json.loads(bound_bytes(root/'packs/manifest.json',MANIFEST,1<<20))
    index=m['index'];need(m['source']==GGUF and len(m['norms'])==65,'wrong source')
    names=[f'blk.{k}.{r}.weight' for k in range(32) for r in MAPPING]
    calls=[f'model.layers.{k}.{v}' for k in range(32) for v in MAPPING.values()]
    aux=['token_embd.weight','output.weight']
    need(set(names+aux)==set(index) and sum(index[n]['kind']=='Q6_K' for n in names)==32,'model inventory')
    depth={n:{'Q4_K':2,'Q6_K':3}[v['kind']] for n,v in index.items()}
    def ledger(n,d):
        v=index[n];r,c=v['shape'];sz=r*c//256
        widths=([80,64] if v['kind']=='Q4_K' else [82,64,64])
        sizes=[sz*i for i in widths]
        files=[4096+((s+4095)//4096)*4096 for s in sizes]
        need(files==v['size'],'invalid aligned file charges')
        return [n,d,sum(files[:d]),sum(sizes[:d])]
    cert=root/'out/certify/result.json';sha=sha256_file(cert)
    def read(path,mode):
        data=json.loads(path.read_bytes())
        need((data['mode'],data['source'],data['manifest'],data['gpu'])==(mode,GGUF,MANIFEST,GPU),'not this experiment')
        verify_admission(GPU,data['idle']);return data
    proof=read(cert,'certify')
    need(proof['hashes']=={f'{n}/{d}':m['float32'][d-1] for n,m in index.items() for d in range(1,depth[n]+1)}
         and proof['traffic']==[ledger(n,d) for n in sorted(index) for d in range(1,depth[n]+1)],'incomplete GPU oracle')
    answers={}
    for cohort,ref_sha in REFERENCES.items():
        ref=json.loads(bound_bytes(previous/'external'/f'{cohort}.json',ref_sha,1<<20))
        need(ref['gguf']==GGUF and sha256_file(previous/'panels'/f'{cohort}.npy')==ref['panel'],'reference sources')
        for arm in ('full','short'):
            path=root/'out/score'/f'{cohort}-{arm}.json';r=read(path,'score')
            need((r['arm'],r['certificate'],r['panel'])==(arm,sha,ref['panel']) and r['calls']==calls,'wrong graph')
            bill=[ledger(n,depth[n] if arm=='full' else 2) for n in names]
            need(r['traffic']==bill and r['aux']==[ledger(n,depth[n]) for n in aux],'unmatched transfer plan')
            loss=np.asarray(r['windows']);ce=np.asarray(r['ce'])
            need(ce.shape==loss.shape==(64,) and np.isfinite([ce,loss]).all() and max(abs(ce-loss))<1e-11,'label scores')
            paired=compare(loss,ref['windows'])
            answers[cohort+'-'+arm]=dict(ppl=math.exp(float(loss.mean())),control=ref['ppl'],**paired,
                passed=paired['upper']<=math.log1p(.01),file=sum(x[2] for x in bill),payload=sum(x[3] for x in bill),
                aux_file=sum(x[2] for x in r['aux']),reference=ref_sha,raw=sha256_file(path))
    return dict(manifest=MANIFEST,certificate=sha,gpu_float_witnesses=len(proof['hashes']),rows=answers,
                eligible_for_fresh_quality={arm:all(answers[c+'-'+arm]['passed'] for c in REFERENCES)
                    and (arm=='full' or all(answers[c+'-short']['file']<answers[c+'-full']['file'] and
                                           answers[c+'-short']['payload']<answers[c+'-full']['payload'] for c in REFERENCES))
                    for arm in ('full','short')},speed='not measured')


def decode_audit(root,previous,wire):
    from audit_anchor_wire import CAL,read_score_rows
    from audit_anchor_admission import SHORT
    seal='bc48d2154ae97a5656a1232783ffc8e5ce60b01ef70825a84d60657c60b3d6e0'
    accepted=json.loads(bound_bytes(root/'audit.json',seal,65536))
    need(accepted==audit(root,previous) and accepted['eligible_for_fresh_quality']['full'],'not admitted')
    controls=json.loads(bound_bytes(wire/'audit.json',SHORT,65536))['arms']
    row=np.load(BytesIO(bound_bytes(previous/'panels/cal.npy',CAL,65536)),allow_pickle=False)[0]
    result={}
    for mode in ('own','common'):
        dest=root/'out/decode';r=json.loads((dest/(mode+'.json')).read_bytes());verify_admission(GPU,r['idle'])
        need((r['gpu'],r['history'],r['mode'],r['source'],r['manifest'],r['certificate'],r['cal'],r['admission'])==
             (GPU,mode,'decode',GGUF,MANIFEST,accepted['certificate'],CAL,seal),'unexpected worker')
        old=controls[f'q4-{mode}-2'];ref=read_score_rows(wire/'oracle'/f'q4-{mode}.npy',old['oracle'],4)
        need(ref.argmax(1).tolist()==old['tokens'],'old score rows changed')
        nt=len(r['tokens']);steps=r['steps'];same_context=True;comparison=[];worst=0.;frac=0.
        need(nt==len(r['last_inputs'])==len(steps) and 1<=nt<=4,'trajectory length')
        for j,(step,token,fed) in enumerate(zip(steps,r['tokens'],r['last_inputs'],strict=True)):
            want=int(row[15+j]) if mode=='common' or j==0 else r['tokens'][j-1]
            need(fed==want and not (j and fed==2),'incorrect token history')
            a=np.load(BytesIO(bound_bytes(dest/f'{mode}-{j}.npy',step['raw'],256512)),allow_pickle=False)
            need(a.shape==(2,32000) and int(a[0].argmax())==token,'logits/ID mismatch')
            stats=check_scores(a[:1],a[1:])
            need(stats==step['parity'] and step['kv']==(16+j)*262144 and
                 step['bill']==step['replay_bill']==[4187357184,4185391104],'parity/traffic/KV')
            worst=max(worst,stats['max_abs']);frac=max(frac,stats['max_tolerance_fraction'])
            same_context=same_context and j<len(ref) and fed==old['inputs'][j]
            comparison.append(bool(token==old['tokens'][j]) if same_context else None)
        need(nt==4 or (mode=='own' and token==2) or (mode=='common' and row[15+nt]==2),'unexplained short run')
        result[mode]=dict(tokens=r['tokens'],last_inputs=r['last_inputs'],gguf_on_same_history=comparison,
                          max_abs=worst,max_tolerance_fraction=frac,last_kv=steps[-1]['kv'],
                          raw=sha256_file(dest/(mode+'.json')))
    return dict(runs=result,quality=seal,external=SHORT,performance='not measured')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('previous',type=Path);p.add_argument('--wire',type=Path)
    a=p.parse_args();r=decode_audit(a.root,a.previous,a.wire) if a.wire else audit(a.root,a.previous)
    print(json.dumps(r,sort_keys=True,allow_nan=False))
