"""Recover the sealed calibration losses and re-select purchased masks without CUDA."""
import argparse,json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
from audit_conditional_up import SEAL
from audit_ffn_floor import MANIFEST,load,read,scope
from audit_live_funded import check
from audit_w2_first import evaluate
from harpq.channel_bands import LEAF
from harpq.conditional_up import CAL_INPUT,VBANK
from harpq.ffn_floor import NAMES,contrast
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import MAPS
from harpq.mistral_quality import token_losses
from harpq.qconfirm import check_placement
from harpq.refinement_regret import ARMS,QUOTA,decision,down_depth
from harpq.v4_prefix import BOOK
from harpq.w4_activation import CATALOG
from score_llama_control import GGUF

OLD='b08bb175805982a4df93f4a27d00f8942371f2349b5879970f9fc13bcf917726'
TOOL='08d383e8edaf62ea6bdf18788f53301120a23b435e87443b74f632991df73fc3'


def audit(d,split,panel,raw=False):
    seal=read(panel/'seal.json',SEAL);ids=np.load(BytesIO(bound_bytes(panel/'targets.npy',seal['targets'],65536)),allow_pickle=False)
    check(seal['inputs']==CAL_INPUT and ids.dtype==np.dtype('<i8') and ids.shape==(64,65) and
          ids[:,:64].tobytes()==bound_bytes(panel/'inputs.i64',CAL_INPUT,32768),'different calibration histories')
    orig=read(split/'result.json',OLD);scope(orig);old=load(split/'witness.npz',orig['witness'],8<<20)
    p=d/'regret-screen';r=json.loads((p/'result.json').read_text());scope(r)
    check((r['rule'],r['quota'],r['position'],r['vbank'],r['fit'],r['manifest'],r['book'],r['maps'],r['inputs'])==
          ('refinement-regret-v1',list(QUOTA),[0,16],VBANK,CATALOG,MANIFEST,BOOK,MAPS,CAL_INPUT) and
          set(r['routes'])==set(r['pins'])==set(ARMS) and r['reference_bytes']==orig['reference_bytes'] and
          r['pins'][ARMS[0]]==orig['pins'][ARMS[0]],'changed graph or frozen control')
    w=load(p/'witness.npz',r['witness'],12<<20);deltas={};v={};overlaps={};checks=[]
    for arm in ARMS:
        up=arm in ('priv-up','priv-both');down=arm in ('priv-down','priv-both');tr=r['routes'][arm]
        check(set(tr)==set(NAMES) and all(t==('diag' if n.endswith('gate_proj') else 'privileged' if
            (up if n.endswith('up_proj') else down) else 'cheap') for n,t in tr.items()),'wrong intervention')
        v[arm]=evaluate(p,arm,r['pins'][arm],ids)[0];ol=np.zeros(2,dtype=int)
        for i in range(32):
            key=f'L{i:02d}_{arm}_';g=w[key+'u_input'];m=w[key+'u_mask'];dd=w[key+'d_depth'];en=w[key+'d_cheap']
            check(g.shape==(112,128) and g.dtype=='f4' and np.isfinite(g).all() and m.shape==(112,) and m.dtype==bool
                  and dd.shape==(112,) and dd.dtype=='u1' and en.dtype=='f8' and en.shape==(112,) and
                  np.isfinite(en).all() and (en>=0).all(),'malformed witness')
            ur=np.argsort(-(g.astype('f8')**2).sum(-1),kind='stable');dr=np.argsort(-en,kind='stable')
            mask=np.zeros(112,bool);mask[ur[:20]]=True
            depth=np.zeros(112,'u1');depth[dr[:60]]=1;depth[dr[:12]]=2
            cheap=depth.copy()
            if down:
                e=np.stack([w[key+'e'+str(j)] for j in range(3)]);cpu=w[key+'cpu'];j=(7*i+11)%112
                check(e.shape==(3,112) and cpu.shape==(3,) and np.allclose(cpu,e[:,j],rtol=2e-5,atol=1e-16),'FP64 projection witness')
                checks.extend((abs(cpu-e[:,j])/np.maximum(abs(cpu),1e-20)).tolist());depth=down_depth(e,60,12)
            if arm==ARMS[0]:
                check(np.array_equal(old[key+'ru'],ur) and np.array_equal(old[key+'rd'],dr),'frozen witness mismatch')
            check(np.array_equal(mask,m) and np.array_equal(depth,dd) and (mask.sum()+int(dd.sum()))*LEAF==13189120,
                  'different purchases or price')
            ol+=[np.sum((cheap>=j)&(dd>=j)) for j in (1,2)]
        if down:overlaps[arm]=dict(w4=int(ol[0]),out_of_w4=1920,w6=int(ol[1]),out_of_w6=384)
    qp=d/'regret-q4';q=json.loads((qp/'result.json').read_text());scope(q)
    check(len({q['scope'],r['scope'],orig['scope']})==3 and (q['inputs'],q['gguf'],q['tool'],len(q['parts']))==
          (CAL_INPUT,GGUF,TOOL,2),'different external control')
    v['q4']=evaluate(qp,'q4',q['output'],ids)[0]
    for start,(wire,h,log) in zip((0,32),q['parts'],strict=True):
        check(sha256(' '.join(map(str,ids[start:start+32,:64].ravel())).encode()).hexdigest()==wire,'unmatched Q4 tokens')
        check_placement({},33,bound_bytes(qp/f'part{start}.stderr',log,1<<20).decode())
        if raw:
            fp=qp/f'part{start}.f32';check(fp.stat().st_size==32*64*32000*4 and sha256_file(fp)==h,'raw Q4 hash')
            mat=np.memmap(fp,dtype='<f4',mode='r',shape=(32,64,32000))
            check(np.allclose(token_losses(mat,ids[start:start+32,1:]),v['q4'][start:start+32],rtol=0,atol=1e-12),'raw Q4 NLL')
    mean={k:float(z[:,16:].mean()) for k,z in v.items()}
    for k in ARMS:deltas[k]=dict(vs_cheap=contrast(v[k],v[ARMS[0]]),vs_q4=contrast(v[k],v['q4']))
    return dict(ppl={k:float(np.exp(z)) for k,z in mean.items()},deltas=deltas,targets=3072,windows=64,
                predictor_warranted=decision(deltas['priv-both']['vs_cheap']),applied_bytes=32*sum(QUOTA)*LEAF,
                down_witness_overlap=overlaps,max_sampled_group_sse_relative_error=max(checks),
                interaction_nll=mean['priv-both']-mean['priv-up']-mean['priv-down']+mean[ARMS[0]])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','split_screen','panel'):p.add_argument(n,type=Path)
    p.add_argument('--raw',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    result=json.dumps(audit(a.root,a.split_screen,a.panel,a.raw),sort_keys=True,indent=2,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(result+'\n')
    print(result)
