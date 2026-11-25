"""Replay Mistral W4 evidence: exact packet constraints, complete CPU losses and native logits."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from harpq.group_balance import CAL_SHA
from harpq.integrity import sha256_file
from harpq.mistral_quality import RECEIPT_SHA,token_losses
from harpq.mistral_spec import names
from harpq.quantization import unpack_2bit
from harpq.read_budget_quality import paired_gate
from mistral_w4_balance import load_pair,require
from harpq.mistral_packing import native_checksum
from run_mistral_pilot import read,save
from run_mistral_quality import OriginalWeights


def scalar_group(source,c1,c2,s1,s2):
    from math import fsum
    err=[float(w)-(int(i)*s1+int(j)*s2) for w,i,j in zip(source,c1,c2,strict=True)]
    steps=round(fsum(err)/s2) if s2 else 0
    direction=1 if steps>0 else -1
    legal=[i for i,c in enumerate(c2) if -2<=int(c)+direction<=1]
    by_cost=sorted(legal,key=lambda i:((err[i]-direction*s2)**2-err[i]**2,i))
    result=c2.copy();result[by_cost[:abs(steps)]]+=direction
    return result


def matrices(a,record):
    crc=native_checksum(a.library)
    r=read(a.pilot/'full/receipt.json');parts=record['parts']
    require(parts.keys()==names(True)[0]==r['parts'].keys(),'missing projection')
    vals=unpack_2bit(np.arange(256,dtype='u1'),1024).reshape(256,4)
    diff=abs(vals[:,None,:]-vals[None,:,:]);count=(diff>0).sum(axis=-1).astype('u1')
    illegal=diff.max(axis=-1)>1
    changed=weights=aligned=0
    energy=np.zeros((2,2),dtype='f8')  # fixed scalar-check groups only: (sum error)^2 and element SSE
    with ExitStack() as stack:
        src=OriginalWeights(a.pilot/'assets',stack)
        for n,v in parts.items():
            old=a.pilot/'parts'/n;new=a.root/'parts'/n
            require(sha256_file(old/'manifest.json')==r['parts'][n] and
                    sha256_file(new/'manifest.json')==v['manifest'],'wrong projection manifest')
            qo,qn=(load_pair(path,n,crc) for path in (old,new))
            x,y=(q.stages[1].packed_codes for q in (qo,qn))
            require(qo.original_shape==qn.original_shape and np.array_equal(qo.stages[0].packed_codes,qn.stages[0].packed_codes)
                    and all(np.array_equal(s.scales.view('u2'),t.scales.view('u2')) for s,t in zip(qo.stages,qn.stages,strict=True))
                    and not illegal[x,y].any() and int(count[x,y].sum())==v['changed'],'different base, scales or illegal moves')
            h,w=qo.original_shape;weights+=h*w;changed+=v['changed']
            am,bm=(read(p/'manifest.json') for p in (old,new))
            pa,pb=({s['name']:s for s in m['packs']} for m in (am,bm))
            require(set(pb)=={'boot.pack','base.pack','refine-1.pack'} and pa['base.pack']==pb['base.pack']
                    and all(pa[k]['size']==v2['size'] for k,v2 in pb.items())
                    and sum(p['size'] for p in pb.values())==v['aligned'] and v['weights']==h*w,'physical prefix mismatch')
            aligned+=v['aligned'];key=n+'.weight';view=src.files[src.mapping[key]].get_slice(key)
            for i,g in [(0,0),(h//2,w//256),(h-1,w//128-1)]:
                def group(stage):
                    b=stage.packed_codes.reshape(h,-1)[i,g*32:(g+1)*32]
                    return unpack_2bit(b,128),float(stage.scales[i//128,g,i%128,0])
                c1,s1=group(qo.stages[0]);c2,s2=group(qo.stages[1])
                w0=view[i:i+1,g*128:(g+1)*128].double().numpy()[0]
                expected=scalar_group(w0,c1,c2,s1,s2)
                actual=group(qn.stages[1])[0]
                require(np.array_equal(actual,expected),'independent rounding check failed: '+n)
                errs=[w0-(c1.astype('f8')*s1+c.astype('f8')*s2) for c in (c2,actual)]
                require(abs(errs[1].sum())<=abs(errs[0].sum())+1e-12,'group DC error increased')
                energy+=np.array([[z.sum()**2,z@z] for z in errs])
    return dict(matrices=len(parts),weights=weights,changed=changed,aligned=aligned,scalar_groups=3*len(parts),
                sampled_dc_squared=energy[:,0].tolist(),sampled_squared_error=energy[:,1].tolist())


def audit(a):
    d=a.root;receipt=d/'parts/receipt.json'
    require(sha256_file(receipt)==a.receipt_sha and sha256_file(a.ids)==CAL_SHA and
            sha256_file(a.pilot/'full/receipt.json')==RECEIPT_SHA,'wrong evidence inputs')
    record=read(receipt);require(record['model']==RECEIPT_SHA and record['method']=='group-sum-one-move-v1','wrong fit')
    labels=np.load(a.ids,allow_pickle=False)[:,1:];losses={};reports={};scores={}
    for arm in ('w4','balanced','native'):
        folder=d/arm;r=read(folder/'report.json');reports[arm]=sha256_file(folder/'report.json')
        require(r['mode']==arm and r['calls']==224 and r['ids']==CAL_SHA and r['receipt']==RECEIPT_SHA and
                r['device']=='NVIDIA GeForce RTX 4090' and r['lib']==sha256_file(a.library)
                and (arm=='w4' or r['candidate']==a.receipt_sha),'unbound model run')
        p=folder/'logits.npy';require(sha256_file(p)==r['logits'],'bad logits hash')
        scores[arm]=np.load(p,mmap_mode='r',allow_pickle=False)
        if arm=='native':continue
        require(scores[arm].shape==(32,64,32000),'missing logits')
        loss=token_losses(scores[arm],labels);p=folder/'nll.npy'
        gpu=np.load(p,allow_pickle=False)
        require(sha256_file(p)==r['nll'] and gpu.shape==loss.shape and
                np.allclose(gpu,loss,atol=2e-5,rtol=2e-5),'GPU/CPU loss mismatch')
        losses[arm]=loss
    got,ref=scores['native'],scores['balanced'][:1,:4]
    require(got.dtype==np.float32 and got.shape==ref.shape and np.allclose(got,ref,atol=.002,rtol=.002)
            and np.array_equal(got.argmax(-1),ref.argmax(-1)),'JIT does not reproduce candidate')
    packs=matrices(a,record);io=r['io']
    require(io['ssd_physical']==packs['aligned'] and io['requests']==io['chunks']==23552 and
            io['gpu_hits']==io['ram_hits']==0 and r['kv_bytes']==32*2*8*4*128*4,'different JIT evidence')
    result=dict(gate=paired_gate(losses['w4'],losses['balanced']),ppl={k:float(np.exp(v.mean())) for k,v in losses.items()},
                nll={k:float(v.mean()) for k,v in losses.items()},receipt=a.receipt_sha,ids=CAL_SHA,library=r['lib'],
                reports=reports,packs=packs,native_max_abs=float(abs(got-ref).max()),io=io,kv_bytes=r['kv_bytes'])
    if a.with_controls:
        from score_llama_control import GGUF
        data={}
        for arm in ('original','q4_k_m'):
            folder=d/arm;rp=folder/'report.json';row=read(rp)
            require(row['ids']==CAL_SHA and row['mode']==arm,'supplemental input mismatch')
            if arm=='original':
                path=folder/'logits.npy'
                require(row['calls']==224 and row['lib']==result['library'] and row['receipt']==RECEIPT_SHA and
                        row['device']=='NVIDIA GeForce RTX 4090','wrong original')
                y=np.load(path,mmap_mode='r',allow_pickle=False)
            else:
                path=folder/'logits.f32';log=folder/'stderr'
                require(row['gguf']==GGUF and row['exe']=='e21a6a6f35624a85a7734f4976e0a2beb774262a113ffad292b6c43e7d789c2c'
                        and sha256_file(log)==row['stderr'] and 'offloaded 33/33 layers to GPU' in log.read_text()
                        and path.stat().st_size==32*64*32000*4,'wrong conventional reference')
                y=np.memmap(path,dtype='<f4',mode='r',shape=(32,64,32000))
            require(sha256_file(path)==row['logits'] and y.shape==(32,64,32000),'unbound reference logits')
            v=token_losses(y,labels);avg=float(v.mean());ppl=float(np.exp(avg))
            if arm=='original':
                npy=folder/'nll.npy'
                require(sha256_file(npy)==row['nll'] and np.allclose(np.load(npy,allow_pickle=False),v,atol=2e-5,rtol=2e-5),
                        'original score mismatch')
            else:require(row['nll']==avg and row['ppl']==ppl and row['windows']==v.mean(1).tolist(),'GGUF score mismatch')
            data[arm]=dict(nll=avg,ppl=ppl,report=sha256_file(rp))
        result['posthoc_calibration_controls']=data
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--receipt-sha',required=True)
    p.add_argument('--with-controls',action='store_true')
    for k in ('pilot','library','root','ids','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();r=audit(a);save(a.out,r);print(r['ppl'],r['gate']['mean_delta'],r['gate']['wins'],r['gate']['pass'])
