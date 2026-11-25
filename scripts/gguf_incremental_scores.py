"""Post-hoc control for batched-score drift: use the exact timed decode shapes, outside timings."""
import argparse
from pathlib import Path
import subprocess
import numpy as np

from audit_compact_budget import bound,read,require
from gguf_response_scores import ORIGINAL,W4
from harpq.cross_engine import MEASURED,incremental_wire,name
from harpq.generation_quality import conditional_choices
from harpq.integrity import sha256_file
from harpq.repaired_envelope import UPPER_IDS,auth32_name
from run_mistral_pilot import save
from score_llama_control import GGUF,Q6

TIMED='b9dc7bad17472aa7c2f49882384fee606932af1355d0fc78dc1dfae193cc21de'
BATCHED='415dec59c8eb77ac14c762bcf6100d4e0fccf78e3769b0b1831abe61a29b6fcc'


def run(a):
    old=read(bound(a.proof/'measured.json',MEASURED))
    base=read(bound(a.proof/'quality.json',W4))
    orig=read(bound(a.proof/'original/checkpoint.json',ORIGINAL))
    timed=read(bound(a.experiment/'timing.json',TIMED));batch=read(bound(a.experiment/'quality.json',BATCHED))
    bound(a.scorer,a.scorer_sha);ids=np.load(bound(a.ids,UPPER_IDS),allow_pickle=False)
    require(batch['measured']==TIMED and orig['experiment']==MEASURED,'wrong input reports')
    if a.mode=='score':a.out.mkdir(mode=0o700)
    arms={}
    for arm,file,h,layers in [('q4','fixtures/q4.gguf',GGUF,14),('q6','mistral-q6_k.gguf',Q6,10)]:
        gguf=bound(a.root/file,h)
        batched=bound(a.experiment/'scores'/(arm+'.f32'),batch['controls'][arm]['raw'])
        ref=np.memmap(batched,dtype='<f4',mode='r',shape=(8,128,32000));out={}
        for i,(mode,row) in enumerate([(s,r) for s in ('common','own') for r in (7,31)]):
            prompt=ids[row,:16].tolist()
            tokens=(old['rows'][auth32_name(row,'helper','A')] if mode=='common' else timed['rows'][name(row,arm,'A')])['tokens']
            raw=a.out/f'{arm}-{mode}-{row}.f32';log=raw.with_suffix('.stderr')
            if a.mode=='score':
                with raw.open('xb') as buf,log.open('xb') as err:
                    subprocess.run([str(a.scorer),str(gguf),str(layers),'quality-stream32'],
                                   input=incremental_wire(prompt,tokens),stdout=buf,stderr=err,check=True)
            err=log.read_text();n=len(tokens)
            require(raw.stat().st_size==n*32000*4 and all(k in err for k in ('CPU_Mapped model buffer','CUDA0 model buffer',
                    'NVIDIA GeForce RTX 4090',f'offloaded {layers}/33 layers to GPU')),'wrong score file or placement')
            z=np.memmap(raw,mode='r',dtype='<f4',shape=(n,32000));choices=z.argmax(1).tolist()
            require(np.isfinite(z).all(),'nonfinite incremental scores')
            bulk=ref[i,15:15+n];other=bulk.argmax(1)
            diffs=(np.asarray(choices)!=other).nonzero()[0]
            v=dict(raw=sha256_file(raw),log=sha256_file(log),positions=n,batched_different_positions=(diffs+1).tolist(),
                   batched_max_abs=float(np.abs(z-bulk).max()))
            if mode=='own':
                v['streamed_matches']=sum(k==t for k,t in zip(choices,tokens,strict=True))
                v['streamed_mismatches']=[j+1 for j,(k,t) in enumerate(zip(choices,tokens,strict=True)) if k!=t]
            else:
                truth=np.load(bound(a.proof/'original'/f'original-{row}.npy',orig['files'][str(row)]),allow_pickle=False)
                c=conditional_choices(z,truth,choices)
                require(c['original_choices']==base['rows'][str(row)]['original_choices'],'wrong original history')
                v.update(matches=c['matches'],mean_kl=c['mean_kl_original_to_quantized_nats'])
            out[f'{mode}-{row}']=v
        arms[arm]=out
    save(a.report,dict(timed=TIMED,batched=BATCHED,scorer=a.scorer_sha,arms=arms))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('score','audit'))
    for k in ('proof','experiment','root','ids','scorer','out','report'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--scorer-sha',required=True);run(p.parse_args())
