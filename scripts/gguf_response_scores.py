"""Untimed hybrid replay: own timed choices, plus distributions on common HARP-generated histories."""
import argparse
from pathlib import Path
import subprocess
import numpy as np

from audit_compact_budget import bound,read,require
from harpq.cross_engine import DRIVER,MEASURED,name,score_panel
from harpq.generation_quality import conditional_choices
from harpq.integrity import sha256_file
from harpq.repaired_envelope import UPPER_IDS,auth32_name
from run_mistral_pilot import save
from score_llama_control import GGUF,Q6

ORIGINAL='0c4ca1e0dfc38fc0ef462b15352e5a6d14aa43c52cf9b3710ceeb2c18cfd1c56'
W4='2623869eb352c7c03b04e58595efca54cbfb00aeec020f9cc4b8ca0cafff8dbe'


def run(a):
    old=read(bound(a.proof/'measured.json',MEASURED))
    base=read(bound(a.proof/'quality.json',W4))
    orig=read(bound(a.proof/'original/checkpoint.json',ORIGINAL))
    timed=read(bound(a.timing,a.sha256));ids=np.load(bound(a.ids,UPPER_IDS),allow_pickle=False)
    require(timed['harp']==MEASURED and timed['driver']==DRIVER and timed['ids']==UPPER_IDS and
            base['checkpoint']==ORIGINAL and orig['experiment']==MEASURED,'different reference')
    bound(a.control,DRIVER);ids=ids.tolist()
    if a.mode=='score':a.output.mkdir(mode=0o700)
    reports={}
    for arm,f,h,layers in [('q4','fixtures/q4.gguf',GGUF,14),('q6','mistral-q6_k.gguf',Q6,10)]:
        bound(a.root/f,h);hist=[]
        for engine in ('native',arm):
            for row in (7,31):
                tokens=(old['rows'][auth32_name(row,'helper','A')] if engine=='native' else
                        timed['rows'][name(row,arm,'A')])['tokens']
                hist.append((ids[row][:16],tokens))
        panel,lens=score_panel(hist);raw=a.output/(arm+'.f32');log=a.output/(arm+'.stderr')
        if a.mode=='score':
            with raw.open('xb') as buf,log.open('xb') as err:
                subprocess.run([str(a.control),str(a.root/f),str(layers),'quality'],stdout=buf,stderr=err,
                               input=' '.join(str(t) for seq in panel for t in seq).encode(),check=True)
        err=log.read_text()
        require(raw.stat().st_size==8*128*32000*4 and f'offloaded {layers}/33 layers to GPU' in err and
                all(tag in err for tag in ('NVIDIA GeForce RTX 4090','CPU_Mapped model buffer','CUDA0 model buffer')),
                'wrong score width, row count, or device placement')
        scores=np.memmap(raw,mode='r',dtype='<f4',shape=(8,128,32000))
        out={}
        for i,(row,n,(_,tokens)) in enumerate(zip((7,31,7,31),lens,hist,strict=True)):
            z=scores[i,:n]
            require(np.isfinite(z).all() and np.array_equal(z,scores[i+4,:n]),'prefix depends on future padding')
            q=z[15:];choices=q.argmax(-1).tolist()
            if i<2:
                origfile=a.proof/'original'/f'original-{row}.npy'
                source=np.load(bound(origfile,orig['files'][str(row)]),allow_pickle=False)
                c=conditional_choices(q,source,choices)
                require(c['original_choices']==base['rows'][str(row)]['original_choices'] and
                        tokens==base['rows'][str(row)]['tokens'],'different checkpoint/history')
                out[str(row)]=dict(common_original_matches=c['matches'],common_positions=len(tokens),
                                   common_kl_nats=c['mean_kl_original_to_quantized_nats'],
                                   common_first_mismatch=c['first_different_token'])
            else:
                out[str(row)].update(own_argmax_matches=sum(x==y for x,y in zip(tokens,choices,strict=True)),
                                     own_positions=len(tokens),own_first_mismatch=next(
                                         (k for k,(x,y) in enumerate(zip(tokens,choices),1) if x!=y),None))
        reports[arm]=dict(rows=out,raw=sha256_file(raw),stderr=sha256_file(log))
    save(a.report,dict(measured=a.sha256,original=ORIGINAL,w4=W4,driver=DRIVER,controls=reports))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('score','audit'))
    for k in ('ids','timing','proof','output','control','root','report'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--sha256',required=True);run(p.parse_args())
