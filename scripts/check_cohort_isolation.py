"""Two TinyLlama histories, all prefixes, row permutation and early-finish compaction."""
import argparse
import os
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
from audit_compact_budget import require,scored
from audit_packet_prefill import GOLD
from harpq.integrity import sha256_file
from harpq.request_cohort import generate_cohort
from harpq.streamed_tinyllama import PilotModel
from harpq.torch_projection import ProjectionSession
from mistral_mixed_inputs import device_settings
from run_mistral_pilot import save
from run_packet_prefill import TINY_RECEIPT


def run(a):
    root=a.tiny/'prepared'
    require(sha256_file(root/'receipt.json')==TINY_RECEIPT,'wrong TinyLlama package')
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
    prompts=[tok.encode(text) for text in ('The sky is','The sun is')]
    require([len(v) for v in prompts]==[4,4] and prompts[0]!=prompts[1] and tok.eos_token_id==2,'wrong fixtures')
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';device_settings()
    report={}
    with torch.inference_mode(),ProjectionSession(a.library,root/'weights',0,0,reuse_stage_source=True) as session:
        state=PilotModel(root,session);state.prefill=True
        def collect(ids,width,eos):
            traces=[];rows=[[] for _ in ids]
            def observe(phase,members,pos,y,cache):
                tensors=tuple(cache.key_cache)+tuple(cache.value_cache)
                require(len(tensors)==44 and all(t.is_cuda and t.dtype==torch.float32 and
                        t.shape==(len(members),4,pos,64) for t in tensors),'Tiny KV shape or placement')
                traces.append(list(members))
                for i,member in enumerate(members):rows[member].append(y[i].cpu().numpy())
            seq=generate_cohort(state.net,state,state.order,ids,width=width,prompt_rows=8,new_tokens=4,
                                limit=32,eos=eos,emit=lambda r,t:None,observe=observe)
            return seq,[np.concatenate(v) for v in rows],traces
        def check(actual,expected):
            seq,ys,_=actual;tokens,refs,_=expected
            require(seq==tokens,'greedy stream crossed histories')
            err=[]
            for y,ref in zip(ys,refs,strict=True):
                require(y.shape==ref.shape and np.allclose(y,ref,atol=.002,rtol=.002) and
                        np.array_equal(y.argmax(-1),ref.argmax(-1)),'Tiny row isolation failure')
                err.append(float(np.abs(y-ref).max()))
            return err
        for prefix in (1,2,3,4):
            state.prefix=prefix
            solo=collect(prompts,1,2);joint=collect(prompts,2,2)
            report[str(prefix)]=dict(tokens=joint[0],max_abs=check(joint,solo),members=joint[2])
            if prefix==2:
                y=joint[1][0];gold=scored(a.tiny/'oracle/1-2-reference.npy',GOLD['tiny'],(7,32000))
                require(np.allclose(y,gold,atol=.002,rtol=.002) and
                        np.array_equal(y.argmax(-1),gold.argmax(-1)),'existing dense W4 mismatch')
                report['dense_w4_max_abs']=float(np.abs(y-gold).max())
                swapped=collect(prompts[::-1],2,2)
                report['reversed']=check(swapped,(solo[0][::-1],solo[1][::-1],None))
                wide=collect(prompts*4,8,2)
                report['width_eight']=check(wide,(solo[0]*4,solo[1]*4,None))
                ragged=[prompts[0],prompts[1][:-1],prompts[1]]
                uneven=collect(ragged,2,2)
                require([0,2] in uneven[2] and [1] in uneven[2] and
                        all(m in ([0,2],[1],[0],[2]) for m in uneven[2]),'ragged prompts mixed or padded')
                report['mixed_lengths']=check(uneven,collect(ragged,1,2))
                for gone in (0,1):
                    # Deliberately inject a known first-token stop for this test only.
                    stop=solo[0][gone][0];other=1-gone
                    require(stop!=solo[0][other][0],'fixture needs a survivor')
                    short=collect(prompts,2,stop)
                    expected=[t[:t.index(stop)+1] if stop in t else t for t in solo[0]]
                    refs=[ref[:3+len(t)] for ref,t in zip(solo[1],expected,strict=True)]
                    require(short[2]==[[0,1]]+[[other]]*(len(expected[other])-1),'completed request still executed')
                    report['stop_row_'+str(gone)]=dict(stop=stop,members=short[2],max_abs=check(short,(expected,refs,None)))
    save(a.output,dict(library=sha256_file(a.library),receipt=TINY_RECEIPT,device=torch.cuda.get_device_name(),
                       prompts=prompts,cases=report))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('tiny','library','output'):p.add_argument('--'+k,required=True,type=Path)
    run(p.parse_args())
