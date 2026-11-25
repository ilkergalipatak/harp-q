"""CPU-only replay of two-model, two-budget packet prefill parity and fresh-process TTFT."""
import argparse
import json
from pathlib import Path
import numpy as np

from harpq.chunk_codec import ChunkLayout
from harpq.integrity import sha256_file
from harpq.mistral_quality import RECEIPT_SHA
from harpq.mistral_spec import PROMPT_IDS
from harpq.prefill_evidence import timing_pairs, verify_packets
from harpq.streamed_protocol import PROMPTS

GOLD = {'mistral':'1be855967387f9c7db62c23afa856c776bf700cfda4da6667996f6915f5b952b',
        'tiny':'bb6cef145cb0f21d9964d6622cea303caa485d285adb155febe9435ae2a4d8e5'}
RECEIPTS = {'mistral':RECEIPT_SHA,'tiny':'fd459ae0521f91a8a41ae5ef6cf206d79faa0c01701a295f47c4ccda2fb9a47e'}


def read(p): return json.loads(p.read_text())


def stage_counts(manifest, calls):
    entries=read(manifest)['matrices']
    if len(entries)!=calls or len({e['id'] for e in entries})!=calls:
        raise ValueError('wrong matrix inventory')
    packets=logical=physical=0
    for e in entries:
        layout=ChunkLayout(tuple(e['original_shape']),e['group_size'],e['total_stage_count'],e['chunk_tile_columns'])
        for c in layout.chunks():
            packets+=2;logical+=2*c.logical_bytes;physical+=2*c.physical_bytes
    return packets,logical,physical,max(e['original_shape'][0] for e in entries)


def audit(a):
    results={}
    for model,assets in [('tiny',a.tiny),('mistral',a.mistral)]:
        is_m=model=='mistral'
        root=assets/('full' if is_m else 'prepared')
        ref=assets/('model-ref/logits.npy' if is_m else 'oracle/1-2-reference.npy')
        receipt=root/'receipt.json'
        if sha256_file(ref)!=GOLD[model] or sha256_file(receipt)!=RECEIPTS[model]:
            raise ValueError('wrong model or independent oracle')
        manifest=root/'weights/manifest.json'
        r=read(receipt)
        if sha256_file(manifest)!=r['manifest_sha256']:
            raise ValueError('wrong catalog')
        calls=224 if is_m else 154
        packets,logical,physical,rows=stage_counts(manifest,calls)
        gold=np.load(ref,allow_pickle=False); choices=gold.argmax(-1)
        if gold.shape!=(7,32000) or not np.isfinite(gold).all():raise ValueError('bad reference')
        for budget in ('zero','split'):
            k=model+'-'+budget;arms={};errors={}
            for mode in ('serial','group'):
                d=a.root/(k+'-'+mode);u=read(d/'report.json')
                arm_lib=a.old_library if mode=='serial' else a.library
                cap=0 if budget=='zero' else 256<<20
                if ((u['model'],u['mode'],u['budget'],u['ttft_s'])!=(model,mode,budget,None) or
                        u['receipt']!=RECEIPTS[model] or u['library']!=sha256_file(arm_lib) or
                        u['prompt']!=list(PROMPT_IDS if is_m else PROMPTS[1]) or
                        u['logits']!=sha256_file(d/'logits.npy') or u['tokens']!=choices[3:].tolist()):
                    raise ValueError('wrong scored run: '+str(d))
                y=np.load(d/'logits.npy',allow_pickle=False)
                if (y.dtype!=np.float32 or y.shape!=gold.shape or not np.isfinite(y).all() or
                        not np.array_equal(y.argmax(-1),choices) or not np.allclose(y,gold,atol=.002,rtol=.002)):
                    raise ValueError('full-model prefill parity failed')
                c=u['steps'][0]['counts']; m=u['native_peaks']; t=4 if mode=='group' else 1
                if ((c['requests'],c['ssd_logical'],c['weight_h2d'],c['ssd_physical'],c['status_d2h'],
                     c['gpu_hits'],c['ram_hits'])!=(packets,logical,logical,physical,4*(calls+packets),0,0)
                    or (m['gpu_reserved'],m['ram_reserved'],m['device_workspace'])!=(cap,cap,4*(t*(2*rows+128)+1))
                    or any(v>cap for v in u['occupied'])):
                    raise ValueError('unexpected cold traversal or activation workspace')
                errors[mode]=float(np.abs(y-gold).max())
                arms[mode]=u
            scores=verify_packets(arms['serial']['steps'],arms['group']['steps'],calls)
            results[k]=dict(**scores,max_abs=errors,tokens=choices[3:].tolist(),
                            peak_bytes={m:arms[m]['native_peaks']['device_workspace'] for m in arms})
            if is_m and budget=='split' and a.timing:
                times={m:[] for m in arms}
                for i in range(3):
                    for mode in times:
                        t=read((a.times_root or a.root)/f'time-{i}-{mode}'/'report.json')
                        nominal=arms[mode]
                        if (any(t[f]!=nominal[f] for f in ('model','mode','budget','library','receipt','prompt','device','torch','cuda'))
                                or t['logits'] is not None or t['tokens']!=nominal['tokens'][:1]
                                or t['steps']!=[s for s in nominal['steps'] if s['phase']=='prompt']):
                            raise ValueError('timing not on the correctness path')
                        times[mode].append(t['ttft_s'])
                results[k]['timing']=timing_pairs(times['serial'],times['group'])
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','tiny','mistral','library','old-library','output'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--timing',action='store_true')
    p.add_argument('--times-root',type=Path,help='separate fresh timing sweep, correctness evidence unchanged')
    a=p.parse_args(); v=audit(a)
    with a.output.open('x') as f: json.dump(v,f,sort_keys=True,allow_nan=False)
    for k,r in v.items(): print(k,r['max_abs'],r.get('timing',{}),flush=True)
