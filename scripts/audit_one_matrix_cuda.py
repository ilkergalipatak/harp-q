"""Independently check case 8 against the pre-existing TinyLlama resident and streaming runs."""
import argparse
import json
from pathlib import Path

import numpy as np

from harpq.device_projection_evidence import checked_file
from harpq.integrity import sha256_file
from harpq.streamed_protocol import PROMPTS, compare, schedule


def read(path): return json.loads(path.read_text())


def audit(baseline, candidate):
    name='0-mixed-reference'
    orig=baseline/'oracle'
    streamed=baseline/'stream'
    old_logits=checked_file(orig/(name+'.npy'),'108ca17df932b2504378ae12501096b6c8a4a84f9e8569609c98e424e3d0ace3')
    stream_logits=checked_file(streamed/'0-mixed-bounded.npy','fc5cc077dfb42643f22167ad799e69c01d4fdb3ab65f306878d2fb31afd26551')
    environment=read(candidate/(name+'.environment.json'))
    if (environment['prepared_receipt_sha256']!='fd459ae0521f91a8a41ae5ef6cf206d79faa0c01701a295f47c4ccda2fb9a47e'
            or environment['bridge_sha256'] is not None or environment['oracle_storage']['layout']!='one-matrix'
            or environment['oracle_storage']['gpu_dense_weight_bytes']!=5632*2048*4):
        raise ValueError('not the pinned one-matrix reference')
    old=read(orig/(name+'.json')); new=read(candidate/(name+'.json'))
    stream=read(streamed/'0-mixed-bounded.json')
    x=np.load(candidate/(name+'.npy'),allow_pickle=False)
    dense=compare(np.load(old_logits,allow_pickle=False),x,old['tokens'],new['tokens'],PROMPTS[0])
    native=compare(x,np.load(stream_logits,allow_pickle=False),new['tokens'],stream['tokens'],PROMPTS[0])
    digest=sha256_file(candidate/(name+'.npy'))
    if digest!=sha256_file(old_logits): raise ValueError('expected bit-identical resident-reference logits')
    if (new['prompt']!=list(PROMPTS[0]) or new['mode']!='reference' or new['case']!=[0,'mixed','reference']
            or [(v['prefix'],v['projections'],v['kv_bytes']) for v in new['steps']]
            !=[(p,154,45056*(i+1)) for i,p in enumerate(schedule(PROMPTS[0],'mixed'))]):
        raise ValueError('wrong KV, prefix history, or projection coverage')
    peak=new['memory']['torch_allocated']
    if not 524656640+5632*2048*4 <= peak < 1024**3 < old['memory']['torch_allocated']:
        raise ValueError('reference failed the TinyLlama live CUDA allocation gate')
    return dict(logits_sha256=digest,tokens=new['tokens'],resident_max_abs=dense['max_abs'],
                native_max_abs=native['max_abs'],oracle_storage=environment['oracle_storage'],
                new_allocated=peak,old_allocated=old['memory']['torch_allocated'],
                new_peak_rss_kib=new['memory']['process_peak_rss_kib'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline',type=Path); p.add_argument('candidate',type=Path)
    a=p.parse_args(); print(json.dumps(audit(a.baseline,a.candidate),sort_keys=True))
