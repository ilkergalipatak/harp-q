"""HQRA batch-one clock worker. Emit tokens immediately; audit projection receipts after last emission."""
import argparse
import json
from pathlib import Path
import sys
from time import monotonic_ns
import torch
from transformers.cache_utils import DynamicCache

from anchor_device import DirectEngine,attach_shared
from audit_anchor_confirmation import MANIFEST,check_table
from audit_anchor_decode import QUALITY
from harpq.anchor_allocation import load_table
from harpq.anchor_decode_check import resident_ledger
from harpq.anchor_shared import SHARED
from harpq.anchor_wire import decode_request
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from run_anchor_decode import scope

FUSED='605d7004ac69babb3ef42580c1af3c3be7e13ad455f66d303359e05decfefe9d'
from screen_mistral_gram import LIB


@torch.inference_mode()
def run(a):
    h,prompt,fixed=decode_request(sys.stdin.read(),a.mode)
    scope(a.gib)
    mounts=Path('/proc/self/mountinfo').read_text().splitlines()
    if len(set(a.hidden))!=2 or not all(any(l.split()[4]==str(p) and ' - tmpfs ' in l for l in mounts)
                        and not any(p.iterdir()) for p in a.hidden):raise ValueError('sources not isolated')
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    quality=json.loads(bound_bytes(a.quality,QUALITY,65536));sha=quality['tables']['chosen']
    index=json.loads(bound_bytes(a.packs/'manifest.json',MANIFEST,1<<20))['matrices']
    table=bound_bytes(a.table,sha,224);plan=load_table(index,table)
    if (not quality['verdict']['advance'] or check_table(index,table,4,1)!=quality['bill']
            or sha256_file(a.crc)!=LIB or sha256_file(a.fused)!=FUSED):raise ValueError('unsealed runtime')
    e=DirectEngine(a.packs,index,a.fused,native_checksum(a.crc),plan=plan,gpu_bytes=512<<20,
                   ram_bytes=(384 if a.gib==2 else 2304)<<20,auth_workers=a.auth_workers,
                   fenced_upload=a.fenced_upload,observe_fence=a.fenced_upload and a.score_evidence is not None)
    net,state,order,shared,dev_shared=attach_shared(a.shared,index,e);state.prefix=plan
    cache=DynamicCache();sent=prompt
    probe=None
    if a.profile_warm:
        from anchor_step_probe import StepProbe
        probe=StepProbe(e)
    witness=None
    if a.score_evidence:
        from anchor_score_witness import ScoreWitness
        witness=ScoreWitness(e.reader,a.score_evidence)
    torch.cuda.synchronize();print('READY',monotonic_ns(),flush=True)
    for j in range(h):
        if witness:witness.start()
        if probe and j:probe.start()
        ids=torch.tensor([sent],device='cuda',dtype=torch.int64)
        y=net(input_ids=ids,past_key_values=cache,use_cache=True)
        row=y.logits[0,-1]
        if y.past_key_values is not cache or row.shape!=(32000,) or not torch.isfinite(row).all().item():
            raise ValueError('bad scores or KV')
        token=int(row.argmax().item())  # host-visible result before emitting it
        if probe and j:probe.stop()
        if witness:witness.end(y.logits)
        print('TOKEN',j,sent[-1],token,monotonic_ns(),flush=True)
        if j+1==h:break
        nxt=token if a.mode=='own' else fixed[j]
        if nxt==2:break
        sent=[nxt]
    steps=j+1;kv=tuple(cache.key_cache)+tuple(cache.value_cache)
    if (len(kv)!=64 or not all(t.is_cuda and t.shape==(1,8,16+j,128) and t.dtype==torch.float32 for t in kv)
            or state.names!=order*steps or len(e.history)!=224*steps or len(e.sources)!=len(e.history)):
        raise ValueError('model, graph or KV changed')
    bills=[]
    for i in range(steps):
        cut=slice(224*i,224*(i+1))
        bills.append(resident_ledger(index,plan,order,e.history[cut],e.sources[cut],e.slots,i!=0))
    proof=dict(quality=QUALITY,table=sha,fused=FUSED,manifest=MANIFEST,shared_manifest=SHARED,
               shared=shared,shared_device=dev_shared,kv_bytes=sum(v.nbytes for v in kv),bills=bills)
    if probe:proof['instrumented_steps']=probe.steps
    if witness:proof['score_witness']=witness.steps
    proof['auth_workers']=a.auth_workers
    if a.client_witness is not None:
        import ctypes,os
        if 'HARPQ_ADMISSION_FD' not in os.environ:raise ValueError('missing parent admission channel')
        if ctypes.CDLL(str(a.client_witness.resolve())).hq_client_witness():raise RuntimeError('model client witness failed')
    e.close()
    proof['fenced_upload']=a.fenced_upload
    proof['packet_allocations']=[e.reader.raw.nbytes,e.host.nbytes,e.device.nbytes,
                                 e.pools['ram'].nbytes,e.pools['gpu'].nbytes]
    if e.fence_counts is not None:proof['fence_counts']=e.fence_counts
    with a.proof.open('x') as f:json.dump(proof,f,sort_keys=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('shared','packs','quality','table','crc','fused','proof'):p.add_argument(k,type=Path)
    p.add_argument('gib',type=int,choices=(2,4));p.add_argument('mode',choices=('common','own'))
    p.add_argument('hidden',type=Path,nargs=2)
    p.add_argument('--profile-warm',action='store_true')
    p.add_argument('--auth-workers',type=int,choices=(1,4),default=1)
    p.add_argument('--fenced-upload',action='store_true',help='release pinned staging at first reuse')
    p.add_argument('--client-witness',type=Path,help='post-token Linux client admission library')
    p.add_argument('--score-evidence',type=Path,help='untimed evidence only: directory for all FP32 score rows')
    run(p.parse_args())
