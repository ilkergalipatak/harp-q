"""CPU-only replay; no reserve, model weights or inference required."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_mc1_decode_history import EXE
from audit_qcompact import GPU,MANIFEST,MAP,archive,require,verify_admission
from harpq.down_generation import PACK
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gate_history import FIT
from harpq.mistral_transfer import SCREEN,source,decision,checked_losses,q4_schedule
from harpq.qconfirm import check_placement
from harpq.qlayer import micro_pages
from score_llama_control import GGUF


def audit(work,screen,ledger,pin):
    lines=bound_bytes(ledger,pin,1024).decode().splitlines()
    files={k:h for h,k in (v.split() for v in lines)}
    require(len(lines)==3 and set(files)=={f'{a}/result.json' for a in ('q4','control','fit')})
    wire,labels=source(screen);inputsha=sha256(wire).hexdigest()
    require(bound_bytes(work/'inputs.i32',inputsha,len(wire))==wire)
    ids=np.frombuffer(wire,'<i4').reshape(64,64)
    losses={};worst=0;scopes=set();ranks_checked=0
    for arm in ('q4','control','fit'):
        dest=work/arm;name=f'{arm}/result.json'
        v=json.loads(bound_bytes(work/name,files[name],2<<20))
        require(v['panel']==inputsha and v['gpu']==GPU);rows={}
        if arm=='q4':
            require((v['gguf'],v['exe'])==(GGUF,EXE))
            seen={}
            for j,(r,rec) in enumerate(zip(q4_schedule(),v['periods'],strict=True)):
                verify_admission(GPU,rec['idle'])
                require(rec['row']==r and rec['input']==sha256(' '.join(map(str,ids[r])).encode()).hexdigest())
                check_placement({},33,bound_bytes(dest/f'p{j}.stderr',rec['stderr'],1<<20).decode())
                x=np.frombuffer(bound_bytes(dest/f'p{j}.f32',rec['raw'],64*32000*4),'<f4').reshape(64,32000)
                require(seen.setdefault(r,rec['raw'])==rec['raw'])
                if r not in rows:rows[r],e=checked_losses(x,labels[r]);worst=max(worst,e)
        else:
            verify_admission(GPU,v['idle'])
            require((v['arm'],v['pack'],v['mc1'],v['map'])==(arm,FIT if arm=='fit' else MANIFEST,PACK,MAP)
                    and v['kv']==[[l,i,64] for l in range(32) for i in range(64)]
                    and set(v['archives'])==set(map(str,range(64))) and 0<v['host_peak']<=4<<30
                    and v['scope'].startswith('run-') and v['scope'] not in scopes)
            scopes.add(v['scope'])
            for i in range(64):
                x,c=archive(dest/f'r{i:02}.npz',v['archives'][str(i)],64)
                require(np.array_equal(c,micro_pages(c[...,::8]//8)))
                ranks_checked+=64*32
                rows[i],e=checked_losses(x,labels[i]);worst=max(worst,e)
        require(set(rows)==set(range(64)))
        losses[arm]=np.stack([rows[i] for i in range(64)])
    result=decision(losses['fit'],losses['control'],losses['q4'])
    return dict(result,screen=SCREEN,inputs=inputsha,ledger=pin,records_sha256=files,
                quality_only=True,max_independent_nll_error=worst,page_lists_validated=ranks_checked,
                q4_repeats=2,document_mean_suffix_nll={a:x[:,16:].mean(1).tolist() for a,x in losses.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('work','screen','ledger','out'):p.add_argument(k,type=Path)
    p.add_argument('pin');a=p.parse_args();result=audit(a.work,a.screen,a.ledger,a.pin)
    with a.out.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
