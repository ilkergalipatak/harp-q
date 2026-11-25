"""Only link a twice-accepted profile to native JIT; never silently substitute an older tier."""
import argparse
from pathlib import Path
import numpy as np
import torch
from audit_mistral_interactions import audit
from check_mistral_mixed_stream import stream_rows
from harpq.integrity import sha256_file
from harpq.mistral_interactions import native_blocks,require_calibration_pass
from mistral_mixed_inputs import device_settings,policies
from run_mistral_interactions import setup
from run_mistral_pilot import read,save


def run(root,prior,pilot,lib,out):
    g=read(root/'gate.json')
    require_calibration_pass(g,sha256_file(root/'search.json'))
    s,c=[read(root/(k+'.json')) for k in ('search','confirm')]
    selected=native_blocks(s['selection']['joint'],g,c)
    if c!=audit(root,prior,'confirm'):raise ValueError('raw evidence does not support the accepted profile')
    ids,modes=setup(root,prior,'confirm');_,cost=policies(prior,pilot)
    if modes['joint']!=selected or cost!=(368,57941184,59310080):raise ValueError('wrong stage plan')
    device_settings()
    gold=np.load(root/'confirm/joint/logits.npy',mmap_mode='r',allow_pickle=False)[[0,31],:4]
    raw,steps=stream_rows(pilot,lib,selected,cost,torch.from_numpy(ids).cuda(),gold)
    out.mkdir(mode=0o700);np.save(out/'logits.npy',raw)
    save(out/'report.json',dict(blocks=selected,steps=steps,max_abs=float(np.max(np.abs(raw-gold))),
         elements=int(raw.size),lib_sha256=sha256_file(lib),confirm_sha256=sha256_file(root/'confirm.json'),
         logits_sha256=sha256_file(out/'logits.npy')))
    print('native accepted pair',selected,'max abs',float(np.max(np.abs(raw-gold))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','prior','pilot','library','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.root,a.prior,a.pilot,a.library,a.output)
