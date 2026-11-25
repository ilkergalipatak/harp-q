"""Single fresh-process Mistral W4 prefix trajectory; fixed IDs, GPU KV, no dense weight load."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def worker(a):
    import numpy as np
    import torch
    from transformers.cache_utils import DynamicCache
    from harpq.integrity import sha256_file
    from harpq.mistral_quality import RECEIPT_SHA
    from harpq.scaling import checkpoint_table
    from harpq.torch_projection import ProjectionSession
    from mistral_mixed_inputs import device_settings
    from run_mistral_pilot import build, save
    from run_mistral_signal import input_ids

    root = a.assets/'full'
    if sha256_file(root/'receipt.json') != RECEIPT_SHA:
        raise ValueError('unexpected offline package')
    ids = input_ids(a.signal, 'fit')[0, :128].copy()
    device_settings()
    cap = 256 << 20
    steps, logits, decode, tokens = [], [], [], []
    a.output.mkdir(mode=0o700)
    with torch.inference_mode(), ProjectionSession(a.library, root/'weights', cap, cap,
                                                   selective_base=True) as session:
        net, state, order = build(root, True, session, a.library)
        state.prefill, state.prefix = a.width > 1, 2
        cache = DynamicCache()
        x = torch.from_numpy(ids[None]).cuda()
        if session.resident_bytes() != (0,0) or len(order) != 224:
            raise ValueError('expected cold model and all projections')
        def forward(z, pos):
            state.names.clear()
            state.counts.clear()
            result = net(input_ids=z, past_key_values=cache, use_cache=True)
            y = result.logits[0]
            if (state.names != order or result.past_key_values is not cache or
                    cache.get_seq_length() != pos or y.shape != (z.shape[1],32000) or
                    y.dtype != torch.float32 or not y.is_cuda):
                raise RuntimeError('incomplete causal forward')
            logits.append(y)
            return y
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        ready = time.monotonic_ns()
        for i in range(0,128,a.width):
            length = i+a.width
            y = forward(x[:,i:length], length)
            checkpoint = length in (16,32,64,128)
            if checkpoint:
                nxt = y[-1].argmax().reshape(1,1)
                token = nxt.item()
            else:
                torch.cuda.synchronize()
                token = None
            end = time.monotonic_ns()
            steps.append(dict(rows=a.width,end_ns=end,token=token,counts=dict(state.counts)))
            if checkpoint:
                print(json.dumps(dict(length=length,id=token,launch_s=(end-a.launch_ns)/1e9)),flush=True)
        tokens.append(token)
        for i in range(3):
            nxt = forward(nxt,129+i)[-1].argmax().reshape(1,1)
            tokens.append(nxt.item())
            decode.append(dict(end_ns=time.monotonic_ns(),counts=dict(state.counts)))
        kv = tuple(cache.key_cache)+tuple(cache.value_cache)
        if len(kv)!=64 or any(z.shape!=(1,8,131,128) or not z.is_cuda for z in kv):
            raise RuntimeError('expected resident GPU KV')
        peak = torch.cuda.max_memory_allocated()
        np.save(a.output/'logits.npy',torch.cat(logits).cpu().numpy(),allow_pickle=False)
        report=dict(width=a.width,ids=ids.tolist(),receipt=RECEIPT_SHA,library=sha256_file(a.library),
                    logits=sha256_file(a.output/'logits.npy'),steps=steps,decode=decode,tokens=tokens,
                    launch_ns=a.launch_ns,ready_ns=ready,checkpoints=checkpoint_table(a.launch_ns,ready,steps,width=a.width),
                    torch_peak=peak,native_peaks=dict(state.memory),occupied=session.resident_bytes(),
                    device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda)
        save(a.output/'report.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('assets','signal','library','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--width',choices=(1,8),required=True,type=int)
    p.add_argument('--launch-ns',type=int,help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.launch_ns is None:
        # Same host monotonic clock: includes child exec/imports and all package/session setup.
        subprocess.run([sys.executable,*sys.argv,'--launch-ns',str(time.monotonic_ns())],check=True)
    else:
        worker(a)
