"""Separate fresh process for each prefill mode, model, cache budget and timing sample."""
import argparse
from pathlib import Path
import time
import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from harpq.integrity import sha256_file
from harpq.mistral_quality import RECEIPT_SHA
from harpq.mistral_spec import PROMPT_IDS
from harpq.streamed_protocol import PROMPTS
from harpq.streamed_tinyllama import PilotModel
from harpq.torch_projection import ProjectionSession
from mistral_mixed_inputs import device_settings
from run_mistral_pilot import build, save

TINY_RECEIPT = 'fd459ae0521f91a8a41ae5ef6cf206d79faa0c01701a295f47c4ccda2fb9a47e'


@torch.inference_mode()
def run(a):
    mistral = a.model == 'mistral'
    prompt = PROMPT_IDS if mistral else PROMPTS[1]
    layers, heads, width = (32,8,128) if mistral else (22,4,64)
    root = a.assets/('full' if mistral else 'prepared')
    receipt = sha256_file(root/'receipt.json')
    if receipt != (RECEIPT_SHA if mistral else TINY_RECEIPT):
        raise ValueError('wrong model assets')
    ids = torch.tensor([prompt], device='cuda')
    device_settings()
    cap = 256 << 20 if a.budget == 'split' else 0
    a.output.mkdir(mode=0o700)
    compact=getattr(a,'compact_ram',False)
    reuse=getattr(a,'reuse_stage_source',False)
    with ProjectionSession(a.library, root/'weights', cap, cap, selective_base=bool(cap),compact_ram=compact,
                           reuse_stage_source=reuse) as session:
        if mistral:
            net, state, order = build(root, True, session, a.library)
        else:
            state = PilotModel(root, session)
            net, order = state.net, state.order
        state.prefix = 2
        state.prefill = a.mode == 'group'
        steps, raw, tokens = [], [], []
        cache = DynamicCache()
        if session.resident_bytes() != (0,0):
            raise ValueError('expected cold packet caches')

        def forward(x, phase):
            state.names.clear()
            state.counts.clear()
            y = net(input_ids=x, past_key_values=cache, use_cache=True)
            if y.past_key_values is not cache or state.names != order or len(order) != 7*layers:
                raise ValueError('incomplete causal traversal')
            steps.append(dict(phase=phase, rows=x.shape[1], calls=len(order), counts=dict(state.counts)))
            return y.logits

        def check_history(length):
            kv = tuple(cache.key_cache)+tuple(cache.value_cache)
            if (len(kv) != 2*layers or any(z.shape != (1,heads,length,width) or not z.is_cuda or
                    z.dtype != torch.float32 for z in kv)):
                raise ValueError('incorrect GPU KV')

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for x in ([ids] if state.prefill else ids.split(1, dim=1)):
            y = forward(x, 'prompt')
            if not a.timing: raw.append(y[0].detach())
        next_id = y[:,-1].argmax(dim=-1, keepdim=True)
        tokens.append(next_id.item())
        ttft = time.perf_counter()-start
        check_history(len(prompt))
        if not a.timing:
            for i in range(3):
                y = forward(next_id, 'decode')
                check_history(len(prompt)+1+i)
                raw.append(y[0].detach())
                next_id = y[:,-1].argmax(dim=-1, keepdim=True)
                tokens.append(next_id.item())
            np.save(a.output/'logits.npy', torch.cat(raw).cpu().numpy(), allow_pickle=False)
        out = dict(model=a.model, mode=a.mode, budget=a.budget, tokens=tokens, prompt=list(prompt),
                   steps=steps, native_peaks=dict(state.memory), torch_peak=torch.cuda.max_memory_allocated(),
                   occupied=session.resident_bytes(), receipt=receipt, library=sha256_file(a.library),
                   cuda=torch.version.cuda, torch=torch.__version__, device=torch.cuda.get_device_name(),
                   ttft_s=ttft if a.timing else None, logits=None if a.timing else sha256_file(a.output/'logits.npy'))
        if compact:out['ram_layout']='compact'
        if reuse:out.update(direct_source='stage',source_opens=session.direct_source_opens())
        save(a.output/'report.json',out)
        print(a.model,a.mode,a.budget,tokens, out['ttft_s'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=('mistral','tiny'),required=True)
    p.add_argument('--mode',choices=('serial','group'),required=True)
    p.add_argument('--budget',choices=('zero','split'),required=True)
    for k in ('assets','library','output'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--timing',action='store_true')
    p.add_argument('--compact-ram',action='store_true')
    p.add_argument('--reuse-stage-source',action='store_true')
    run(p.parse_args())
