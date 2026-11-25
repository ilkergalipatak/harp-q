"""Offline, greedy text generation from the two verified HARP-Q model packages."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import torch
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache
from harpq.integrity import sha256_file
from harpq.mistral_quality import RECEIPT_SHA
from harpq.mistral_spec import TOKENIZER_FILES
from harpq.prompt_windows import prompt_windows
from harpq.streamed_tinyllama import PilotModel
from harpq.torch_projection import ProjectionSession
from mistral_mixed_inputs import device_settings
from run_mistral_pilot import build,read
from run_packet_prefill import TINY_RECEIPT


@torch.inference_mode()
def generate(a):
    mistral=a.model=='mistral'
    root=a.assets/('full' if mistral else 'prepared')
    if sha256_file(root/'receipt.json')!=(RECEIPT_SHA if mistral else TINY_RECEIPT):
        raise ValueError('expected a verified offline model package')
    r=read(root/'receipt.json')
    hashes=r['tokenizer_sha256'] if mistral else r['model_files']
    config_hash=r['config_sha256'] if mistral else hashes['config.json']
    if (sha256_file(root/'config.json')!=config_hash or sha256_file(root/'weights/manifest.json')!=r['manifest_sha256']
            or any(sha256_file(root/n)!=hashes[n] for n in TOKENIZER_FILES)):
        raise ValueError('model config, tokenizer or weight manifest changed')
    if not a.prompt.strip():raise ValueError('empty prompt')
    tokenizer=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    ids=tokenizer.encode(a.prompt,add_special_tokens=True,truncation=False)
    spans=prompt_windows(len(ids),a.prompt_rows,a.max_new_tokens,
                         min(a.context_limit,read(root/'config.json')['max_position_embeddings']))
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    device_settings()
    cap=256<<20 if a.budget=='split' else 0
    tokens=[];totals={k:Counter() for k in ('prompt','decode')}
    with ProjectionSession(a.library,root/'weights',cap,cap,selective_base=bool(cap)) as session:
        if mistral: net,state,order=build(root,True,session,a.library)
        else:
            state=PilotModel(root,session);net,order=state.net,state.order
        state.prefill=True;state.prefix=a.prefix
        cache=DynamicCache();position=0
        def forward(x,phase):
            nonlocal position
            state.names.clear();state.counts.clear()
            result=net(input_ids=x,past_key_values=cache,use_cache=True)
            position+=x.shape[1]
            if (result.past_key_values is not cache or cache.get_seq_length()!=position or
                    state.names!=order or not result.logits.is_cuda):
                raise RuntimeError('incomplete streamed forward')
            totals[phase].update(state.counts)
            return result.logits[:,-1].argmax(dim=-1,keepdim=True)
        prompt=torch.tensor([ids],device='cuda')
        for lo,hi in spans: nxt=forward(prompt[:,lo:hi],'prompt')
        for i in range(a.max_new_tokens):
            if i:nxt=forward(nxt,'decode')
            token=nxt.item();tokens.append(token)
            if token==tokenizer.eos_token_id:break
    return dict(model=a.model,prefix=a.prefix,budget=a.budget,prompt_tokens=len(ids),
                prompt_groups=[hi-lo for lo,hi in spans],token_ids=tokens,
                continuation=tokenizer.decode(tokens,skip_special_tokens=True),
                traffic={k:dict(v) for k,v in totals.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=('tiny','mistral'),required=True)
    parser.add_argument('--assets',type=Path,required=True,help='pilot root containing prepared/ or full/')
    parser.add_argument('--library',type=Path,required=True)
    parser.add_argument('--prompt',required=True)
    parser.add_argument('--prefix',type=int,choices=range(1,5),default=2,help='number of ordered 2-bit stages')
    parser.add_argument('--prompt-rows',type=int,choices=range(1,9),default=8)
    parser.add_argument('--budget',choices=('zero','split'),default='split')
    parser.add_argument('--max-new-tokens',type=int,default=4)
    parser.add_argument('--context-limit',type=int,default=256,
                        help='maximum input positions including decode; active KV stays on GPU')
    print(json.dumps(generate(parser.parse_args()),ensure_ascii=False,allow_nan=False))
