"""Verify four real CLI tokens per prompt with independent mixed-precision dense attention."""
import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import TOKENIZER_FILES
from harpq.oracle_linear import OneMatrixOracle
from harpq.oracle_weights import PackedOracleWeights
from harpq.streamed_tinyllama import PilotModel
from budget_scope import save
from mistral_mixed_inputs import device_settings
from replay_read_limit import ScheduledDense
from run_packet_prefill import TINY_RECEIPT


@torch.inference_mode()
def run(a):
    root=a.tiny/'prepared'
    cli=json.loads(a.cli.read_text())
    if (sha256_file(root/'receipt.json')!=TINY_RECEIPT or cli['limit']!=537788416
            or cli['library']!=sha256_file(a.library) or [s['prefix'] for s in cli['steps']]!=[2,3,3,3]
            or len(cli['tokens'])!=2 or any(len(x)!=4 for x in cli['tokens'])):
        raise ValueError('unexpected upstream model, CLI run or precision history')
    receipt=json.loads((root/'receipt.json').read_text())
    if any(sha256_file(root/f)!=receipt['model_files'][f] for f in TOKENIZER_FILES):
        raise ValueError('unverified tokenizer')
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';device_settings()
    tokenizer=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    if a.original is None:
        state=PilotModel(root)
        # The native library only verifies payload CRCs here. Neither the native
        # projection nor its attention/KV history are used to obtain the logits.
        weights=PackedOracleWeights(root/'weights',state.shapes,checksum=native_checksum(a.library))
        state.one_matrix=OneMatrixOracle(weights)
        for name in state.order:state.set_layer(name,ScheduledDense(name,state))
        state.check_device()
    else:
        # Separate, unconstrained control process; no downloads, no quantization.
        if any(sha256_file(a.original/f)!=h for f,h in receipt['model_files'].items()):
            raise ValueError('original checkpoint differs from the packet source')
        net=AutoModelForCausalLM.from_pretrained(a.original,local_files_only=True,trust_remote_code=False,
                use_safetensors=True,attn_implementation='eager',torch_dtype=torch.float32).eval().cuda()
    streams=[]
    for text,tokens in zip(('The sky is','The sun is'),cli['tokens'],strict=True):
        ids=tokenizer.encode(text,add_special_tokens=True,truncation=False)
        if len(ids)!=4:raise ValueError('unexpected prompt length')
        if a.original is not None:
            selections=[]
            for _ in range(4):
                logits=net(input_ids=torch.tensor([ids+selections],device='cuda'),use_cache=False).logits[0,-1]
                if not torch.isfinite(logits).all():raise ValueError('nonfinite original model output')
                selections.append(logits.argmax().item())
                if selections[-1]==tokenizer.eos_token_id:break
            streams.append(dict(prompt=text,ids=ids,tokens=selections,continuation=tokenizer.decode(selections),
                                matches_streamed=selections==tokens))
            continue
        state.names.clear();state.dense_spans=[(0,4,2),(4,7,3)]
        y=state.net(input_ids=torch.tensor([ids+tokens[:-1]],device='cuda'),use_cache=False)
        if (y.past_key_values is not None or state.names!=state.order or y.logits.shape!=(1,7,32000)
                or not torch.isfinite(y.logits).all()):
            raise ValueError('incomplete or nonfinite independent dense forward')
        selections=y.logits[0,3:].argmax(-1).tolist()
        if selections!=tokens:raise ValueError(f'dense greedy sequence differs for {text!r}: {selections}')
        streams.append(dict(prompt=text,ids=ids,tokens=selections,continuation=tokenizer.decode(selections)))
    save(a.out,dict(streams=streams,reference='original_fp32' if a.original else 'packed_dense_fp32',
                    cli=sha256_file(a.cli),receipt=TINY_RECEIPT,device=torch.cuda.get_device_name()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('tiny','library','cli','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--original',type=Path,help='instead generate from the original FP32 snapshot in a separate process')
    run(p.parse_args())
