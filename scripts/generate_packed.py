"""Offline, greedy text generation from the two verified HARP-Q model packages."""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path

import torch
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache
from harpq.integrity import sha256_file
from harpq.demand_cli import opening_options,repaired_opening_options,verify_history_profile
from harpq.embedding_rows import generator_rows,MISTRAL_INDEX
from harpq.direct_head import generator_head,check_head_profile,MISTRAL_HEAD_PROBE
from harpq.mistral_quality import RECEIPT_SHA
from harpq.mistral_spec import TOKENIZER_FILES
from harpq.prompt_windows import prompt_windows
from harpq.packet_budget import cache_limits
from harpq.request_stream import serve_prompts
from harpq.request_cohort import generate_cohort
from harpq.forward_read_limit import ForwardReadLimit,LayerReadLimit,check_layer_profile
from harpq.mlp_read_limit import DownReadLimit,check_down_profile
from harpq.history_lookup import stream_verified
from harpq.streamed_tinyllama import PilotModel
from harpq.torch_projection import ProjectionSession
from mistral_mixed_inputs import device_settings
from run_mistral_pilot import build,read
from run_packet_prefill import TINY_RECEIPT


def checked_placement(a,cohort):
    second=getattr(a,'second_stage_ram',False)
    if getattr(a,'redistribute_mlp_w6',False) or getattr(a,'second_stage_ram',False):check_down_profile(a,cohort)
    if getattr(a,'stream_output_head',None) is not None:check_head_profile(a,cohort,bounded_history=second)
    if getattr(a,'spread_w6_layers',False):check_layer_profile(a,cohort=cohort)
    budget,gpu,ram=cache_limits(a.budget,getattr(a,'cache_mib',None))
    if getattr(a,'history_verify',False) and not second:  # joint history is validated by check_down_profile
        verify_history_profile(model=a.model,prefix=a.prefix,cohort=cohort,
            limit=getattr(a,'aligned_read_budget_bytes',None),eligible=getattr(a,'eligible_prefixes',None),
            caches=(gpu,ram),compact=getattr(a,'compact_ram',False),extent=getattr(a,'extent_reads',False),
            pin=getattr(a,'trusted_demand_sha256',None))
    return budget,gpu,ram


@contextmanager
def open_generator(a, *, cohort=False, observe_forward=None):
    if observe_forward is not None and cohort:
        raise ValueError('single-request score observer cannot inspect a cohort')
    budget,gpu,ram=checked_placement(a,cohort)
    mistral=a.model in ('mistral','mistral-repaired')
    root=a.assets/('full' if mistral else 'prepared')
    extent=getattr(a,'extent_reads',False)
    receipt=sha256_file(root/'receipt.json');pin=getattr(a,'trusted_demand_sha256',None)
    opening=(repaired_opening_options(receipt,pin,extent) if a.model=='mistral-repaired' else
             opening_options(receipt,RECEIPT_SHA if mistral else TINY_RECEIPT,pin,extent,repaired=mistral))
    opening_meta=dict(opening='demand',**opening) if opening else {}
    r=read(root/'receipt.json')
    hashes=r['tokenizer_sha256'] if mistral else r['model_files']
    config_hash=r['config_sha256'] if mistral else hashes['config.json']
    if (sha256_file(root/'config.json')!=config_hash or sha256_file(root/'weights/manifest.json')!=r['manifest_sha256']
            or any(sha256_file(root/n)!=hashes[n] for n in TOKENIZER_FILES)):
        raise ValueError('model config, tokenizer or weight manifest changed')
    tokenizer=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    limit=min(a.context_limit,read(root/'config.json')['max_position_embeddings'])
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    device_settings()
    io_limit=getattr(a,'aligned_read_budget_bytes',None)
    verify=getattr(a,'history_verify',False)
    second=getattr(a,'second_stage_ram',False)
    if verify and tokenizer.eos_token_id!=2:raise ValueError('history verification requires the pinned EOS')
    def policy():
        if getattr(a,'redistribute_mlp_w6',False):return DownReadLimit(io_limit,receipt,second_ram=second)
        if spread:return LayerReadLimit(io_limit,net.model.layers,stage_bytes)
        return None if io_limit is None else ForwardReadLimit(io_limit,a.eligible_prefixes)
    def precision(p):
        if p is None:return dict(prefix=a.prefix)
        return dict(aligned_read_budget_bytes=p.limit,eligible_prefixes=list(sorted(p.prefixes)),read_steps=p.steps,
                    **({'precision_policy':'redistribute_mlp_w6'} if isinstance(p,DownReadLimit) else {}))
    compact=getattr(a,'compact_ram',False)
    spread=getattr(a,'spread_w6_layers',False)
    if spread:
        from harpq.mistral_mixed import stage_costs
        stage_bytes=stage_costs(read(root/'weights/manifest.json')['matrices'])[0][2]
    with torch.inference_mode(), generator_rows(getattr(a,'embedding_row_index',None),a.model,cohort,root,
                                                read_limit=io_limit,verify=verify,bounded_history=second) as store, \
            generator_head(getattr(a,'stream_output_head',None)) as head, \
            ProjectionSession(a.library,root/'weights',gpu,ram,
                                                   selective_base=bool(gpu or ram),compact_ram=compact,
                                                   reuse_stage_source=extent or getattr(a,'reuse_stage_source',False),
                                                   extent_reads=extent,second_ram=second,**opening) as session:
        if mistral: net,state,order=build(root,True,session,a.library,embedding_store=store,head_store=head)
        else:
            state=PilotModel(root,session);net,order=state.net,state.order
        state.prefill=True;state.prefix=a.prefix
        if cohort:
            def infer_many(texts,emit):
                if not 1<=len(texts)<=8 or any(not isinstance(t,str) or not t.strip() for t in texts):
                    raise ValueError('cohort mode requires one to eight nonempty prompts')
                ids=[tokenizer.encode(t,add_special_tokens=True,truncation=False) for t in texts]
                traffic={k:Counter() for k in ('prompt','decode')}
                reads=policy()
                def observe(phase,members,position,logits,cache):
                    traffic[phase].update(state.counts)
                outputs=generate_cohort(net,state,order,ids,width=a.cohort_width,prompt_rows=a.prompt_rows,
                                        new_tokens=a.max_new_tokens,limit=limit,eos=tokenizer.eos_token_id,
                                        emit=emit,observe=observe,read_policy=reads)
                return dict(event='cohort_done',model=a.model,**precision(reads),**opening_meta,cohort_width=a.cohort_width,
                            **({'direct_source':'extent'} if extent else {}),
                            cache_mib=[gpu>>20,ram>>20],traffic={k:dict(c) for k,c in traffic.items()},
                            requests=[dict(request=i,prompt_tokens=len(ids[i]),token_ids=t,
                                           continuation=tokenizer.decode(t,skip_special_tokens=True))
                                      for i,t in enumerate(outputs)])
            yield infer_many
            return
        def infer(text,on_token):
            if head is not None:head_h2d_start=net.lm_head.h2d_bytes
            if store is not None:row_start,h2d_start=store.payload_bytes,net.model.embed_tokens.h2d_bytes
            ids=tokenizer.encode(text,add_special_tokens=True,truncation=False)
            spans=prompt_windows(len(ids),a.prompt_rows,a.max_new_tokens,limit)
            # Cache weights across requests, never another prompt's attention history.
            cache=DynamicCache();position=0;can_draft=True
            reads=policy()
            tokens=[];totals={k:Counter() for k in ('prompt','decode')}
            def forward(x,phase,*,all_decisions=False):
                nonlocal position,can_draft
                state.names.clear();state.counts.clear()
                def evaluate():return net(input_ids=x,past_key_values=cache,use_cache=True)
                if reads is None:result=evaluate()
                else:
                    ticket=store.request(x.reshape(-1).tolist()) if store is not None else None
                    result=reads.run(session,state,phase,(0,),x.shape[1],evaluate,row_request=ticket,
                                     head_request=head.request() if head is not None else None)
                position+=x.shape[1]
                if (result.past_key_values is not cache or cache.get_seq_length()!=position or
                        state.names!=order or not result.logits.is_cuda):
                    raise RuntimeError('incomplete streamed forward')
                if observe_forward is not None:observe_forward(x,result.logits)
                totals[phase].update(state.counts)
                if verify and state.counts.get('fallback_projections',0):
                    can_draft=False
                    if all_decisions and x.shape[1]>1:return None
                if verify and reads is not None and x.shape[1]>1 and all_decisions and not reads.stable_for_draft(session):
                    raise RuntimeError('read admission changed inside a verified decode group')
                if all_decisions:return result.logits[0].argmax(-1).tolist()
                return result.logits[:,-1].argmax(dim=-1,keepdim=True)
            prompt=torch.tensor([ids],device='cuda')
            for lo,hi in spans: nxt=forward(prompt[:,lo:hi],'prompt')
            evidence={}
            if verify:
                def crop(length):
                    nonlocal position
                    if length>position:raise RuntimeError('cannot extend unverified KV')
                    cache.crop(length)
                    tensors=(*cache.key_cache,*cache.value_cache)
                    if (cache.get_seq_length()!=length or cache._seen_tokens!=length or len(tensors)!=64 or
                            any(t.shape!=(1,8,length,128) or t.device!=prompt.device for t in tensors)):
                        raise RuntimeError('incorrect committed GPU KV')
                    position=length
                def advance(ids):return forward(torch.tensor([ids],device=prompt.device),'decode',all_decisions=True)
                def allowed():return can_draft and (reads is None or reads.stable_for_draft(session))
                tokens,stats=stream_verified(ids,nxt.item(),a.max_new_tokens,advance,crop,on_token,allowed)
                evidence['history_verify']=stats
            else:
                for i in range(a.max_new_tokens):
                    if i:nxt=forward(nxt,'decode')
                    token=nxt.item();tokens.append(token);on_token(token)
                    if token==tokenizer.eos_token_id:break
            if store is not None:
                evidence['embedding_rows']=dict(index_sha256=MISTRAL_INDEX,payload_bytes=store.payload_bytes-row_start,
                    h2d_bytes=net.model.embed_tokens.h2d_bytes-h2d_start,resident_table_bytes=0)
                if reads is not None:
                    evidence['embedding_rows']['aligned_submitted_bytes']=sum(s['row_io']['charged'] for s in reads.steps)
            if head is not None:
                evidence['output_head']=dict(probe_sha256=MISTRAL_HEAD_PROBE,open_header_bytes=4096,
                    h2d_bytes=net.lm_head.h2d_bytes-head_h2d_start,resident_matrix_bytes=0,
                    aligned_submitted_bytes=sum(s['head_io']['charged'] for s in reads.steps),
                    gpu_weight_scratch_bytes=3*head.slab_bytes)
            return dict(model=a.model,**precision(reads),**opening_meta,budget=budget,prompt_tokens=len(ids),
                        **({'cache_mib':[gpu>>20,ram>>20]} if budget=='custom' else {}),
                        **({'ram_layout':'compact'} if compact else {}),**({'second_stage_ram':True} if second else {}),
                        **({'direct_source':'extent'} if extent else
                           {'direct_source':'stage'} if getattr(a,'reuse_stage_source',False) else {}),
                        **evidence,prompt_groups=[hi-lo for lo,hi in spans],token_ids=tokens,
                        continuation=tokenizer.decode(tokens,skip_special_tokens=True),
                        traffic={k:dict(v) for k,v in totals.items()})
        yield infer


def generate(a):
    """Single-request interface retained for callers of the original pilot."""
    out=[]
    serve_prompts([a.prompt],lambda:open_generator(a),out.append,stream=False)
    return out[0]


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=('tiny','mistral','mistral-repaired'),required=True)
    parser.add_argument('--assets',type=Path,required=True,help='pilot root containing prepared/ or full/')
    parser.add_argument('--library',type=Path,required=True)
    parser.add_argument('--prompt',action='append',required=True,help='repeat for independent prompts in one session')
    parser.add_argument('--stream',action='store_true',help='flush token IDs and request summaries as NDJSON')
    parser.add_argument('--history-verify',action='store_true',
                        help='verify past-text proposals on repaired Mistral; with second-stage RAM, the joint read budget must allow a stable precision for 1–4 rows')
    parser.add_argument('--cohort-width',type=int,choices=range(1,9),
                        help='opt in: share each weight packet across independent equal-length requests')
    precision_group=parser.add_mutually_exclusive_group()
    precision_group.add_argument('--prefix',type=int,choices=range(1,5),help='fixed ordered 2-bit stages (default 2)')
    precision_group.add_argument('--aligned-read-budget-bytes',type=int,help='cap on aligned weight reads per full forward, excluding model open')
    parser.add_argument('--eligible-prefixes',nargs='+',type=int,choices=range(1,5),
                        help='eligible uniform admission levels under the byte cap; see optional W6 policies')
    w6_policy=parser.add_mutually_exclusive_group()
    w6_policy.add_argument('--spread-w6-layers',action='store_true',
                        help='experimental: spend remaining W4 read budget on complete W6 Mistral layers')
    w6_policy.add_argument('--redistribute-mlp-w6',action='store_true',
                           help='experimental repaired Mistral: only when full W6 fits, use gate W4, up W6, down W8')
    parser.add_argument('--prompt-rows',type=int,choices=range(1,9),default=8)
    placement=parser.add_mutually_exclusive_group()
    parser.add_argument('--compact-ram',action='store_true',help='store selected base packets in variable-size RAM slots')
    parser.add_argument('--second-stage-ram',action='store_true',
                        help='opt in with --redistribute-mlp-w6: keep verified W4 packets in remaining compact RAM')
    parser.add_argument('--reuse-stage-source',action='store_true',help='reuse the direct file/queue on misses within a projection stage')
    parser.add_argument('--extent-reads',action='store_true',
                        help='reuse the stage source and read up to four contiguous misses (1 MiB pinned staging)')
    parser.add_argument('--trusted-demand-sha256',help='external digest of a sealed physical-packet table; requires --extent-reads')
    parser.add_argument('--embedding-row-index',type=Path,help='single-stream repaired Mistral: fetch input rows only; with a read limit, reserve their O_DIRECT bytes before selecting precision')
    parser.add_argument('--stream-output-head',type=Path,metavar='SEALED_DIR',
                        help='read the exact BF16 vocabulary matrix in verified slabs within the same forward budget')
    placement.add_argument('--budget',choices=('zero','split'),help='packet-cache preset (default: split)')
    placement.add_argument('--cache-mib',nargs=2,type=int,metavar=('GPU','RAM'),
                           help='independent packet retention in MiB per tier (0..4096), not whole-process memory')
    parser.add_argument('--max-new-tokens',type=int,default=4)
    parser.add_argument('--context-limit',type=int,default=256,
                        help='maximum input positions including decode; active KV stays on GPU')
    args=parser.parse_args()
    if args.prefix is None:args.prefix=2
    if args.history_verify or args.spread_w6_layers or args.redistribute_mlp_w6 or args.second_stage_ram or args.stream_output_head is not None:
        try:checked_placement(args,args.cohort_width is not None)
        except ValueError as exc:parser.error(str(exc))
    if (args.aligned_read_budget_bytes is None)!=(args.eligible_prefixes is None):
        parser.error('supply the aligned weight budget and eligible prefixes together')
    if args.eligible_prefixes:
        try:ForwardReadLimit(args.aligned_read_budget_bytes,args.eligible_prefixes)
        except ValueError as exc:parser.error(str(exc))
    def publish(event):
        print(json.dumps(event,ensure_ascii=False,allow_nan=False),flush=True)
    if args.cohort_width is None:
        serve_prompts(args.prompt,lambda:open_generator(args),publish,stream=args.stream)
    else:
        positions=Counter()
        def emit(request,token):
            positions[request]+=1
            if args.stream:publish(dict(event='token',request=request,position=positions[request],id=token))
        with open_generator(args,cohort=True) as infer_many:publish(infer_many(args.prompt,emit))
