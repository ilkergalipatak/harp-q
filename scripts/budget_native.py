"""Isolated Mistral W6 worker. Sixteen provided IDs in, four greedy IDs out; keep KV on CUDA."""
import json
import sys
import time
from pathlib import Path

from budget_scope import witness, read_bytes
from harpq.history_lookup import bounded_draft, verify_greedy


def profile_opening_allowed(opening,sustained):
    return not sustained and opening in ({'--opening-fast'},{'--opening-demand'})


def trace_source_metadata(source_modes,sources,trace,library):
    from harpq.integrity import sha256_file
    meta={'library':sha256_file(library)} if source_modes or trace else {}
    if source_modes:meta.update(source_opens=sources,source_mode=next(iter(source_modes)))
    if trace:meta['capture']='uncapped-first-decode-forward'
    return meta


def run():
    root,library,out=map(Path,sys.argv[1:4])
    gpu_mib,ram_mib,launch=map(int,sys.argv[4:7])
    flags=sys.argv[7:];compact='--compact-ram' in flags;profile='--phases' in flags
    trace='--uncapped-decode-trace' in flags
    sustained='--sustained' in flags
    verify='--history-verify' in flags
    adaptive='--read-limit-pilot' in flags
    repaired='--repaired-study' in flags
    opening=set(flags)&{'--opening-demand','--opening-eager','--opening-fast'}
    teachers=set(flags)&{'--teacher-w4','--teacher-adaptive'}
    workers=set(flags)&{'--auth-serial','--auth-helper'}
    teacher=next(iter(teachers),None)
    source_modes=set(flags)&{'--packet-sources','--stage-sources','--extent-sources'}
    fast_serial=sustained and opening=={'--opening-fast'} and workers=={'--auth-serial'}
    if ((verify and not (sustained and repaired and workers=={'--auth-helper'})) or
            len(workers)>1 or (workers and ((opening!={'--opening-demand'} and not fast_serial) or profile))
            or len(opening)>1 or (opening and not repaired) or len(teachers)>1 or (teacher and (adaptive or sustained or trace or profile)) or
            (repaired and (not adaptive or not compact or source_modes!={'--extent-sources'} or teacher or trace
                           or (profile and not profile_opening_allowed(opening,sustained))
                           or (sustained and opening not in ({'--opening-fast'},{'--opening-demand'})))) or
            len(set(flags))!=len(flags) or set(flags)-workers-opening-source_modes-teachers-{'--compact-ram','--phases','--uncapped-decode-trace','--sustained','--history-verify','--read-limit-pilot','--repaired-study'} or (trace and profile) or len(source_modes)>1):
        raise ValueError('unknown or conflicting worker flags')
    # Independent CUDA activity capture, never admissible as a capped timing observation.
    probe=None if trace else witness()
    import numpy as np
    import torch
    from transformers.cache_utils import DynamicCache
    from harpq.integrity import sha256_file
    from harpq.mistral_quality import RECEIPT_SHA
    from harpq.repaired_envelope import PACKAGE, DEMAND_TABLE
    from harpq.packet_budget import cache_limits
    from harpq.forward_read_limit import ForwardReadLimit
    from harpq.read_budget_quality import teacher_span
    from harpq.torch_projection import ProjectionSession
    from mistral_mixed_inputs import device_settings
    from run_mistral_pilot import build,save

    ids=list(map(int,sys.stdin.read().split()))
    receipt=PACKAGE if repaired else RECEIPT_SHA
    if len(ids)!=(19 if teacher else 16) or min(ids)<0 or max(ids)>=32000 or sha256_file(root/'receipt.json')!=receipt:
        raise ValueError('invalid offline package or prompt')
    _,gpu,ram=cache_limits(None,[gpu_mib,ram_mib])
    device_settings()
    session_type=ProjectionSession
    if profile:
        from phase_session import PhaseSession
        session_type=PhaseSession
    open_start=time.monotonic_ns();open_io=read_bytes() if opening else 0
    with torch.inference_mode(), session_type(library,root/'weights',gpu,ram,selective_base=True,compact_ram=compact,
                                             reuse_stage_source=bool(source_modes-{'--packet-sources'}),
                                             **({'trusted_demand_sha256':DEMAND_TABLE} if '--opening-demand' in opening else {}),
                                             **({'extent_reads':True} if '--extent-sources' in flags else {})) as session:
        open_ns=time.monotonic_ns()-open_start
        opening_fields=dict(opening=next(iter(opening))[10:],session_ns=open_ns,
                            session_read_bytes=read_bytes()-open_io) if opening else {}
        if opening:
            import ctypes
            fn=getattr(session.lib,'hq_eager_pack_hash',None)
            if fn is not None:
                fn.argtypes=[];fn.restype=ctypes.c_char_p
                opening_fields['pack_hash_backend']=fn().decode('ascii')
            backend=opening_fields.get('pack_hash_backend')
            if (('--opening-fast' in opening and backend!='openssl') or
                    ('--opening-eager' in opening and backend not in (None,'portable'))):
                raise ValueError('native pack hash does not match the requested control')
        net,state,order=build(root,True,session,library)
        state.prefix=3;state.prefill=True
        cache=DynamicCache();x=torch.tensor([ids],device='cuda');raw=[];steps=[];events=[]
        groups=[];sources=[];phases=[];torch.cuda.synchronize();ready=time.monotonic_ns();io=[read_bytes()]
        kv_trace=[];occupancy=[]
        policy=ForwardReadLimit(4<<30,[2] if teacher=='--teacher-w4' else [2,3]) if adaptive or teacher else None
        block_reads=[];parallel_groups=[]
        history=list(ids);verification=[]
        if sustained and net.config.eos_token_id!=2:raise ValueError('unexpected Mistral EOS')
        for i in range(33 if sustained else 5):
            if verify and i>=2:
                draft=bounded_draft(history,32-len(events))
                z=torch.tensor([[history[-1],*draft]],device=x.device)
            else:z=x[:,teacher_span(i)] if teacher else (x[:,8*i:8*(i+1)] if i<2 else nxt)
            before_kv=cache.get_seq_length() if verify else None
            state.names.clear();state.counts.clear()
            if trace and i==2:
                torch.cuda.synchronize()
                torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
            def evaluate():return net(input_ids=z,past_key_values=cache,use_cache=True)
            if policy:
                before=read_bytes()
                r=policy.run(session,state,'prompt' if i<2 else 'decode',(0,),z.shape[1],evaluate)
                block_reads.append(read_bytes()-before)
            else:r=evaluate()
            if trace and i==2:
                torch.cuda.synchronize()
                torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStop())
            if (state.names!=order or len(order)!=224 or r.past_key_values is not cache
                    or cache.get_seq_length()!=(before_kv+z.shape[1] if verify else (8 if i==0 else 15+i))
                    or not r.logits.is_cuda):
                raise ValueError('incomplete model or KV')
            steps.append(dict(state.counts))
            if verify and i>=2:
                target=r.logits[0].argmax(-1).tolist()
                emitted,accepted=verify_greedy(draft,target)
                keep=before_kv+len(emitted)
                cache.crop(keep)
                if cache.get_seq_length()!=keep or cache._seen_tokens!=keep:raise RuntimeError('KV rollback failed')
                verification.append(dict(prior=before_kv,trial=before_kv+len(target),keep=keep,
                                         draft=draft,target=target,emitted=emitted,accepted=accepted))
                raw.append(r.logits[0,:len(emitted)])
                for token in emitted:
                    events.append([len(events),token,launch,ready,time.monotonic_ns()]);io.append(read_bytes())
                    print(*events[-1],flush=True)
                history.extend(emitted)
            else:raw.append(r.logits[0])
            if i and not (verify and i>=2):
                nxt=raw[-1][-1].argmax().reshape(1,1);token=nxt.item();end=time.monotonic_ns()
                events.append([i-1,token,launch,ready,end]);io.append(read_bytes())
                print(*events[-1],flush=True)
                if verify:history.append(token)
            if profile:phases.append(session.finish_step(order))
            if source_modes:sources.append(session.direct_source_opens())
            if '--extent-sources' in flags:groups.append(session.extent_groups())
            if workers:parallel_groups.append(session._source_counter('hq_parallel_auth_groups'))
            if sustained:
                tensors=tuple(cache.key_cache)+tuple(cache.value_cache)
                pos=cache.get_seq_length()
                if len(tensors)!=64 or any(t.shape!=(1,8,pos,128) or t.device!=x.device or t.dtype!=torch.float32 for t in tensors):
                    raise ValueError('KV geometry or placement changed')
                kv_trace.append(sum(t.nbytes for t in tensors));occupancy.append(session.resident_bytes())
                del tensors
                if i and (token==2 or len(events)==32):break
        kv=tuple(cache.key_cache)+tuple(cache.value_cache)
        if len(kv)!=64 or any(z.shape!=(1,8,15+len(events),128) or not z.is_cuda for z in kv):
            raise ValueError('nonresident KV')
        if workers:
            active='--auth-helper' in workers
            if any((b>a)!=active or not 0<=b<=g for a,b,g in zip([0]+parallel_groups[:-1],parallel_groups,groups,strict=True)):
                raise ValueError('wrong execution lane for requested authentication mode')
        np.save(out/'logits.npy',torch.cat(raw).cpu().numpy(),allow_pickle=False)
        if profile:save(out/'phases.json',dict(schema=2 if '--extent-sources' in flags else 1,
                                              clock='steady-host-ns',steps=phases,library=sha256_file(library)))
        save(out/'native.json',dict(probe=probe,ids=ids,events=events,io=io,steps=steps,
             **opening_fields,
             occupied=session.resident_bytes(),native_peaks=dict(state.memory),kv_bytes=sum(z.nbytes for z in kv),
             torch_peak=torch.cuda.max_memory_allocated(),logits=sha256_file(out/'logits.npy'),receipt=receipt,
             **trace_source_metadata(source_modes,sources,trace,library),
             **({'sustained':True,'kv_trace':kv_trace,'occupancy':occupancy} if sustained else {}),
             **({'verification':verification} if verify else {}),
             **({'extent_groups':groups} if groups else {}),
             **({'parallel_auth_groups':parallel_groups} if workers else {}),
             **({'teacher':teacher} if teacher else {}),
             **({'read_steps':policy.steps,'block_reads':block_reads} if policy else {})))


if __name__=='__main__':run()
