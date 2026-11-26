"""Geometry and independent call expectations for the first Mixtral decoder layer."""
from .routed_experts import expected_calls

BASE='model.layers.0.'
MOE=BASE+'block_sparse_moe.'
ATTN=tuple(BASE+'self_attn.'+c+'_proj' for c in 'qkvo')
SHARED=(BASE+'input_layernorm',BASE+'post_attention_layernorm',MOE+'gate')
TOKEN_IDS=(1,415,7212,349)  # Fixed IDs, not a claim about an unverified tokenizer.


def expert_names(e):
    if type(e) is not int or not 0<=e<8:raise ValueError('invalid expert')
    return tuple(MOE+f'experts.{e}.w{w}' for w in (1,2,3))


def block_layout(h,f,n,k):
    if (any(type(v) is not int or v<=0 for v in (h,f,n,k)) or h%n or n%k
            or (h*k//n)%128 or h%128 or f%128 or (h//n)%2):
        raise ValueError('unaligned or invalid GQA geometry')
    s=dict(zip(ATTN,[(h,h),(h*k//n,h),(h*k//n,h),(h,h)],strict=True))
    s.update(zip(SHARED,[(h,),(h,),(8,h)],strict=True))
    for e in range(8):s.update(zip(expert_names(e),[(f,h),(h,f),(f,h)],strict=True))
    return s


def checkpoint_calls(routes,*,all_experts=False):
    if not 1<=len(routes)<=8:raise ValueError('expected 1..8 routed positions')
    chosen=expected_calls(routes)
    if all_experts:
        chosen=[(e,w,len(routes)) for e in range(8) for w in ('w1','w3','w2')]
    return [(n,len(routes)) for n in ATTN]+[(MOE+f'experts.{e}.{w}',rows)
                                           for e,w,rows in chosen]


def expect_sessions(previous,routes,protected):
    """Independent two-seat oracle, in HF expert loop order, not descending router score."""
    expected_calls(routes)  # validates all IDs before computing the union
    selected=sorted({e for pair in routes for e in pair})
    pin=selected if protected and len(routes)==1 else []
    lru=list(previous);opens=[]
    for e in selected:
        if e in lru:lru.remove(e)
        else:
            opens.append(e)
            if len(lru)==2:lru.remove(next(v for v in lru if v not in pin))
        lru.append(e)
    return lru,opens


def resident_call(cold,tier):
    """A logical lookup still counts on a hit; only the miss does physical storage I/O."""
    if tier not in ('gpu','ram'):raise ValueError('expected resident tier')
    return {**cold,tier+'_hits':cold['chunks'],'ssd_physical':0,'ssd_logical':0,
            'weight_h2d':0 if tier=='gpu' else cold['weight_h2d']}


def session_opportunity(previous,current):
    """Extra serial open on two successive single-token routes with two HF-ordered seats."""
    expected_calls([previous,current])  # two distinct expert IDs per token, 0..7
    return int(max(current)==min(previous))


def route_geometry(layout):
    """Zero-retention aligned projection reads, not a measured route or a cache lower bound."""
    from math import prod
    from .chunk_codec import plan_chunks
    expert=[layout[n] for n in expert_names(0)]
    if any([layout[n] for n in expert_names(i)]!=expert for i in range(1,8)):
        raise ValueError('route union requires equal expert projection geometry')
    attn=[layout[n] for n in ATTN]
    def stage(shapes):return sum(c.physical_bytes for s in shapes for c in plan_chunks(s).chunks())
    a,e=stage(attn),stage(expert)
    return dict(attention_one_stage=a,expert_one_stage=e,
                active_projection_elements=sum(map(prod,attn))+2*sum(map(prod,expert)),
                w4_per_layer=dict(one_expert_dense_shape=2*(a+e),one_position=2*(a+2*e),
                                  four_identical_routes=2*(a+2*e),four_disjoint_routes=2*(a+8*e)))


def export_sizes(layout):
    """Exact payload forecast; excludes per-container JSON/index and OS allocation metadata."""
    from math import prod
    from .chunk_codec import plan_chunks
    packets=physical=logical=0
    for name,shape in layout.items():
        if name in SHARED:continue
        plan=plan_chunks(shape)
        for c in plan.chunks():
            packets+=4;physical+=4*c.physical_bytes;logical+=4*c.logical_bytes
    return dict(matrices=len(layout)-len(SHARED),packets=packets,aligned_pack_bytes=physical,
                logical_packet_bytes=logical,shared_fp32_bytes=4*(sum(prod(layout[n]) for n in SHARED)+
                                                                 len(TOKEN_IDS)*layout[SHARED[0]][0]))


def compare_block(stream,oracle,source,h,n,k):
    """Kernel parity is a gate. Distance to the unquantized source is descriptive, not parity."""
    import numpy as np
    shapes={'hidden':(4,h),'router':(4,8),'top2':(4,2),'key':(1,k,4,h//n),'value':(1,k,4,h//n)}
    for arm in (stream,oracle,source):
        if (set(arm)!=set(shapes) or any(v.shape!=shapes[name] or not np.isfinite(v).all()
                or v.dtype!=(np.int64 if name=='top2' else np.float32) for name,v in arm.items())):
            raise ValueError('bad hidden, router or KV shapes, dtype or values')
        ranking=np.argsort(-arm['router'],axis=-1,kind='stable')
        chosen=np.take_along_axis(arm['router'],ranking[:,:3],axis=-1)
        if np.any(np.diff(chosen,axis=-1)>=0) or not np.array_equal(arm['top2'],ranking[:,:2]):
            raise ValueError('ambiguous or incorrect routing evidence')
    if not np.array_equal(stream['top2'],oracle['top2']):raise ValueError('router parity failure')
    errors={}
    for name in ('hidden','router','key','value'):
        a,b=stream[name],oracle[name]
        if not np.allclose(a,b,rtol=.002,atol=.002):raise ValueError(name+' parity failure')
        errors[name]=float(np.abs(a-b).max())
    original=source['hidden'].astype('f8');norm=float(np.linalg.norm(original))
    if not norm>0:raise ValueError('degenerate raw reference')
    return dict(max_abs_vs_packed=errors,source_hidden_relative_l2=float(np.linalg.norm(
                oracle['hidden'].astype('f8')-original)/norm),
                source_ordered_top2_rows=int(np.all(oracle['top2']==source['top2'],axis=1).sum()),
                kv_bytes=stream['key'].nbytes+stream['value'].nbytes)
