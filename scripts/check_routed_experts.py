"""Offline controlled Mixtral top-2 block: run oracle, stream, then audit (different processes).

Uses eight trained dense Mistral FFNs and a deterministic artificial router. Never a
pretrained Mixtral quality/speed result. Initial pack SHA scan is outside forward I/O.
"""
import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import json
import os

import numpy as np

from harpq.chunk_codec import ChunkLayout
from harpq.integrity import sha256_file
from harpq.mistral_quality import RECEIPT_SHA
from harpq.mixtral_plan import CONFIG_SHA
from harpq.routed_experts import expected_calls, fixture_matrix, split_read_evidence


CASES = [(f'single-w{2*p}',p,[(6,2)]) for p in (1,2,3,4)] + [
    ('mixed',3,[(5,0),(2,1),(1,0),(3,6)]),
    ('wide',3,[(e,(e+1)%8) for e in range(8)]),
    ('overflow',3,[(0,7)]*8+[(3,0)])]
FIELDS = ('effective','stop','discarded','chunks','requests','gpu_hits','ram_hits',
          'ssd_physical','ssd_logical','weight_h2d','activation_h2d','activation_d2h')


def require(ok, message):
    if not ok: raise ValueError(message)


def read(path): return json.loads(path.read_bytes())


def block_bytes():
    return int(dict(row.split(': ') for row in Path('/proc/self/io').read_text().splitlines())['read_bytes'])


def catalog(a):
    receipt = a.full/'receipt.json'
    manifest = a.full/'weights/manifest.json'
    require(sha256_file(receipt)==RECEIPT_SHA and sha256_file(manifest)==read(receipt)['manifest_sha256']
            and sha256_file(a.metadata/'config.json')==CONFIG_SHA, 'wrong fixture sources')
    return {v['id']:ChunkLayout(v['original_shape'],v['group_size'],v['total_stage_count'],
            v['chunk_tile_columns']) for v in read(manifest)['matrices']}


def inputs(i,pairs):
    import torch
    x=torch.randn(len(pairs),4096,generator=torch.Generator().manual_seed(9150+i))
    x[:,:8]=-2
    for row,(a,b) in enumerate(pairs): x[row,a],x[row,b]=4.,2.
    return x.cuda()


class CountedSession:
    def __init__(self, session):
        self.base,self.device,self.calls=session,session.device,[]
        self.block_deltas=[]

    def _record(self,name,width,result):
        y,c=result
        self.calls.append(dict(name=name,rows=width,**{f:c[f] for f in FIELDS}))
        return y,c

    def project(self,name,x,rows,prefix):
        start=block_bytes()
        result=self.base.project(name,x,rows,prefix)
        self.block_deltas.append(block_bytes()-start)
        return self._record(name,1,result)

    def project_rows(self,name,x,rows,prefix):
        start=block_bytes()
        result=self.base.project_rows(name,x,rows,prefix)
        self.block_deltas.append(block_bytes()-start)
        return self._record(name,x.shape[0],result)


def make_router(metadata):
    import torch
    from transformers import MixtralConfig
    from transformers.models.mixtral.modeling_mixtral import MixtralSparseMoeBlock
    cfg=MixtralConfig.from_pretrained(metadata,local_files_only=True)
    require((cfg.hidden_size,cfg.intermediate_size,cfg.num_local_experts,cfg.num_experts_per_tok)==
            (4096,14336,8,2),'unexpected MoE geometry')
    with torch.device('meta'): block=MixtralSparseMoeBlock(cfg)
    gate=torch.zeros(8,4096,device='cuda')
    gate[:,:8]=torch.eye(8,device='cuda')
    block.gate.weight=torch.nn.Parameter(gate,requires_grad=False)
    return block


def bind_experts(block,session,layouts=None):
    from harpq.streamed_expert import RoutedPacketLinear
    st=SimpleNamespace(session=session,prefill=True,prefix=1,names=[],counts=Counter(),memory=Counter())
    for e,expert in enumerate(block.experts):
        for w in ('w1','w2','w3'):
            name=fixture_matrix(e,w)
            shape=tuple(getattr(expert,w).weight.shape)
            if layouts is not None: require(layouts[name].original_shape==shape,'geometry mismatch')
            setattr(expert,w,RoutedPacketLinear(name,*shape,st))
    require([n for n,_ in block.named_parameters()]==['gate.weight'] and
            not list(block.buffers()),'dense expert retained')
    block.eval()
    return st


def stream(a,layouts):
    import torch
    from harpq.torch_projection import ProjectionSession
    block=make_router(a.metadata)
    report={}; before=block_bytes()
    with ProjectionSession(a.library,a.full/'weights',0,0,reuse_stage_source=True) as raw:
        setup_reads=block_bytes()-before
        monitor=CountedSession(raw)
        st=bind_experts(block,monitor,layouts)
        # Preserve first application use separately; /proc/self/io is process-wide.
        for i,(label,p,pairs) in [(0,('first-forward',1,CASES[0][2])),*enumerate(CASES)]:
            x=inputs(i,pairs);st.prefix=p;monitor.calls.clear();st.names.clear();st.counts.clear()
            monitor.block_deltas.clear()
            opens=raw.direct_source_opens();start=block_bytes()
            y,logits=block(x.unsqueeze(0));torch.cuda.synchronize()
            delta=block_bytes()-start
            require(torch.equal(logits,x[:,:8]) and torch.isfinite(y).all().item(),'router or output mismatch')
            routes=logits.topk(2,dim=-1).indices.tolist()
            require(routes==[list(pair) for pair in pairs], 'router disagrees with fixed stimulus')
            np.save(a.output/(label+'.npy'),y[0].cpu().numpy(),allow_pickle=False)
            report[label]=dict(calls=monitor.calls.copy(),routes=routes,block_reads=delta,
                               call_block_reads=monitor.block_deltas.copy(),
                               source_opens=raw.direct_source_opens()-opens,retained=list(raw.resident_bytes()))
    return dict(steps=report,setup_block_reads=setup_reads)


def oracle(a):
    # Independent gated weighted sum on known routes; no native projections or HF routing.
    import torch
    import torch.nn.functional as F
    from harpq.chunk_codec import reassemble_chunks
    from harpq.chunk_container import ChunkedContainerReader
    from harpq.mistral_packing import native_checksum
    from harpq.quantization import dequantize_prefix
    with ChunkedContainerReader(a.full/'weights',checksum=native_checksum(a.library)) as reader:
        for i,(label,p,pairs) in enumerate(CASES):
            x=inputs(i,pairs); y=torch.zeros_like(x)
            coeff=torch.tensor([4.,2.],device='cuda').softmax(0)
            for e in range(8):
                selected=[(j,pair.index(e)) for j,pair in enumerate(pairs) if e in pair]
                if not selected: continue
                ids,ranks=map(list,zip(*selected));v=x[ids]
                def linear(inp,projection):
                    name=f'model.layers.{e}.mlp.{projection}_proj';layout=reader.layout(name)
                    q=reassemble_chunks(layout,{(s,c):reader.read_chunk(name,s,c)
                        for s in range(p) for c in range(layout.chunk_count)},prefix=p)
                    return F.linear(inp,torch.from_numpy(dequantize_prefix(q,p)).cuda())
                z=linear(F.silu(linear(v,'gate'))*linear(v,'up'),'down')
                y[ids]+=z*coeff[ranks,None]
            np.save(a.output/(label+'.npy'),y.cpu().numpy(),allow_pickle=False)
    return {}


def nominal(layout,p):
    chunks=list(layout.chunks());n=len(chunks)*p
    return dict(effective=p,stop=0,discarded=0,chunks=n,requests=n,gpu_hits=0,ram_hits=0,
                ssd_physical=p*sum(c.physical_bytes for c in chunks),
                ssd_logical=p*sum(c.logical_bytes for c in chunks),
                weight_h2d=p*sum(c.logical_bytes for c in chunks),activation_h2d=0,activation_d2h=0)


def audit(a,layouts):
    runs={k:read(a.output.parent/k/'report.json') for k in ('stream','oracle')}
    for k,r in runs.items():
        require(r['mode']==k and r['receipt']==RECEIPT_SHA and r['config']==CONFIG_SHA and
                r['library']==sha256_file(a.library) and r['gpu']=='NVIDIA GeForce RTX 4090','run identity')
    first=runs['stream']['steps']['first-forward']
    twin=runs['stream']['steps']['single-w2']
    require(all(first[k]==twin[k] for k in ('calls','routes','source_opens','retained')) and
            runs['stream']['first_sha']==runs['stream']['arrays']['single-w2'] and
            sha256_file(a.output.parent/'stream/first-forward.npy')==runs['stream']['first_sha'],
            'first-use repeat changed routing, coverage or output')
    first_io=split_read_evidence([c['ssd_physical'] for c in first['calls']],first['call_block_reads'],
                                 first['block_reads'],first=True)
    result={}
    for label,p,pairs in CASES:
        step=runs['stream']['steps'][label];calls=step['calls'];expected=[]
        for e,w,rows in expected_calls(pairs):
            name=fixture_matrix(e,w)
            expected.append(dict(name=name,rows=rows,**nominal(layouts[name],p)))
        aligned=sum(v['ssd_physical'] for v in expected)
        require(calls==expected and step['routes']==[list(v) for v in pairs] and step['retained']==[0,0]
                and step['source_opens']==len(expected)*p,
                f'{label}: routing, cache, source or direct byte coverage')
        split_read_evidence([v['ssd_physical'] for v in expected],step['call_block_reads'],step['block_reads'])
        arrays=[]
        for k in ('stream','oracle'):
            path=a.output.parent/k/(label+'.npy')
            require(sha256_file(path)==runs[k]['arrays'][label],'changed output array')
            arrays.append(np.load(path,allow_pickle=False))
        y,ref=arrays
        require(all(v.shape==(len(pairs),4096) and v.dtype==np.float32 and np.isfinite(v).all()
                    for v in arrays) and np.max(np.abs(ref))>.01 and np.allclose(y,ref,rtol=.002,atol=.002),
                label+': dense oracle mismatch')
        result[label]=dict(rows=len(pairs),experts=sorted({e for pair in pairs for e in pair}),
            calls=len(calls),physical=aligned,h2d=sum(v['weight_h2d'] for v in calls),
            max_abs=float(np.abs(y-ref).max()),stream_sha=runs['stream']['arrays'][label],
            oracle_sha=runs['oracle']['arrays'][label])
    return dict(passed=True,steps=result,first_forward=first_io,
        setup_process_block_reads=runs['stream']['setup_block_reads'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('stream','oracle','audit'))
    for k in ('full','metadata','library','output'): parser.add_argument('--'+k,required=True,type=Path)
    a=parser.parse_args();layouts=catalog(a);a.output.mkdir(mode=0o700)
    if a.mode=='audit':
        data=audit(a,layouts)
    else:
        import torch
        import transformers
        from mistral_mixed_inputs import device_settings
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';device_settings()
        with torch.inference_mode(): data=stream(a,layouts) if a.mode=='stream' else oracle(a)
        if a.mode=='stream': data['first_sha']=sha256_file(a.output/'first-forward.npy')
        data.update(mode=a.mode,receipt=RECEIPT_SHA,config=CONFIG_SHA,library=sha256_file(a.library),
                    gpu=torch.cuda.get_device_name(),torch=torch.__version__,transformers=transformers.__version__,
                    arrays={k:sha256_file(a.output/(k+'.npy')) for k,_,_ in CASES})
    with (a.output/'report.json').open('x') as f: json.dump(data,f,allow_nan=False,sort_keys=True)
    print(a.mode, 'passed' if a.mode=='audit' else 'completed',flush=True)


if __name__=='__main__': main()
