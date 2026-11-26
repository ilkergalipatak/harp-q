"""Batch-one TinyLlama adapter for the pinned, offline FP32 pilot only."""
from collections import Counter
import json
from pathlib import Path
import torch
from safetensors import safe_open
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
from .device_projection_evidence import CATALOG, checked_file
from .request_cohort import projection_rows


class PacketLinear(torch.nn.Module):
    def __init__(self, name, rows, cols, owner):
        super().__init__()
        self.name,self.rows,self.cols,self.owner=name,rows,cols,owner

    def forward(self, x):
        state=self.owner
        prefill=getattr(state,'prefill',False)
        n=projection_rows(x.shape,self.cols,prefill,getattr(state,'cohort_rows',False))
        if not x.is_contiguous():
            raise ValueError(f'invalid activation view for {self.name}')
        schedule=getattr(state,'matrix_prefixes',None)
        prefix=state.prefix if schedule is None else schedule[self.name]
        if n==1:
            y,c=state.session.project(self.name,x.view(-1),self.rows,prefix)
        else:
            y,c=state.session.project_rows(self.name,x.view(n,self.cols),self.rows,prefix)
        nominal=c['effective']==prefix and not c['stop'] and not c['discarded']
        fallback=prefill and c['stop'] in (1,2) and 1<=c['effective']<prefix
        if (not (nominal or fallback) or c['activation_h2d'] or c['activation_d2h']):
            raise ValueError(f'failed nominal projection {self.name}: {c}')
        if fallback:
            state.counts['fallback_projections']+=1
            state.counts['discarded_chunks']+=c['discarded']
        state.names.append(self.name)
        for k in ('requests','gpu_hits','ram_hits','ssd_physical','ssd_logical','weight_h2d','status_d2h',
                  'gpu_evictions','ram_evictions','chunks'):
            state.counts[k]+=c[k]
        for k in ('gpu_reserved','ram_reserved','host_slot','gpu_slot','device_workspace','host_metadata','bookkeeping'):
            state.memory[k]=max(state.memory[k],c[k])
        return y.view(x.shape[0],x.shape[1],self.rows)


class PilotModel:
    def __init__(self, root, session=None):
        self.session=session
        self.one_matrix=None
        self.counts,self.memory=Counter(),Counter()
        self.names=[]
        info=json.loads((root/'receipt.json').read_text())
        if info['catalog_sha256']!=CATALOG: raise ValueError('wrong source catalog')
        manifest=json.loads(checked_file(root/'weights'/'manifest.json',info['manifest_sha256']).read_text())
        checked_file(root/'config.json',info['model_files']['config.json'])
        cfg=LlamaConfig.from_pretrained(root,local_files_only=True)
        cfg._attn_implementation='eager'
        with torch.device('meta'):
            self.net=LlamaForCausalLM(cfg)
        self.shapes={e['id']:tuple(e['original_shape']) for e in manifest['matrices']}
        self.order=[n for n,m in self.net.named_modules() if isinstance(m,torch.nn.Linear) and n!='lm_head']
        if len(self.order)!=154 or len(self.net.model.layers)!=22 or set(self.order)!=self.shapes.keys():
            raise ValueError('unexpected projections')
        for name in self.order:
            layer=self.net.get_submodule(name)
            if (layer.out_features,layer.in_features)!=self.shapes[name] or layer.bias is not None:
                raise ValueError('unexpected projection geometry')
            if session is not None:
                self.set_layer(name,PacketLinear(name,*self.shapes[name],self))
        shared=info['shared']
        params=dict(self.net.named_parameters())
        expected=set(params)-({n+'.weight' for n in self.order} if session is None else set())
        if expected!=set(shared) or len(shared)!=47: raise ValueError('unexpected shared tensor set')
        for name,s in shared.items():
            parent,key=name.rsplit('.',1)
            with safe_open(checked_file(root/s['file'],s['sha256']),framework='pt') as f:
                w=f.get_tensor(name)
                if w.shape!=params[name].shape or w.dtype!=torch.float32: raise ValueError(name)
                setattr(self.net.get_submodule(parent),key,torch.nn.Parameter(w.cuda(),requires_grad=False))
        self.net.model.rotary_emb=LlamaRotaryEmbedding(config=cfg,device='cuda')
        self.net.eval()
        if session is not None: self.check_device()

    def check_device(self):
        if any(v.device.type!='cuda' or v.dtype!=torch.float32 for v in
               (*self.net.parameters(),*self.net.buffers())): raise ValueError('uninitialized/foreign model tensor')

    def set_layer(self,name,module):
        parent,key=name.rsplit('.',1)
        setattr(self.net.get_submodule(parent),key,module)

    def prepare_dense(self, root, *, one_matrix=False):
        if self.session is not None: raise RuntimeError('dense weights forbidden in streaming')
        if one_matrix:
            from .oracle_weights import PackedOracleWeights
            from .oracle_linear import OneMatrixOracle, OracleLinear
            self.one_matrix=OneMatrixOracle(PackedOracleWeights(root/'weights',self.shapes))
            for name in self.order: self.set_layer(name,OracleLinear(name,self))
            self.check_device()
            return
        from .chunk_codec import reassemble_chunks
        from .chunk_container import ChunkedContainerReader
        from .quantization import dequantize_prefix
        self.dense={2:{},4:{}}
        with ChunkedContainerReader(root/'weights') as reader:
            for n in self.order:
                layout=reader.layout(n)
                q=reassemble_chunks(layout,{(s,c):reader.read_chunk(n,s,c) for s in range(4)
                        for c in range(layout.chunk_count)},prefix=4)
                for p in self.dense:
                    self.dense[p][n]=torch.nn.Parameter(torch.from_numpy(dequantize_prefix(q,p)).cuda(),requires_grad=False)

    def select(self,p):
        if self.session is None and self.one_matrix is None and p!=getattr(self,'prefix',None):
            for n,w in self.dense[p].items(): self.net.get_submodule(n).weight=w
            self.check_device()
        self.prefix=p
