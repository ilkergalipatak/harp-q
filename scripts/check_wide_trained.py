"""Untimed first-block Mistral operands; compare the resident and JIT paths with NumPy."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from budget_scope import save
from embedding_row_pilot import WEIGHTS,require
from harpq.integrity import sha256_file
from harpq.mistral_spec import PROMPT_IDS
from harpq.repaired_envelope import PACKAGE,DEMAND_TABLE
from harpq.resident_w4 import SHAPES
from packet_clock import check_builds,library

NAMES=('model.layers.0.self_attn.q_proj','model.layers.0.mlp.up_proj','model.layers.0.mlp.down_proj')
BUILD='52f041d5320004ab2e7dd0789a9afd9a453ced55'


def trace_kernels(kernels,rows):
    require(len(kernels)==8 and len({r[-2:] for r in kernels})==1,'missing launches or multiple CUDA contexts')
    for i,(name,gx,gy,gz,bx,by,bz,device,pid,ctx) in enumerate(kernels):
        expected=('WideResidentW4Kernel',rows//4) if i==2 else ('ProgressiveGemvKernel',rows)
        require((name,gx)==expected and (gy,gz,bx,by,bz,device)==(1,1,256,1,1,0) and pid>0 and ctx>0,
                'different prefix, launch, device or geometry')


def observed(probe,rows,cols,raw,d):
    from export_w4_trace import report_file
    d.mkdir(mode=0o700)
    # Separate binary inference I/O from profiler diagnostics. The private,
    # single-matrix packet scratch is removed on both success and failure.
    with TemporaryDirectory(dir=d) as scratch:
        data=Path(scratch)/'operands';data.write_bytes(raw)
        with (d/'profile.log').open('x') as log:
            subprocess.run(['nsys','profile','--trace=cuda','--sample=none','--cpuctxsw=none',
                '--capture-range=cudaProfilerApi','--capture-range-end=stop','-o',str(d/'capture'),
                '/bin/bash','-c','exec "$1" "$2" "$3" <"$4" >"$5"','harpq',str(probe),str(rows),str(cols),
                str(data),str(d/'out.f32')],stdout=log,stderr=subprocess.STDOUT,check=True)
    dbfile=d/'trace.sqlite'
    with (d/'export.log').open('x') as log:
        subprocess.run(['nsys','export','--type','sqlite','--output',str(dbfile),str(report_file(d))],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    with closing(sqlite3.connect(dbfile.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        kernels=db.execute('''select s.value,gridX,gridY,gridZ,blockX,blockY,blockZ,deviceId,globalPid,contextId
            from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id order by k.start''').fetchall()
    trace_kernels(kernels,rows)
    return (d/'out.f32').read_bytes(),sha256_file(dbfile)


def score(gpu,gold,packet):
    require(gold.ndim==2 and gold.shape[0]==4 and gold.shape[1]>0 and gpu.shape==(4,2,gold.shape[1])
            and packet.shape==(gold.shape[1],) and all(x.dtype==np.float32 and np.isfinite(x).all()
            for x in (gpu,gold,packet)),'invalid trained-matrix output')
    require(np.array_equal(gpu[:,0].view('u4'),gpu[:,1].view('u4')),'aligned/unaligned bits differ')
    require(np.allclose(gpu[:,0],gold,atol=.0002,rtol=.0002) and np.allclose(packet,gold[1],atol=.0002,rtol=.0002)
            and np.allclose(gpu[1,0],packet,atol=.0002,rtol=.0002),'resident, packet or dense output differs')
    return dict(dense_max_abs=np.max(abs(gpu[:,0]-gold),axis=1).tolist(),
                packet_w4_max_abs=float(np.max(abs(gpu[1,0]-packet))))


def operands(lib):
    import torch
    from transformers.cache_utils import DynamicCache
    from harpq.torch_projection import ProjectionSession
    from mistral_mixed_inputs import device_settings
    from run_mistral_pilot import build
    device_settings();pairs={}
    require(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','wrong CUDA device')
    with torch.inference_mode(),ProjectionSession(lib,WEIGHTS/'weights',0,0,reuse_stage_source=True,
             extent_reads=True,trusted_demand_sha256=DEMAND_TABLE) as session:
        net,state,order=build(WEIGHTS,True,session,lib);state.prefix=2;cache=DynamicCache()
        def capture(name):
            def observe(module,args,y):
                require(args[0].is_cuda and y.is_cuda,'non-CUDA activation')
                pairs[name]=tuple(t.reshape(-1).cpu().numpy().copy() for t in (args[0],y))
            return observe
        for j,token in enumerate(PROMPT_IDS):
            if j+1==len(PROMPT_IDS):
                for name in NAMES:net.get_submodule(name).register_forward_hook(capture(name))
            x=net.model.embed_tokens(torch.tensor([[token]],device='cuda'));pos=torch.tensor([[j]],device='cuda')
            state.names.clear();state.counts.clear()
            net.model.layers[0](x,past_key_value=cache,use_cache=True,position_ids=pos,cache_position=pos.view(-1),
                                position_embeddings=net.model.rotary_emb(x,pos))
            require(state.names==order[:7] and cache.get_seq_length()==j+1 and cache.key_cache[0].is_cuda
                    and not state.counts['fallback_projections'],'wrong first block, precision or KV')
    return pairs


def run(panel,matched,probe,out):
    from harpq.chunk_codec import reassemble_chunks
    from harpq.chunk_container import ChunkedContainerReader
    from harpq.mistral_packing import native_checksum
    require(not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
            text=True).strip(),'GPU in use')
    check_builds(matched);lib=library(matched,'generic')
    require(sha256_file(WEIGHTS/'receipt.json')==PACKAGE and (panel/'source').read_text().strip()==BUILD
            and 'HARPQ_WIDE_RESIDENT_W4:BOOL=ON' in (panel/'build/CMakeCache.txt').read_text().splitlines()
            and set(json.loads((panel/'audit.json').read_bytes()))=={f'{r}x{k}' for r,k in SHAPES},
            'wrong model or no completed specialized timing panel')
    out.mkdir(mode=0o700);pairs=operands(lib);reports={}
    with ChunkedContainerReader(WEIGHTS/'weights',checksum=native_checksum(lib),trusted_demand_sha256=DEMAND_TABLE) as reader:
        for name,(rows,cols) in zip(NAMES,SHAPES,strict=True):
            x,packet=pairs[name];layout=reader.layout(name)
            require(layout.original_shape==(rows,cols) and layout.stage_count==4 and layout.group_size==128 and
                    x.shape==(cols,) and x.dtype==np.float32 and np.isfinite(x).all(),'wrong trained operands')
            m=reassemble_chunks(layout,{(s,c):reader.read_chunk(name,s,c) for s in range(4)
                                         for c in range(layout.chunk_count)},prefix=4)
            raw=b''.join([x.tobytes(),*(v.tobytes() for s in m.stages for v in (s.packed_codes,s.scales))])
            outbytes,trace=observed(probe,rows,cols,raw,out/f'{rows}x{cols}')
            gpu=np.frombuffer(outbytes,dtype='<f4').reshape(4,2,rows)
            gold=np.stack([m.dequantize(p)@x for p in (1,2,3,4)])
            reports[name]=dict(shape=[rows,cols],input=sha256(x.tobytes()).hexdigest(),
                               operands=sha256(raw).hexdigest(),output=sha256(outbytes).hexdigest(),sqlite=trace,
                               **score(gpu,gold,packet))
            del m,raw
    save(out/'summary.json',dict(panel=sha256_file(panel/'audit.json'),probe=sha256_file(probe),package=PACKAGE,
                  ids=PROMPT_IDS,matrices=reports))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('panel','matched','probe','out'):p.add_argument(key,type=Path)
    a=p.parse_args();run(a.panel,a.matched,a.probe,a.out)
