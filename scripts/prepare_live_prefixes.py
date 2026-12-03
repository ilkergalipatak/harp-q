"""Offline: four canonical residual stages of the real BF16 layer, plus independent NumPy targets."""
import ctypes as C
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import numpy as np
from harpq.chunk_container import ChunkedContainerReader,write_chunked_container
from harpq.integrity import sha256_file
from harpq.quantization import quantize_progressive, dequantize_stage, ProgressiveStage, ProgressiveQuantizedMatrix

NAME='model.layers.16.mlp.down_proj'
SHARD='9742cb4764964155b7a5f35eefad651f590006091ddeb536863d6c5865cca1b9'


def main():
    shard=Path(os.environ['ORIG'])
    assert shard.stat().st_size==9942981696 and sha256_file(shard)==SHARD
    ref=Path(os.environ['CONTROL']); traces=[json.loads(l) for l in (ref/'projection.jsonl').read_text().splitlines()]
    xs=[]
    for j,r in enumerate(traces):
        p=ref/f'{j}.x.f32'; assert sha256_file(p)==r['input'] and r['tokens']==(1 if j else 16)
        xs.append(np.fromfile(p,'<f4').reshape(r['tokens'],14336))
    x=np.concatenate(xs).astype(np.float64); assert x.shape==(24,14336) and np.isfinite(x).all()
    lib=C.CDLL(os.environ['PROJ_LIB']);crc=lib.hq_crc32c;crc.argtypes=[C.c_char_p,C.c_size_t];crc.restype=C.c_uint32
    def check(data):return crc(data,len(data))
    assert check(b'123456789')==0xe3069283
    out=[np.zeros((24,4096),dtype='<f4') for _ in range(5)]
    codes=[[] for _ in range(4)];scales=[[] for _ in range(4)]; tensor_hash=sha256()
    with shard.open('rb') as f:
        n,=struct.unpack('<Q',f.read(8));assert n==23608
        meta=json.loads(f.read(n))[NAME+'.weight'];assert meta==dict(dtype='BF16',shape=[4096,14336],data_offsets=[3751944192,3869384704])
        f.seek(8+n+meta['data_offsets'][0])
        for i in range(0,4096,128):
            raw=f.read(128*14336*2);assert len(raw)==128*14336*2;tensor_hash.update(raw)
            w=(np.frombuffer(raw,'<u2').astype('<u4')<<16).view('<f4').reshape(128,14336)
            out[0][:,i:i+128]=x@w.astype(np.float64).T
            q=quantize_progressive(w); acc=np.zeros_like(w)
            for k,s in enumerate(q.stages):
                codes[k].append(s.packed_codes);scales[k].append(s.scales)
                acc+=dequantize_stage(q,k);out[k+1][:,i:i+128]=x@acc.astype(np.float64).T
    q=ProgressiveQuantizedMatrix((4096,14336),(4096,14336),(128,128),128,
                                 tuple(ProgressiveStage(np.concatenate(a),np.concatenate(s)) for a,s in zip(codes,scales,strict=True)))
    dst=Path('weights');write_chunked_container(dst,{NAME:q},checksum=check)
    manifest=sha256_file(dst/'manifest.json')
    with ChunkedContainerReader(dst,checksum=check) as reader:table=reader.build_demand_table(manifest)
    with (dst/'demand.sha256').open('xb') as f:f.write(table)
    hashes=[]
    for i,y in enumerate(out):
        assert np.isfinite(y).all()
        path=Path(f'oracle.{i}.f32')
        with path.open('xb') as f:f.write(y.tobytes())
        hashes.append(sha256_file(path))
    summary=dict(shard=SHARD,bf16_tensor=tensor_hash.hexdigest(),reference=sha256_file(ref/'projection.jsonl'),
                 oracle=hashes,manifest=manifest,demand=sha256(table).hexdigest())
    with open('prepare.json','x') as f:json.dump(summary,f,sort_keys=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    main()
