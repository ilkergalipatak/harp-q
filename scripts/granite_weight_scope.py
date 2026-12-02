"""Copy exact pinned GGUF tensor bytes; evaluate one isolated external-engine arm."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import struct
import subprocess
import numpy as np
from audit_granite_dev import DEV,GROUP_DEV
from audit_granite_control import read,require
from budget_scope import cgroup,save
from granite_external_run import GGUF,GPU,INPUTS,LIBS,RECORD
from granite_q4_control import EXE,Q6
from harpq.granite_weight_scope import experts
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import check_idle,gpu_lock,verify_cuda_mask

CONTROL={'B':'557d46a2132799574d4d640480b26aa42e777e4908168e1c159e6cc9f913588a',
         'Q':'a7b02c235c25ac117058c75addb2f78bfa55f48e7dbe1fc28b6e532e5d9166e0'}


def build(a):
    import gguf
    cgroup(6)
    require(not os.environ.get('CUDA_VISIBLE_DEVICES') and [sha256_file(p) for p in (a.base,a.q6)]==[GGUF,Q6],'source identities')
    b,q=(gguf.GGUFReader(str(p)) for p in (a.base,a.q6))
    def fields(reader):
        return {k:sha256(b''.join(v.tobytes() for v in f.parts)).hexdigest() for k,f in reader.fields.items()
                if not k.startswith('GGUF.') and k not in ('general.file_type','general.quantization_version')}
    require(fields(b)==fields(q) and b.byte_order==q.byte_order=='I' and b.alignment==q.alignment==32,'semantic metadata')
    bank={t.name:t for t in b.tensors};ex=experts()
    require(set(bank)=={t.name for t in q.tensors} and len(q.tensors)==242 and
            {t.name for t in q.tensors if len(t.shape)==3}==ex,'unexpected weight inventory')
    # Keep even the serialized tokenizer metadata byte-for-byte. Only tensor
    # type and relative data offset (last two fields of GGUFv3 tensor_info) change.
    with a.q6.open('rb') as f:header=bytearray(f.read(q.data_offset))
    source={};offset=0;counts={'experts':0,'shared':0}
    for t in q.tensors:
        parts=t.field.parts;pos=t.field.offset+sum(x.nbytes for x in parts[:-2])
        require(struct.unpack_from('<IQ',header,pos)==(t.tensor_type,t.data_offset-q.data_offset),'tensor info layout')
        v=t if ((t.name in ex)==(a.arm=='E')) else bank[t.name]
        require(np.array_equal(t.shape,v.shape),'logical shape')
        struct.pack_into('<IQ',header,pos,int(v.tensor_type),offset)
        counts['experts' if t.name in ex else 'shared']+=int(v.n_bytes)
        source[t.name]=v;offset+=int(v.n_bytes);offset+=(-offset)%32
    with a.model.open('xb') as f:
        f.write(header)
        for t in source.values():
            buf=memoryview(t.data).cast('B');require(len(buf)==t.n_bytes,'payload size')
            f.write(buf);f.write(bytes((-t.n_bytes)%32))
    reopen=gguf.GGUFReader(str(a.model));require(fields(reopen)==fields(q) and len(reopen.tensors)==242,'readback')
    checked=[]
    for got in reopen.tensors:
        src=source[got.name];pin=sha256(src.data).hexdigest()
        require(got.tensor_type==src.tensor_type and np.array_equal(got.shape,src.shape)
                and sha256(got.data).hexdigest()==pin,'hybrid payload mismatch')
        checked.append([got.name,got.tensor_type.name,pin])
    save(a.seal,dict(arm=a.arm,B=GGUF,Q=Q6,model=sha256_file(a.model),payload=counts,
                     size=a.model.stat().st_size,tensors=checked))


def score(a):
    cg=cgroup(6);hybrid=a.arm in ('E','S')
    if hybrid:
        s=read(a.seal,a.seal_pin);model=s['model'];require(s['arm']==a.arm,'wrong hybrid')
    else:model={'B':GGUF,'Q':Q6}[a.arm]
    require(sha256_file(a.model)==model and sha256_file(a.exe)==EXE and
            all(sha256_file(a.libs/k)==v for k,v in LIBS.items()),'worker identities')
    with gpu_lock(GPU):
        idle=check_idle(GPU);verify_cuda_mask(GPU)
        res=dict(arm=a.arm,model=model,exe=EXE,libs=LIBS,gpu=GPU,idle=idle,layers=4,seal=a.seal_pin,
                 boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),scope=cg.name)
        cases=[('fixed','fixed',np.asarray(INPUTS))]
        if hybrid:
            for k,path,pin in [('A',a.a,DEV),('B',a.b,GROUP_DEV)]:
                ids=np.asarray(read(path,pin)['rows']);require(ids.shape==(64,65),'development rows')
                cases.append((k,'quality',ids))
        for key,mode,rows in cases:
            out=a.out/(key+'.bin');log=a.out/(key+'.log')
            with out.open('xb') as f,log.open('xb') as err:
                subprocess.run([a.exe,a.model,'4',mode],input=' '.join(map(str,rows.flat)).encode(),
                               stdout=f,stderr=err,check=True,timeout=600)
            require('offloaded 4/25 layers to GPU' in log.read_text(),'offload')
            if mode=='fixed':
                require(np.isfinite(np.fromfile(out,'<f4').reshape(14,49152)).all(),'invalid fixed rows')
            else:
                data=np.fromfile(out,RECORD).reshape(64,64)
                require(np.array_equal(data['target'],rows[:,1:]) and np.isfinite(data['loss']).all()
                        and data['loss'].min()>=0 and data['pred'].min()>=0 and data['pred'].max()<49152,'invalid target scores')
            res[key]=sha256_file(out)
            print(a.arm,key,res[key],flush=True)
        res['peak']=int((cg/'memory.peak').read_text())
        res['events']=dict(z.split() for z in (cg/'memory.events').read_text().splitlines())
        save(a.out/'result.json',res)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest='cmd',required=True)
    for cmd,keys,arms in [('build','base q6 model seal','ES'),('score','model seal exe libs a b out','BQES')]:
        s=subs.add_parser(cmd);s.add_argument('arm',choices=list(arms))
        for k in keys.split():s.add_argument(k,type=Path)
        if cmd=='score':s.add_argument('seal_pin')
    a=p.parse_args();(build if a.cmd=='build' else score)(a)
