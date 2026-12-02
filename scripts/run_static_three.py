"""Reproduce the fixed SQ3A0001 control in the WSL evidence environment.

Run pack in an empty private directory and score in its empty quality/
subdirectory. Run audit from the pack directory. Use pinned experiment
inputs, PYTHONPATH=src:scripts:<pinned gguf-py>, the physical GPU-0 UUID,
and a 4 GiB/no-swap systemd scope as in MISTRAL_STATIC_THREE_BIT_CONTROL.md.
These are untimed research commands; never run under python -O.
"""
import argparse
from pathlib import Path

def pack(G,L):
    import struct,numpy as np,gguf,json,hashlib
    from pathlib import Path as P
    from harpq.integrity import sha256_file as H
    from harpq.mistral_packing import native_checksum
    from budget_scope import cgroup
    from harpq.static_three import encode_role, price
    cg=cgroup(4);assert H(G)=='5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32'
    ts={x.name:x for x in gguf.GGUFReader(str(G)).tensors};crc=native_checksum(L);st=struct.Struct('<I32s');hp=hashlib.sha256();blocks=0
    with open('static.pack','xb') as f,open('index.bin','xb') as ix:
     for i in range(32):
      for j in range(112):
       pieces=[]
       for r in ('gate','up'):
        t=ts[f'blk.{i}.ffn_{r}.weight'];assert t.tensor_type.name=='Q4_K' and t.data.shape==(14336,2304)
        z=t.data[128*j:128*(j+1)].reshape(-1,144)
        pieces.append(encode_role(z));blocks+=len(z)
       b=b''.join(pieces);assert len(b)==458752;f.write(b);ix.write(st.pack(crc(b),hashlib.sha256(b).digest()));hp.update(b)
      print(i,flush=True)
    assert H(P('static.pack'))==hp.hexdigest() and blocks==14680064
    files={n:[P(n).stat().st_size,H(P(n))] for n in ('static.pack','index.bin')}
    with open('manifest.json','x') as f:json.dump(dict(format='SQ3A0001',source=H(G),roles=['gate','up'],layers=32,stripes=112,record=st.format,files=files),f,sort_keys=True)
    logical,aligned=price(P('manifest.json').stat().st_size);assert aligned<=1673914919 and logical==sum(P(n).stat().st_size for n in ('static.pack','index.bin','manifest.json'))
    with open('pack.json','x') as f:json.dump(dict(manifest=H(P('manifest.json')),blocks=blocks,logical=logical,aligned=aligned,peak=int((cg/'memory.peak').read_text()),scope=cg.name),f,sort_keys=True)

def score(I,G,L,C,B):
    from pathlib import Path as P
    import torch as t,numpy as np,struct,json,os,sys,hashlib
    from types import SimpleNamespace as N
    from harpq.integrity import sha256_file as H
    from harpq.mistral_packing import native_checksum
    import score_gguf_control as g
    crc=native_checksum(C);mp=B/'manifest.json';assert H(mp)=='0d8d2cfe74bca084f2d11deeed07c910214f0dd324fdb5250d03fd0691f349eb'
    f=json.loads(mp.read_bytes())['files'];ix=(B/'index.bin').read_bytes();assert hashlib.sha256(ix).hexdigest()==f['index.bin'][1] and len(ix)==3584*36
    ready={};rows=[]
    class Weights(g.Weights):
     def tensor(self,n):
      if not n.endswith(('mlp.gate_proj','mlp.up_proj')):return super().tensor(n)
      i=int(n.split('.')[2]);r=int(n.endswith('up_proj'))
      if not ready:
       assert i==len(rows);v=t.empty((112,2,128,4096),device='cuda');size=0;ordered=hashlib.sha256()
       for j in range(0,112,8):
        chunks=[]
        for k in range(j,j+8):
         z=i*112+k;pc,ph=struct.unpack_from('<I32s',ix,z*36);b=os.pread(stream.fileno(),458752,z*458752)
         assert len(b)==458752 and hashlib.sha256(b).digest()==ph and crc(b)==pc;chunks.append(b);ordered.update(b);size+=len(b)
        p=t.frombuffer(bytearray(b''.join(chunks)),dtype=t.uint8).reshape(-1,229376).cuda()
        md=p[:,:32768].reshape(-1,16);a,b,c=md[:,4:8],md[:,8:12],md[:,12:16]
        sc=t.cat((a&63,(c&15)|((a>>2)&48)),1);mn=t.cat((b&63,(c>>4)|((b>>2)&48)),1)
        step=md[:,:2].contiguous().view(t.float16).float()*sc;off=md[:,2:4].contiguous().view(t.float16).float()*mn
        codes=p[:,32768:].reshape(-1,3,65536,1);bits=((codes>>t.arange(8,device='cuda',dtype=t.uint8))&1).reshape(-1,3,524288)
        q=(2*bits[:,0]+4*bits[:,1]+8*bits[:,2]).float()+.5
        v[j:j+8]=(step[:,:,None]*q.reshape(-1,8,32)-off[:,:,None]).reshape(8,2,128,4096)
       for k in (0,1):ready[k]=v[:,k].reshape(14336,4096).contiguous()
       rows.append([i,i*112*458752,size,ordered.hexdigest()])
      w=ready.pop(r);self.audit[n]=['SQ3A0001',i,r,hashlib.sha256(w.cpu().numpy()).hexdigest()];return w
    from unittest.mock import patch
    from harpq.mixtral_wsl import gpu_lock
    from qgroup_study import GPU
    with gpu_lock(GPU), patch.object(g,'Weights',Weights), (B/'static.pack').open('rb') as stream:
     g.run(N(inputs=I,gguf=G,lib=L,out=P.cwd()))
    assert len(rows)==32 and not ready and sum(r[2] for r in rows)==f['static.pack'][0]
    with open('reads.json','x') as f:json.dump(rows,f)

def audit(g,old):
    import sys,json,hashlib,numpy as np,gguf
    from pathlib import Path as P
    from gguf.quants import Q4_K
    from harpq.integrity import sha256_file as H
    from audit_ffn_floor import scope
    from learned_gate_external import GGUF,TOOL
    p=P.cwd();a=P('quality');read=lambda p:json.loads(p.read_bytes())
    assert H(p/'manifest.json')=='0d8d2cfe74bca084f2d11deeed07c910214f0dd324fdb5250d03fd0691f349eb' and H(old/'quality.json')=='b2c93c016177c3c9f259f004a7ac58e18cf0abb30247ef905e476968d41d684c'
    assert H(g)==GGUF
    ts={x.name:x for x in gguf.GGUFReader(str(g)).tensors};r=read(a/'result.json');rr=read(old/'1904/result.json');q=read(old/'q4-native/result.json')
    for o in (r,rr,q):scope(o);assert o['gguf']==GGUF and o['inputs']==r['inputs']
    assert q['tool']==TOOL and r['lib']==rr['lib'] and len({o['scope'] for o in (r,rr,q)})==3 and len(r['tensors'])==291
    for n,v in rr['tensors'].items():
     if not n.endswith(('mlp.gate_proj','mlp.up_proj')):assert v==r['tensors'][n]
    rows=read(a/'reads.json');checks=0
    with open('static.pack','rb') as f:
     for i in range(32):
      b=f.read(112*458752);assert rows[i]==[i,i*112*458752,len(b),hashlib.sha256(b).hexdigest()]
      for k,n in enumerate(('gate','up')):
       t=ts[f'blk.{i}.ffn_{n}.weight'];dg=hashlib.sha256()
       for j in range(0,112,4):
        z=t.data[j*128:(j+4)*128].reshape(-1,144);s,m=Q4_K.get_scale_min(z[:,4:16]);step=z[:,:2].copy().view('<f2').astype('f4')*s;off=z[:,2:4].copy().view('<f2').astype('f4')*m
        qv=((z[:,16:].reshape(-1,4,1,32)>>np.array([0,4],'u1').reshape(1,1,2,1))&15).reshape(-1,8,32)
        w=step[:,:,None]*((qv&14).astype('f4')+.5)-off[:,:,None];dg.update(w)
       assert r['tensors'][f'model.layers.{i}.mlp.{n}_proj']==['SQ3A0001',i,k,dg.hexdigest()];checks+=1
     assert not f.read(1)
    def loss(p,r):
     assert H(p)==r['output']
     with np.load(p) as z:v=z['lz'][:,16:63]-z['known'][:,16:63];assert v.shape==(64,47) and np.isfinite(v).all();return v.mean(1)
    x=loss(a/'graph.npz',r);ref=loss(old/'q4-native/q4.npz',q);other=loss(old/'1904/graph.npz',rr)
    ix=np.random.default_rng(620735).integers(64,size=(10000,64));pct=lambda v:float(100*np.expm1(v))
    def desc(y):
     d=x-y;h=[pct(z.mean()) for z in np.split(d,2)];up=pct(np.quantile(d[ix].mean(1),.95));return [pct(d.mean()),up,h]
    v=dict(run=H(a/'result.json'),reads=H(a/'reads.json'),matched=checks,ppl=float(np.exp(x.mean())),q4=desc(ref),harp=desc(other),plan=H(p/'pack.json'))
    with open('audit.json','x') as f:json.dump(v,f,sort_keys=True)
    print(v,H(P('audit.json')))

def direct(bank, prior, output):
    """Reproduce only the WSL guest payload counters, not model throughput."""
    import json
    from budget_scope import cgroup
    from harpq.integrity import sha256_file
    from replay_recoverable_ladder_io import chunks, measure

    cg = cgroup(4)
    manifest = bank/"manifest.json"
    assert sha256_file(manifest) == "0d8d2cfe74bca084f2d11deeed07c910214f0dd324fdb5250d03fd0691f349eb"
    assert sha256_file(prior) == "1f929ffefb7ba368f9fd259be0e3f8c610cca70449a04699dfbd8d4d0c819af2"
    size, expected = json.loads(manifest.read_bytes())["files"]["static.pack"]
    packfile = bank/"static.pack"
    assert size == packfile.stat().st_size == 1568 << 20
    previous = json.loads(prior.read_bytes())["rows"]["1904"]
    rows = []
    for current, old in zip(measure(list(chunks([(packfile, 0, size//4096)]))), previous, strict=True):
        cap, preload, payload, guest, digest, _ = current
        assert cap == old[0] == preload == old[1] and payload == guest == size-cap
        assert old[3] == old[2] == (1596 << 20)-cap and digest == expected
        rows.append([cap, preload, payload, guest, old[3], digest])
    with output.open("x") as f:
        json.dump(dict(rows=rows, prior=sha256_file(prior), manifest=sha256_file(manifest),
                       peak=int((cg/"memory.peak").read_text()), scope=cg.name,
                       events=(cg/"memory.events").read_text()), f, sort_keys=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("evidence commands require assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for fn, args in ((pack,"gguf crc"), (score,"inputs gguf ggml crc bank"), (audit,"gguf ladder"),
                     (direct,"bank prior output")):
        cmd = sub.add_parser(fn.__name__)
        for name in args.split():
            cmd.add_argument(name,type=Path)
        cmd.set_defaults(fn=fn, names=args.split())
    cfg = parser.parse_args()
    cfg.fn(*(getattr(cfg,n).resolve() for n in cfg.names))
