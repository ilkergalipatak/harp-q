"""Fit on one history, then score frozen real-packet maps on disjoint activations."""
import ctypes as C
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np
from harpq.chunk_codec import decode_chunk
from harpq.chunk_container import ChunkedContainerReader
from harpq.integrity import sha256_file as H
from harpq.quantization import ProgressiveQuantizedMatrix, dequantize_stage
from packet_quality import allocate, novel_positions

NAME='model.layers.16.mlp.down_proj'
PREP='5a6952eb85ab7af05aa5567eada3604d9b9697af3d79c0cbce984ffc1097fca3'
IDS='420142e0abc4fdba309afab79d8eaef6000a9864701364ac601aab1439278c2f'
ARCHIVE='263dea4cd6de3995d568ba2ec270068aebc02622c9f92ff14d426011fe503ace'
GPU='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8'
CAPS=(30<<20,45<<20)
CALLS=(tuple(range(8)),tuple(range(8,16)),*((j,) for j in range(16,24)))


def read(p):
    return json.loads(p.read_bytes())


def vectors(root,steps,kind,width):
    values=[]
    for j,r in enumerate(steps):
        p=root/f'{j}.{kind}.f32'
        assert r['j']==j and r['tokens']==(1 if j else 16)
        assert H(p)==r['input' if kind=='x' else 'output']
        values.append(np.fromfile(p,'<f4').reshape(r['tokens'],width))
    out=np.concatenate(values)
    assert out.shape==(24,width) and np.isfinite(out).all()
    return out


def contributions(reader,layout,i,x,prefix):
    c=layout.chunk(i);w=128*c.tile_count
    left=128*c.tile_column
    local_shape=(128,w); total=np.zeros(local_shape,'<f4')
    out=[]
    for k in range(prefix):
        payload=reader.read_chunk(NAME,k,i)
        stage=decode_chunk(layout,i,k,payload)
        q=ProgressiveQuantizedMatrix(local_shape,local_shape,(128,128),128,(stage,))
        total+=dequantize_stage(q,0)
        out.append(x[:,left:left+w]@total.astype(np.float64).T)
    return out


def study(x,q4,prep,rd,layout,shard):
    # Full scoring is offline; its 256 packets are not inference reads.
    x=x.astype(np.float64)
    n=len(x);loss=np.empty((32,4,4,n));gold=np.empty((n,4096),'<f4')
    static=np.empty((4,n,4096),'<f4')
    sig=sha256()
    with shard.open('rb') as f:
        k,=struct.unpack('<Q',f.read(8));assert k==23608
        m=json.loads(f.read(k))[NAME+'.weight']
        assert m==dict(dtype='BF16',shape=[4096,14336],data_offsets=[3751944192,3869384704])
        f.seek(8+k+m['data_offsets'][0])
        for i in range(32):
            buf=f.read(128*14336*2);assert len(buf)==128*14336*2;sig.update(buf)
            wt=(np.frombuffer(buf,'<u2').astype('<u4')<<16).view('<f4').reshape(128,14336)
            sl=slice(i*128,(i+1)*128)
            gold[:,sl]=x@wt.astype(np.float64).T
            a,b=(contributions(rd,layout,2*i+j,x,4) for j in range(2))
            for l in range(4):
                for r in range(4):
                    y=(a[l]+b[r]).astype('<f4')
                    if l==r:static[l,:,sl]=y
                    loss[i,l,r]=np.square(y.astype(np.float64)-gold[:,sl]).sum(1)
    assert sig.hexdigest()==prep['bf16_tensor'] and np.isfinite(loss).all()
    return loss,gold,static,np.square(q4.astype(np.float64)-gold).sum(1)


def selected(x,pairs,rd,layout):
    vals=[];bill=0;nreq=0
    x=x.astype(np.float64)
    for i,(l,r) in enumerate(pairs):
        assert 1<=l<=4 and 1<=r<=4
        sides=[]
        for j,p in ((2*i,l),(2*i+1,r)):
            sides.append(contributions(rd,layout,j,x,p)[-1])
            bill+=layout.chunk(j).physical_bytes*p;nreq+=p
        vals.append((sides[0]+sides[1]).astype('<f4'))
    return np.concatenate(vals,axis=1),bill,nreq


def main(action):
    assert action in ('fit','score')
    pkg=Path(os.environ['PKG']); control=Path(os.environ['CONTROL'])
    assert H(pkg/'prepare.json')==PREP and H(Path(os.environ['I']))==IDS
    ids=np.fromfile(os.environ['I'],'<i8').reshape(64,64)[:,:24]
    prep=read(pkg/'prepare.json')
    assert H(control/'projection.jsonl')==prep['reference'] and H(pkg/'weights/manifest.json')==prep['manifest']
    tr=[json.loads(line) for line in (control/'projection.jsonl').read_text().splitlines()]
    train=vectors(control,tr,'x',14336);control_y=vectors(control,tr,'y',4096)
    lib=C.CDLL(os.environ['PROJ_LIB']);crc=lib.hq_crc32c
    crc.argtypes=[C.c_char_p,C.c_size_t];crc.restype=C.c_uint32
    check=lambda data:crc(data,len(data))
    assert check(b'123456789')==0xe3069283
    with ChunkedContainerReader(pkg/'weights',checksum=check,trusted_demand_sha256=prep['demand']) as rd:
        layout=rd.layout(NAME)
        assert layout.original_shape==(4096,14336) and layout.stage_count==4 and layout.chunk_count==64
        costs=[tuple(layout.chunk(i+j).physical_bytes for j in (0,1)) for i in range(0,64,2)]
        assert costs==[(262144,229376)]*32
        shard=Path(os.environ['ORIG'])
        if action=='fit':
            loss,gold,static,_=study(train,control_y,prep,rd,layout,shard)
            for p,out in enumerate([gold,*static]):
                f=pkg/f'oracle.{p}.f32';assert H(f)==prep['oracle'][p]
                ref=np.fromfile(f,'<f4').reshape(24,4096)
                assert np.allclose(out,ref,rtol=1e-7,atol=1e-7)
            plans=[]
            for cap in CAPS:
                s,bill,ps=allocate(loss.sum(axis=3),costs,cap)
                y,actual,requests=selected(train,ps,rd,layout)
                assert bill==actual and np.isclose(np.square(y.astype(np.float64)-gold).sum(),s)
                plans.append(dict(cap=cap,paid=bill,requests=requests,pairs=ps,fit_sse=s))
            return dict(source=H(Path(__file__)),allocator=H(Path('packet_quality.py')),
                        prepare=PREP,fit=prep['reference'],plans=plans)
        f=Path('maps.json')
        assert H(f)==os.environ['MAP_SHA256'];plans=read(f)
        assert plans['source']==H(Path(__file__)) and plans['allocator']==H(Path('packet_quality.py'))
        assert plans['fit']==prep['reference'] and plans['prepare']==PREP
        assert [m['cap'] for m in plans['plans']]==list(CAPS)
        assert Path('panel.status').read_text()=='0\n'
        arc=Path(os.environ['F'])/'constant';assert H(arc/'audit.json')==ARCHIVE
        records=[];scopes=set()
        for row in range(4):
            d=Path(f'row.{row}');rec=read(d/'panel.json');ar=arc/f'{row//2}.paired.json'
            s=read(d/'scope.json');a,b=s['before'],s['after']
            assert a['limits']==b['limits']==[1472<<20,1536<<20,0] and s['status']==0
            assert a['scope']==b['scope'] not in scopes and not b['events']['oom_kill'];scopes.add(b['scope'])
            board=[line.split(', ') for line in (d/'board.csv').read_text().splitlines()]
            assert (d/'idle.txt').read_text().strip()==GPU+', 0, 0' and board and all(u==GPU for u,_ in board)
            assert rec['row']==row and rec['ids']==IDS and rec['archive']==H(ar)==read(arc/'audit.json')['receipts'][ar.name]
            archived,=[v for v in read(ar)['rows'] if v['row']==row and not v['warm']]
            assert [r['hashes'] for r in rec['steps']]==[v[11:13] for v in archived['steps']]
            x=vectors(d,rec['steps'],'x',14336);q4=vectors(d,rec['steps'],'y',4096)
            valid=novel_positions(ids[4],train,ids[row],x);assert valid
            losses,gold,_,q4err=study(x,q4,prep,rd,layout,shard)
            denom=float(np.square(gold[valid].astype(np.float64)).sum())
            cases=[]
            for p,m in zip((2,3),plans['plans'],strict=True):
                pairs=m['pairs'];y,bill,requests=selected(x,pairs,rd,layout)
                assert (bill,requests)==(m['paid'],m['requests']) and bill<=m['cap']
                frozen=float(np.square(y[valid].astype(np.float64)-gold[valid]).sum())
                expected=sum(losses[i,l-1,r-1,valid].sum() for i,(l,r) in enumerate(pairs))
                assert np.isclose(frozen,expected,rtol=1e-12)
                hindsight=0.
                for call in CALLS:
                    pos=sorted(set(call)&set(valid))
                    if pos:hindsight+=allocate(losses[:,:,:,pos].sum(3),costs,m['cap'])[0]
                simple=float(losses[:,p-1,p-1,valid].sum())
                assert hindsight<=min(simple,frozen)+1e-10
                cases.append(dict(cap=m['cap'],paid=bill,static=simple,frozen=frozen,hindsight=hindsight))
            records.append(dict(row=row,valid=valid,denom=denom,q4=float(q4err[valid].sum()),cases=cases,
                                panel=H(d/'panel.json'),high=b['events']['high'],peak=b['peak'],
                                board_mib=max(int(z) for _,z in board)))
    denom=sum(r['denom'] for r in records)
    q4=(sum(r['q4'] for r in records)/denom)**.5;pooled=[]
    for i in range(2):
        pool={k:(sum(r['cases'][i][k] for r in records)/denom)**.5 for k in ('static','frozen','hindsight')}
        pool['frozen_wins']=sum(r['cases'][i]['frozen']<r['cases'][i]['static'] for r in records)
        pool['hindsight_beats_q4']=sum(r['cases'][i]['hindsight']<r['q4'] for r in records)
        pooled.append(pool)
    return dict(maps=H(f),records=records,pooled=pooled,q4=q4,
                pilot=all(v['frozen_wins']==4 for v in pooled))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(main(sys.argv[1]),sort_keys=True,allow_nan=False))
