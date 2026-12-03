"""Price a content-blind stratified sample, then (only if admitted) all physical groups."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import struct
import sys
import numpy as np
from gate_transport import ROLE,MID,TAIL,charges,groups,sample_cells
from gate_wire import ENTRY,INDEX,ZERO,checked,decode_mid,decode_parent,encode,h,open_frame,pad,restore
from price_anchor_parent import Rans

COUPLED='0c31df96f503a912aafd3276c493c09ff141472ffdaa4870f8e666baf2ca6276'
TWIN='6c6f4af01305547064319b0f01b310bbfcc83d33920f09d2a6db812e53dd1607'
CAT='c31c324ed20ecf10a811660877137b8f0f0cc25afbdfa52c65369b394f22da78'
LIB='0bd05ba2436b0637e10c2019b5ff50602647deb54e1c677c78e4ca087cada8b9'
DEN=23234347008;OTHER=6851395584
STAGES=('base','mid','tail','static')


def write(name,data):
    with open(name,'xb') as f:f.write(data)


def catalog():
    p=Path(os.environ['P']);data=(p/'catalog.bin').read_bytes();assert h(data).hex()==CAT
    magic,n,c,l=struct.unpack_from('<8sIII',data)
    assert magic==b'HQLAN001' and len(data)==8192 and (c,l)==(1024,5120)
    meta=json.loads(data[20:20+n]);start=20+n+c
    lanes=(np.unpackbits(np.frombuffer(data[start:start+l],'u1'),bitorder='little').reshape(-1,5)@
           (1<<np.arange(5,dtype='u1'))).reshape(32,128,2)
    flags=np.zeros((32,128,32),'?');np.put_along_axis(flags,lanes.astype('intp'),True,axis=2)
    assert np.all(flags.sum(axis=2)==2) and not any(data[start+l:])
    return flags.reshape(32,4096),meta


def files():
    t=Path(os.environ['TWIN']);return t/'coupled.pack',Path(os.environ['P'])/'tail.pack',t/'twin.pack'


def verify_inputs():
    _,meta=catalog();assert h(Path('rans.so').read_bytes()).hex()==LIB
    for f,pin in zip(files(),(COUPLED,meta['files']['tail.pack'][1],TWIN),strict=True):
        with f.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==pin


def init():
    global FLAGS,CODEC,FDS,OFF
    FLAGS,_=catalog();CODEC=Rans(Path('rans.so'))
    FDS=[os.open(p,os.O_RDONLY) for p in files()];pos=0;OFF=[]
    for k in range(448):
        n=16*(ROLE+MID if k//14%2 else 2048*144);OFF.append((pos,n));pos+=n
    assert os.fstat(FDS[2]).st_size==pos


def process(job):
    k,w,hit,sample=job;even=k//14%2==0
    n=16*(ROLE+MID);z=os.pread(FDS[0],n,k*n);assert len(z)==n
    off,size=OFF[k]
    raw=[z[:16*ROLE],z[16*ROLE:],os.pread(FDS[1],16*TAIL,k*16*TAIL) if even else None,os.pread(FDS[2],size,off)]
    frames,static_mode=encode(k,*raw,FLAGS[k//14],CODEC)
    if restore(k,frames,FLAGS[k//14],CODEC)!=raw:raise ValueError('incorrect full reconstruction')
    lengths=[len(f) if f else 0 for f in frames];bills=charges(k//14,hit,*lengths)
    receipt=dict(k=k,w=w,hit=hit,lengths=lengths,bills=bills,mode=static_mode,
                 wire=[h(f).hex() if f else None for f in frames],raw=[h(d).hex() if d else None for d in raw])
    if sample:
        for i,f in enumerate(frames):
            if f:write(f'sample-data/{k}.{i}.frame',f)
    return receipt


def index(records):
    positions=[0]*4;ix=[bytearray(),bytearray()]
    for r in records:
        for s,(n,d) in enumerate(zip(r['lengths'],r['wire'],strict=True)):
            if n:
                ix[int(s==3)].extend(ENTRY.pack(r['k'],s,positions[s],n,bytes.fromhex(d)))
                positions[s]+=n
    def finish(v):
        b=INDEX.pack(b'HQGTIDX1',len(v)//64)+v
        return b+bytes(pad(len(b))-len(b))
    return [finish(v) for v in ix]


def summarize(rows):
    # Index is read once per model step, not once per layer. Population index,
    # not the smaller sampling index, is billed in both the sample and the census.
    cp=pad(INDEX.size+ENTRY.size*(448*2+224));cs=pad(INDEX.size+ENTRY.size*448)
    gates=[9*cp+sum(r['w']*r['bills'][0] for r in rows),9*cs+sum(r['w']*r['bills'][1] for r in rows)]
    totals=[OTHER+v for v in gates]
    return dict(groups=len(rows),represented=sum(r['w'] for r in rows),index=[cp,cs],gate=gates,
                total=totals,den=DEN,saving_stock=1-totals[0]/DEN,saving_static=1-totals[0]/totals[1],
                static_saving_stock=1-totals[1]/DEN)


def build(mode):
    assert mode in ('sample','census');sample=mode=='sample'
    verify_inputs()
    if sample:Path('sample-data').mkdir(mode=0o700);cells=sample_cells()
    else:
        dat=Path('sample-verified.json').read_bytes();assert h(dat).hex()==os.environ['SAMPLE_PIN']
        gate=json.loads(dat)['price'];assert gate['saving_stock']>=.03 and gate['represented']==448
        cells=[(k,1,hit) for k,hit in groups()]
    print(f'{mode}: verified source files; {len(cells)} groups',file=sys.stderr,flush=True)
    jobs=[(*cell,sample) for cell in cells]
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork'),initializer=init) as p:
        rows=[]
        for r in p.map(process,jobs,chunksize=1):
            rows.append(r)
            if len(rows)%16==0:print('verified',len(rows),file=sys.stderr,flush=True)
    for name,data in zip(('harp','static'),index(rows),strict=True):write(f'{mode}-{name}.idx',data)
    return dict(mode=mode,price=summarize(rows),records=rows)


def replay(mode):
    original=Path(f'{mode}.json').read_bytes();assert h(original).hex()==os.environ['RECORD_PIN']
    rec=json.loads(original);rows=rec['records'];cells=sample_cells() if mode=='sample' else [(k,1,hit) for k,hit in groups()]
    assert [(r['k'],r['w'],r['hit']) for r in rows]==cells and rec['mode']==mode
    if mode=='sample':flag,_=catalog();codec=Rans(Path('rans.so'))
    for r in rows:
        k=r['k'];assert list(charges(k//14,r['hit'],*r['lengths']))==r['bills']
        if mode=='sample':
            # Exercise actual standalone prefix acquisition, before opening any
            # terminal or flat record. Validate old identities at each boundary.
            p=Path(f'sample-data/{k}.0.frame').read_bytes();assert h(p).hex()==r['wire'][0]
            v,n,pin=open_frame(k,0,p,ZERO);raw=checked(decode_parent(v,codec),n,pin)
            assert pin.hex()==r['raw'][0]
            m=Path(f'sample-data/{k}.1.frame').read_bytes();assert h(m).hex()==r['wire'][1]
            v,n,pin=open_frame(k,1,m,h(p));checked(decode_mid(v,raw,codec),n,pin);assert pin.hex()==r['raw'][1]
            data=[Path(f'sample-data/{k}.{s}.frame').read_bytes() if n else None for s,n in enumerate(r['lengths'])]
            assert [h(d).hex() if d else None for d in data]==r['wire']
            decoded=restore(k,data,flag[k//14],codec)
            assert [h(d).hex() if d else None for d in decoded]==r['raw']
    for name,data in zip(('harp','static'),index(rows),strict=True):assert Path(f'{mode}-{name}.idx').read_bytes()==data
    if mode=='census':
        sample=json.loads(Path('sample.json').read_bytes())
        for r in sample['records']:
            assert all(rows[r['k']][key]==r[key] for key in ('lengths','wire','raw','bills','mode'))
    price=summarize(rows);assert price==rec['price'] and price['represented']==448
    return dict(mode=mode,receipt=h(original).hex(),price=price,static_mode_counts={str(k):sum(r['mode']==k for r in rows) for k in range(4)})


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    action,mode=sys.argv[1:];assert mode in ('sample','census')
    if action=='build':value=build(mode)
    elif action=='replay':value=replay(mode)
    else:raise ValueError(action)
    print(json.dumps(value,sort_keys=True,allow_nan=False))
