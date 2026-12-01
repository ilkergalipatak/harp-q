"""Create the independent single/dual flat banks from publisher slices, and seal the route input."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_marian_bands import require,read
from harpq.granite_experts import tensor_bytes
from harpq.granite_flat_control import encode,decode
from harpq.granite_progressive import BF16_INDEX,CRC_LIB,name_for
from harpq.granite_rtn_mixed import midpoint
from harpq.integrity import sha256_file

PINS=('b0f6fe75f9de4765c68bcde3913c5191d1f89c5a5904ae3588307d23ad199fd1',
      '380c75f391ad56020fc62e3d79c98ed473adfd8cb32b2206bd3fdd6744d70bef')


def save(path,obj):
    with path.open('x') as f:json.dump(obj,f,separators=(',',':'),sort_keys=True,allow_nan=False)
    return sha256_file(path)


def prepare(assets,index,lib,out):
    from harpq.mistral_packing import native_checksum
    require(sha256_file(lib)==CRC_LIB,'wrong CRC implementation')
    checksum=native_checksum(lib);inv=read(index,BF16_INDEX)['tensors'];images={};values=0
    for bits in (6,8):(out/str(bits)).mkdir(mode=0o700)
    for layer in range(24):
        for expert in range(32):
            for part in ('input','output'):
                name=name_for(layer,expert,part);s=inv[f'model.layers.{layer}.block_sparse_moe.{part}_linear.weight']
                raw=tensor_bytes(assets,s,expert);require(sha256(raw).hexdigest()==s[3][expert],'publisher slice')
                shape=tuple(s[2][1:]);w=(np.frombuffer(raw,'<u2').astype('<u4')<<16).view('<f4').reshape(shape)
                values+=w.size;entry=images[name]={}
                for bits in (6,8):
                    data=encode(w,bits);require(len(data)%4096==0,'unaligned weight image')
                    oracle=midpoint(w,bits//2)
                    require(np.array_equal(decode(data,shape,bits,bits).view('u4'),oracle.view('u4')),'wrong word')
                    if bits==8:require(np.array_equal(decode(data,shape,8,6).view('u4'),midpoint(w,3).view('u4')),
                                       'W6 from flat8 differs')
                    with (out/str(bits)/name).open('xb') as f:require(f.write(data)==len(data),'short write')
                    entry[str(bits)]=[len(data),sha256(data).hexdigest(),checksum(data)]
        print('completed layer',layer,flush=True)
    require(len(images)==1536 and values==1207959552,'partial model')
    return save(out/'images.json',dict(version='flat-g32-control-v1',source=BF16_INDEX,images=images,values=values))


def routes(studies,out):
    from admit_granite_gate8_clock import replay
    rows=[]
    for k,(folder,pin) in enumerate(zip(studies,PINS,strict=True)):
        q,_=replay(folder,pin,bool(k));require(q['exact'],'unqualified worker')
        d=folder/'tight/q-serial';p=read(d/'period.json',q['workers']['tight/q-serial']['period'])
        require(sha256_file(d/'routes.bin')==p['routes'],'route bytes differ')
        tape=np.fromfile(d/'routes.bin','<i4').reshape(10,64,24,8)[2,16]
        require(all(len(set(row))==8 and min(row)>=0 and max(row)<32 for row in tape),'not eight selected experts')
        rows.append(dict(source=pin,tape=p['routes'],request=2,position=16,routes=tape.tolist()))
    return save(out/'routes.json',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('assets','index','lib','regression','confirmation','out'):p.add_argument(k,type=Path)
    a=p.parse_args();print('routes',routes((a.regression,a.confirmation),a.out),flush=True)
    print('images',prepare(a.assets,a.index,a.lib,a.out),flush=True)
