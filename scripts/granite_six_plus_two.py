"""Independent two-level W6+2 control. Never times inference or reads pending clock outputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import numpy as np
from audit_granite_flat_control import IMAGES
from audit_granite_pair import validate_pairs
from audit_marian_bands import read,require
from granite_compact_overlap import basis,encoded,SERIAL,REPORT
from harpq.granite_flat_control import checked,geometry
from harpq.granite_native_cache import slot_map
from harpq.granite_progressive import CRC_LIB,name_for
from harpq.granite_six_plus_two import join_w8,split_w8,tape
from harpq.integrity import sha256_file

SHAPES=((1024,1024),(1024,512))
PARTS=('input','output')
MAGIC='HQ6T0001'


def price(ctx,serial,portable):
    panels,_=basis(ctx,serial,portable);arms={}
    for panel,(_,_,inputs,_) in panels.items():
        _,priority,_,routes=inputs
        for width,b in enumerate(('tight','wide'),1):
            table=np.frombuffer(slot_map(priority,True,width=width),'u1').reshape(24,32)
            pred=tape(routes,table);d=serial/panel/b/'q-serial'
            raw=np.loadtxt(d/'io.txt',dtype='i8').reshape(pred.shape)
            calls=np.array([list(map(int,s.split()[1:])) for s in (d/'native.log').read_text().splitlines()
                            if s.startswith('GNRANGE ')]).reshape(10,64,7)
            totals=validate_pairs(pred.swapaxes(3,4),raw,calls,parent_offset=sum(geometry(s,6) for s in SHAPES))
            arms[panel+'/'+b]=dict(all=totals.sum((0,1)).tolist(),decode=totals[2:,16:].sum((0,1)).tolist(),
                                   matched_projections=int(raw.size//8),matched_positions=len(calls.ravel())//7)
    return dict(serial=SERIAL,serial_report=REPORT,fields=['pair_reads','file_bytes','h2d_bytes'],
                two_level_measured=False,latency=False,workers=arms)


def section_record(layer,expert,stage,raw,checksum,parent):
    h=sha256(raw).digest();crc=checksum(raw)
    link=sha256(MAGIC.encode()+struct.pack('<5I',layer,expert,stage,len(raw),crc)+parent+h).digest()
    return [len(raw),crc,h.hex(),link.hex()],link


def verify_pair(path,l,e,shapes,entries,refs,crc):
    lengths=[sum(geometry(s,6) for s in shapes),sum(geometry(s,8)-geometry(s,6) for s in shapes)]
    require([r[0] for r in entries]==lengths,'incorrect section sizes')
    with path.open('rb') as f:
        parent=bytes(32);parts=[]
        for s,rec in enumerate(entries):
            data=f.read(rec[0]);got,parent=section_record(l,e,s,data,crc,parent)
            require(got==rec,'persisted section differs');parts.append(data)
        require(f.read(1)==b'','trailing bytes')
    bo=to=0;projection={}
    for part,shape in zip(PARTS,shapes,strict=True):
        bn=geometry(shape,6);tn=geometry(shape,8)-bn
        b=parts[0][bo:bo+bn];w8=join_w8(b,parts[1][to:to+tn],shape);summary={}
        for bits,payload in (('6',b),('8',w8)):
            checked(payload,refs[part][bits],crc);summary[bits]=sha256(payload).hexdigest()
        projection[part]=summary;bo+=bn;to+=tn
    require((bo,to)==tuple(map(len,parts)),'incorrect projection boundaries')
    return projection


def enroll(flat,lib,out):
    from harpq.mistral_packing import native_checksum
    require(sha256_file(lib)==CRC_LIB,'unknown checksum implementation')
    crc=native_checksum(lib);old=read(flat/'images.json',IMAGES)['images']
    out.mkdir();pack=out/'pack';pack.mkdir();rows={};total=0;values=0
    for l in range(24):
        for e in range(32):
            key=f'l{l:02d}_e{e:02d}';high=[];low=[];path=pack/key
            for part,shape in zip(PARTS,SHAPES,strict=True):
                name=name_for(l,e,part);w8=(flat/'8'/name).read_bytes();w6=(flat/'6'/name).read_bytes()
                checked(w6,old[name]['6'],crc);checked(w8,old[name]['8'],crc)
                base,tail=split_w8(w8,shape);require(base==w6,'W6 prefix differs from independent image')
                high.append(base);low.append(tail)
            base,tail=b''.join(high),b''.join(low)
            require(len(base)%4096==len(tail)%4096==0,'unaligned pair extent')
            entries=[];parent=bytes(32)
            with path.open('xb') as f:
                for s,data in enumerate((base,tail)):
                    rec,parent=section_record(l,e,s,data,crc,parent);entries.append(rec)
                    require(f.write(data)==len(data),'short write')
            # Reopen and independently compare the deployed bytes to *both* already enrolled flat versions.
            refs={part:old[name_for(l,e,part)] for part in PARTS}
            rows[key]=dict(sections=entries,projection=verify_pair(path,l,e,SHAPES,entries,refs,crc))
            total+=path.stat().st_size;values+=sum(a*b for a,b in SHAPES)
    require(values==1207959552 and len(old)==1536,'partial enrollment')
    with (out/'index.json').open('xb') as f:f.write(encoded(dict(version=MAGIC,source=IMAGES,experts=rows)))
    return dict(experts=len(rows),matrices=len(old),values=values,bank_bytes=total,
                index_sha=sha256_file(out/'index.json'),index_bytes=(out/'index.json').stat().st_size)


def audit_metadata(flat_index,control_index,receipt_pin,out_report):
    r=read(out_report,receipt_pin);ref=read(flat_index,IMAGES)['images'];idx=read(control_index,r['index_sha'])
    require(idx['version']==MAGIC and idx['source']==IMAGES and len(idx['experts'])==768,'wrong catalog')
    lengths=[sum(geometry(s,6) for s in SHAPES),sum(geometry(s,8)-geometry(s,6) for s in SHAPES)]
    for l in range(24):
        for e in range(32):
            z=idx['experts'][f'l{l:02d}_e{e:02d}'];parent=bytes(32)
            for s,(rec,n) in enumerate(zip(z['sections'],lengths,strict=True)):
                size,crc,h,digest=rec
                require(size==n and len(bytes.fromhex(h))==32,'bad enrolled section')
                parent=sha256(MAGIC.encode()+struct.pack('<5I',l,e,s,n,crc)+parent+bytes.fromhex(h)).digest()
                require(parent.hex()==digest,'bad enrolled chain')
            for part in PARTS:
                image=ref[name_for(l,e,part)]
                require(z['projection'][part]=={b:image[b][1] for b in ('6','8')},'flat reconstruction mismatch')
    require((r['bank_bytes'],r['values'],r['experts'],r['matrices'],r['index_bytes'])==
            (768*sum(lengths),1207959552,768,1536,control_index.stat().st_size),'incomplete proof')
    return r


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    for cmd,args in [('price',('context','serial')),('enroll',('flat','crc','out')),
                     ('audit',('flat_index','control_index','report'))]:
        q=sub.add_parser(cmd)
        for field in args:q.add_argument(field,type=Path)
        if cmd=='price':q.add_argument('--portable',action='store_true')
        if cmd=='audit':q.add_argument('report_sha')
    a=p.parse_args()
    if a.cmd=='enroll':r=enroll(a.flat,a.crc,a.out)
    elif a.cmd=='audit':r=audit_metadata(a.flat_index,a.control_index,a.report_sha,a.report)
    else:r=price(a.context,a.serial,a.portable)
    print(encoded(r).decode(),end='')
