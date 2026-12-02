"""Scan all coactivation-ordered Mistral up stripes; no network, new bank or GPU timing."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from struct import pack
import zlib
import numpy as np
from audit_live_funded import check
from budget_scope import cgroup,save
from harpq.integrity import sha256_file
from harpq.learned_bands import MAPS,decode_map
from harpq.lazy_experts import bound_bytes
from harpq.q4_endpoint_split import split,restore,midpoint,split_affine,restore_affine,midpoint_affine,paid_values
from harpq.v4_prefix import frame,open_frame,HEAD

GG='5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32'
DESCRIPTOR=b'HARPQ-PRIVATE-PRICE-Q4K-1:meta16-transpose+high2-zlib6;low2-raw;midpoint-1.5'
BOOK=sha256(DESCRIPTOR).digest()


def summarize(grid,affine=False):
    check(grid.dtype==np.int64 and grid.shape==(32,112,4),'wrong cost grid')
    pp,cc,p,c=grid.transpose(2,0,1)
    check(np.array_equal(pp,(p+HEAD.size+4+4095)//4096) and
          np.array_equal(cc,(c+HEAD.size+4+4095)//4096) and (p>0).all() and
          (c==2048*(68 if affine else 64)).all(),'frame bill')
    parents=int(pp.sum())*4096+4096;children=int(cc.sum())*4096
    return dict(weights=32*14336*4096,blocks=32*112*2048,parent_B_with_descriptor=parents,
        child_B=children,original_parent_B=32*112*37*4096,original_child_B=32*112*35*4096,
        oversize_parents=int((pp>37).sum()),oversize_children=int((cc>35).sum()),
        parent_page_hist={str(int(i)):int((pp==i).sum()) for i in np.unique(pp)},
        child_page_hist={str(int(i)):int((cc==i).sum()) for i in np.unique(cc)},
        expanded_parent_B=32*112*2048*(76 if affine else 80),stock_expanded_B=32*112*36*4096,
        price_pass=bool((pp<=37).all() and (cc<=35).all() and parents<=32*112*37*4096))


def run(gg,maps,crc,out,affine,emit):
    from harpq.mistral_packing import native_checksum
    import gguf
    from gguf.quants import Q4_K
    from bench_v4_host_gate import CRC as known_crc
    cg=cgroup(4);check(sha256_file(gg)==GG and sha256_file(crc)==known_crc,'source or CRC')
    verify=native_checksum(crc)
    enc,dec,base=(split_affine,restore_affine,midpoint_affine) if affine else (split,restore,midpoint)
    book=sha256(DESCRIPTOR+b':affine-high4-low2').digest() if affine else BOOK
    mapping=json.loads(bound_bytes(maps/'manifest.json',MAPS,1<<20))['maps']
    ts={t.name:t for t in gguf.GGUFReader(gg,'r').tensors}
    grid=np.empty((32,112,4),'i8');digest=sha256();maxerr=0.;catalog={}
    if emit and not affine:raise ValueError('only qualified bank may be emitted')
    for i in range(32):
        t=ts[f'blk.{i}.ffn_up.weight'];path=f'L{i:02d}.coact'
        check(t.tensor_type==gguf.GGMLQuantizationType.Q4_K and tuple(t.shape)==(4096,14336) and
              t.data.dtype==np.uint8 and t.data.nbytes==14336*16*144,'not the preregistered packed up tensor')
        perm=decode_map(bound_bytes(maps/path,mapping[path],32768),i)
        src=t.data.reshape(14336,16,144);name=f'price-q4k.layers.{i}.up'
        parents=bytearray();children=bytearray();pairs=[]
        for j in range(112):
            raw=src[perm[128*j:128*j+128]].reshape(2048,144);p,c=enc(raw)
            pf=frame(name,128*j,0,0,book,book,pack('<I',len(p))+p,verify)
            parent=sha256(pf).digest()
            cf=frame(name,128*j,0,1,book,parent,pack('<I',len(c))+c,verify)
            for f,depth,ancestor,body in ((pf,0,book,p),(cf,1,parent,c)):
                b=open_frame(f,name,128*j,0,depth,book,ancestor,len(body)+4,verify)
                check(b==pack('<I',len(body))+body,'frame or ancestry drift')
            check(np.array_equal(dec(p,c,2048),raw),'changed Q4_K block')
            # Same original GGUF indices, actual vendor FP32 endpoint decoder, no student child.
            k=(i*17+j*23)%2048;lo=raw[k:k+1].copy();lo[:,16:]&=204;hi=lo.copy();hi[:,16:]|=51
            if affine:
                corners=[]
                for block in (lo,hi):
                    block[:,4:12]&=252;block[:,12:16]&=204;corners.append(Q4_K.dequantize_blocks(block))
                    block[:,4:12]|=3;block[:,12:16]|=51;corners.append(Q4_K.dequantize_blocks(block))
                ref=np.mean(corners,axis=0)
            else:ref=(Q4_K.dequantize_blocks(lo)+Q4_K.dequantize_blocks(hi))*.5
            w=base(p,2048)
            err=float(np.max(np.abs(ref[0]-w[k])));maxerr=max(maxerr,err)
            check(np.isfinite(w).all() and err<=2e-7*max(1.,float(abs(ref).max())),'incorrect or nonfinite W2')
            grid[i,j]=len(pf)//4096,len(cf)//4096,len(p),len(c)
            digest.update(parent);digest.update(sha256(cf).digest())
            if emit:
                check(np.array_equal(paid_values(raw),Q4_K.dequantize_blocks(raw)),'wrong FP32 paid endpoint')
                parents.extend(pf);children.extend(cf);pairs.append([parent.hex(),sha256(cf).hexdigest()])
        if emit:
            for suffix,buf in (('g0',parents),('up',children)):
                with (out/f'L{i:02d}.{suffix}').open('xb') as dest:dest.write(buf)
            catalog[str(i)]=dict(frames=pairs,g0=sha256(parents).hexdigest(),up=sha256(children).hexdigest())
        print('layer',i,flush=True)
    data=out/'prices.npy'
    with data.open('xb') as f:np.save(f,grid)
    summary=summarize(grid,affine)
    if emit:
        check(summary['price_pass'] and digest.hexdigest()=='0845850cb0bd039d5ee7bdd7f6c71a83c01b2f611804e643241e9f5d5b1f41d5'
              and sha256_file(data)=='dacb82307c72e8f0f0efec7b32758b209dd826733f3e7328ef0767fcf8186a20','changed emitted bank')
        save(out/'catalog.json',dict(format='HQ-Q4K-AFFINE-STUDY-1',book=book.hex(),source=GG,maps=MAPS,
             ordered=digest.hexdigest(),layers=catalog))
        check(summary['parent_B_with_descriptor']+(out/'catalog.json').stat().st_size+4095<=summary['original_parent_B'],
              'unfunded catalog')
    save(out/'price.json',dict(summary=summary,grid=sha256_file(data),ordered_frames=digest.hexdigest(),
        gguf=GG,maps=MAPS,crc=known_crc,book=book.hex(),scope=cg.name,host_peak=int((cg/'memory.peak').read_text()),
        events=(cg/'memory.events').read_text(),max_midpoint_abs=maxerr,zlib=zlib.ZLIB_RUNTIME_VERSION))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('gg','maps','crc','out'):p.add_argument(k,type=Path)
    p.add_argument('--affine',action='store_true')
    p.add_argument('--emit',action='store_true')
    a=p.parse_args();run(a.gg,a.maps,a.crc,a.out,a.affine,a.emit)
