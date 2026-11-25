"""Refit the real W6/W8 suffix offline, byte-preserving the audited W2/W4 packets."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from harpq.chunk_codec import decode_chunk
from harpq.chunk_container import ChunkedContainerReader,write_chunked_container
from harpq.group_balance import repair_w4_suffix
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from harpq.quantization import quantize_progressive
from harpq.mistral_quality import RECEIPT_SHA
from harpq.w4_confirmation import CANDIDATE,CAL_AUDIT
from audit_compact_budget import bound,read,require
from mistral_w4_balance import load_pair
from run_mistral_pilot import save
from run_mistral_quality import OriginalWeights


def check_tiles(reader,n,w,pair):
    from harpq.quantization import unpack_2bit
    layout=reader.layout(n)
    require(layout.stage_count==4,'missing suffix')
    for i in (0,layout.chunk_count-1):
        chunk=layout.chunk(i);tile=0 if i==0 else chunk.tile_count-1
        rr=128*chunk.tile_row;cc=128*(chunk.tile_column+tile)
        base=np.zeros((128,128),dtype='f4')
        for s in pair.stages:
            c=s.packed_codes.reshape(w.shape[0],-1)[rr:rr+128,cc//4:cc//4+32]
            base+=unpack_2bit(c.copy(),128*128).reshape(128,128)*s.scales[rr//128,cc//128,:,0,None].astype('f4')
        gold=quantize_progressive(w[rr:rr+128,cc:cc+128]-base,stage_count=2)
        for k,s in enumerate(gold.stages,2):
            data=decode_chunk(layout,i,k,reader.read_chunk(n,k,i))
            codes=data.packed_codes.reshape(128,-1)[:,32*tile:32*(tile+1)].ravel()
            require(np.array_equal(codes,s.packed_codes) and
                    np.array_equal(data.scales[:,tile:tile+1].view('u2'),s.scales.view('u2')),'refitted real tile differs')


def repair(a):
    meta=read(bound(a.cal/'parts/receipt.json',CANDIDATE))['parts']
    cal=read(bound(a.cal/'final-audit.json',CAL_AUDIT))
    require(cal['receipt']==CANDIDATE and cal['gate']['pass'],'unqualified W4')
    old=read(bound(a.pilot/'full/receipt.json',RECEIPT_SHA))['parts'];crc=native_checksum(a.library)
    a.out.mkdir(mode=0o700);rows={}
    with ExitStack() as stack:
        src=OriginalWeights(a.pilot/'assets',stack)
        require(len(meta)==224 and src.shapes.keys()==meta.keys()==old.keys(),'incomplete family')
        for n in sorted(meta):
            p=a.cal/'parts'/n;pm=read(bound(p/'manifest.json',meta[n]['manifest']))
            before=read(bound(a.pilot/'parts'/n/'manifest.json',old[n]))
            pair=load_pair(p,n,crc);w=src.decode(n,0);q=repair_w4_suffix(w,pair)
            dest=a.out/n;m=write_chunked_container(dest,{n:q},checksum=crc)
            require(m['packs'][:3]==pm['packs'] and [(r['name'],r['size']) for r in m['packs']]==
                    [(r['name'],r['size']) for r in before['packs']],'prefix bytes or suffix size changed')
            with ChunkedContainerReader(dest,checksum=crc) as rd:check_tiles(rd,n,w,pair)
            rows[n]=dict(manifest=sha256_file(dest/'manifest.json'),stage_sizes=[v['size'] for v in m['packs'][1:]])
            del q,w,pair
            if len(rows)%7==0:print('verified',len(rows),'/ 224',flush=True)
    save(a.out/'receipt.json',dict(source=RECEIPT_SHA,prefix=CANDIDATE,rule='fit-current-residual-2ls-v1',parts=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('cal','pilot','library','out'):p.add_argument('--'+k,type=Path,required=True)
    repair(p.parse_args())
