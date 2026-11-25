"""Offline fixed-payload Mistral W4 encoder and calibration study, never changes the input pack."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np

from harpq.chunk_codec import reassemble_chunks
from harpq.chunk_container import ChunkedContainerReader, write_chunked_container
from harpq.group_balance import balanced_w4
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from harpq.mistral_quality import RECEIPT_SHA
from run_mistral_pilot import read,save
from run_mistral_quality import OriginalWeights

def require(ok,why):
    if not ok:raise ValueError(why)


def load_pair(folder,name,checksum):
    with ChunkedContainerReader(folder,checksum=checksum) as rd:
        layout=rd.layout(name)
        require(set(rd.layouts)=={name} and layout.stage_count>=2,'wrong projection')
        q=reassemble_chunks(layout,{(s,i):rd.read_chunk(name,s,i)
                            for s in range(2) for i in range(layout.chunk_count)},prefix=2)
    return q


def prepare(a):
    a.out.mkdir(mode=0o700)
    receipt=a.pilot/'full/receipt.json'
    require(sha256_file(receipt)==RECEIPT_SHA,'wrong Mistral pack')
    parts=read(receipt)['parts'];stats={};crc=native_checksum(a.library)
    with ExitStack() as stack:
        source=OriginalWeights(a.pilot/'assets',stack)
        require(len(parts)==224 and parts.keys()==source.shapes.keys(),'incomplete checkpoint')
        for n in sorted(parts):
            orig=a.pilot/'parts'/n
            require(sha256_file(orig/'manifest.json')==parts[n],'wrong input matrix')
            q=load_pair(orig,n,crc)
            new,changed=balanced_w4(source.decode(n,0),q)
            out=a.out/n
            m=write_chunked_container(out,{n:new},checksum=crc)
            reread=load_pair(out,n,crc)
            require(all(np.array_equal(x.scales,y.scales) and np.array_equal(x.packed_codes,y.packed_codes)
                    for x,y in zip(new.stages,reread.stages,strict=True)), 'W4 encode/decode mismatch')
            sizes=lambda manifest:{p['name']:p['size'] for p in manifest['packs']}
            before=sizes(read(orig/'manifest.json'));after=sizes(m)
            require(set(after)=={'boot.pack','base.pack','refine-1.pack'} and
                    all(before[k]==v for k,v in after.items()),'unequal aligned W4 payload')
            stats[n]=dict(changed=changed,weights=q.logical_weight_count,aligned=sum(after.values()),
                          manifest=sha256_file(out/'manifest.json'))
            if len(stats)%7==0:print('verified',len(stats),'/ 224',flush=True)
    save(a.out/'receipt.json',dict(model=RECEIPT_SHA,method='group-sum-one-move-v1',parts=stats))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('pilot','library','out'):p.add_argument('--'+k,type=Path,required=True)
    prepare(p.parse_args())
