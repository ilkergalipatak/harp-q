"""Post-hoc diagnostic: independently requantize two non-origin tiles of every projection."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from harpq.chunk_codec import decode_chunk
from harpq.chunk_container import ChunkedContainerReader
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from harpq.mistral_quality import RECEIPT_SHA
from harpq.mistral_spec import SHARDS, names
from harpq.quantization import quantize_progressive
from prepare_mistral_pilot import checked_git_blob


def check(root, library):
    if sha256_file(root/'full/receipt.json')!=RECEIPT_SHA: raise ValueError('changed receipt')
    mapping=json.loads(checked_git_blob(root/'assets/model.safetensors.index.json',
                      '1d76bd3b4dd491998e6f67d1a7b181623ebbf7f9'))['weight_map']
    with ExitStack() as stack:
        files={}
        for filename,(_,h) in SHARDS.items():
            path=root/'assets'/filename
            if sha256_file(path)!=h: raise ValueError('changed checkpoint shard')
            files[filename]=stack.enter_context(safe_open(path,framework='pt',device='cpu'))
        reader=stack.enter_context(ChunkedContainerReader(root/'full/weights',checksum=native_checksum(library)))
        count=0
        for n in sorted(names(True)[0]):
            layout=reader.layout(n); key=n+'.weight'; tensor=files[mapping[key]].get_slice(key)
            rows,cols=layout.original_shape
            for row,col in [(rows//256,cols//256),(rows//128-1,cols//128-1)]:
                tile=tensor[row*128:(row+1)*128,col*128:(col+1)*128].float().numpy()
                portable=quantize_progressive(tile)
                index=row*layout.chunks_per_row+col//layout.chunk_tile_columns
                chunk=layout.chunk(index); off=col-chunk.tile_column
                for stage, expected in enumerate(portable.stages):
                    decoded=decode_chunk(layout,index,stage,reader.read_chunk(n,stage,index))
                    codes=decoded.packed_codes.reshape(128,-1)[:,off*32:(off+1)*32]
                    np.testing.assert_array_equal(codes.ravel(),expected.packed_codes)
                    np.testing.assert_array_equal(decoded.scales[:,off:off+1].view('u2'),expected.scales.view('u2'))
                count+=1
    if count!=448: raise ValueError('wrong diagnostic coverage')
    return dict(receipt_sha256=RECEIPT_SHA, projections=224,tiles=count,stage_checks=count*4,
                rule='middle and bottom-right 128x128 source tiles',packed_codes_and_scale_bits_equal=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('root',type=Path)
    p.add_argument('library',type=Path); p.add_argument('--output',required=True,type=Path)
    a=p.parse_args(); result=check(a.root,a.library)
    with a.output.open('x') as f: json.dump(result,f,sort_keys=True)
    print(result)
