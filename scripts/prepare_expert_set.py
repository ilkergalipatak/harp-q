"""Split the eight fixture FFNs from the pinned offline Mistral pack. No download/refit."""
import argparse
import json
from pathlib import Path

from harpq.chunk_container import ChunkedContainerReader,write_matrix_subset
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from harpq.mistral_quality import RECEIPT_SHA
from harpq.routed_experts import fixture_matrix


def prepare(full,library,output,*,flat=False):
    receipt=full/'receipt.json';root=full/'weights'
    if sha256_file(receipt)!=RECEIPT_SHA or sha256_file(root/'manifest.json')!=json.loads(receipt.read_bytes())['manifest_sha256']:
        raise ValueError('expected pinned fixture source')
    experts=[]
    with ChunkedContainerReader(root,checksum=native_checksum(library)) as reader:
        if flat:
            write_matrix_subset(output,reader,[fixture_matrix(i,w) for i in range(8) for w in ('w1','w2','w3')])
            return sha256_file(output/'manifest.json')
        output.mkdir(mode=0o700)
        for i in range(8):
            names=[fixture_matrix(i,w) for w in ('w1','w2','w3')]
            path=output/f'expert-{i}'
            write_matrix_subset(path,reader,names)
            experts.append(dict(matrices=names,manifest_sha256=sha256_file(path/'manifest.json')))
    path=output/'expert-set.json'
    with path.open('x') as f: json.dump(dict(version=1,experts=experts),f,sort_keys=True,separators=(',',':'))
    return sha256_file(path)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('full','library','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--flat-control',action='store_true',help='same 24 matrices in one ordinary v2 container')
    a=p.parse_args(); print(prepare(a.full,a.library,a.output,flat=a.flat_control))
