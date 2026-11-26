"""Offline CPU referee using the installed safetensors reader, not our slab decoder."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.repaired_envelope import PACKAGE


def compare(package,report_path,compact):
    from safetensors import safe_open
    import torch
    receipt=json.loads(bound_bytes(package/'receipt.json',PACKAGE,1<<20))
    source=package/'shared/lm_head.weight.safetensors'
    pin=receipt['shared']['lm_head.weight']['sha256'];r=json.loads(report_path.read_bytes())
    digest=sha256_file(compact);fmt=r['exact_format']
    if (r['package']!=PACKAGE or fmt not in ('BF16','F16') or r['source_sha256']!=pin or sha256_file(source)!=pin
            or r['file_sha256']!=digest or r['compact_payload_bytes']!=262144000 or r['shape']!=[32000,4096]
            or r['slab_rows']!=128 or len(r['slab_sha256'])!=250 or compact.stat().st_size!=262148096):
        raise ValueError('unexpected package, format or head identity')
    payload=sha256();words=0;key='lm_head.weight'
    with safe_open(source,framework='pt',device='cpu') as a,safe_open(compact,framework='pt',device='cpu') as b:
        if a.keys()!=[key] or b.keys()!=[key]:raise ValueError('unexpected tensors')
        wide,narrow=a.get_slice(key),b.get_slice(key)
        if wide.get_shape()!=[32000,4096] or narrow.get_shape()!=wide.get_shape():raise ValueError('wrong geometry')
        for i,block in enumerate(r['slab_sha256']):
            start=i*128
            x=wide[start:start+128];y=narrow[start:start+128]
            if (x.dtype!=torch.float32 or y.dtype!=({'BF16':torch.bfloat16,'F16':torch.float16}[fmt])
                    or not torch.isfinite(x).all().item()
                    or not torch.equal(x.view(torch.int32),y.float().view(torch.int32))):
                raise ValueError(f'compact tensor changed original FP32 bits in slab {i}')
            data=y.contiguous().view(torch.uint8).numpy()
            if sha256(data).hexdigest()!=block:raise ValueError('wrong logical slab hash')
            payload.update(data);words+=x.numel()
    if words!=131072000 or payload.hexdigest()!=r['compact_sha256']:raise ValueError('incomplete reference coverage')
    return dict(values_compared=words,slabs=250,format=fmt,compact=digest,payload=payload.hexdigest(),
                original=pin,receipt=PACKAGE,probe=sha256_file(report_path),bit_mismatches=0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('package','report','compact','new_result'):p.add_argument(key,type=Path)
    a=p.parse_args();result=compare(a.package,a.report,a.compact)
    with a.new_result.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
