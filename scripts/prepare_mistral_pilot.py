"""Offline conversion: real checkpoint shards -> a single verified progressive container."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
from harpq.chunk_container import write_chunked_container
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum,quantize_aligned
from harpq.mistral_spec import REVISION,SHARDS,TOKENIZER_FILES,names,check_layer_gate
from harpq.quantization import quantize_progressive
from harpq.streamed_assets import merge_containers


def checked_git_blob(path,expected):
    data=path.read_bytes()
    if hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()!=expected:
        raise ValueError(f'changed pinned file: {path.name}')
    return data


def prepare(root,lib,full):
    assets=root/'assets'
    projections,common=names(full)
    crc=native_checksum(lib)
    parts=root/'parts'; parts.mkdir(exist_ok=True)
    out=root/('full' if full else 'block')
    prior={}
    if full:
        gate=json.loads((root/'layer0-pass.json').read_text()); check_layer_gate(gate)
        block=root/'block'/'receipt.json'
        if sha256_file(block)!=gate['receipt_sha256']: raise ValueError('changed block evidence')
        prior=json.loads(block.read_text())['parts']
    out.mkdir(mode=0o700); (out/'shared').mkdir()
    idx=json.loads(checked_git_blob(assets/'model.safetensors.index.json','1d76bd3b4dd491998e6f67d1a7b181623ebbf7f9'))
    all_proj,all_shared=names(True)
    weight_map=idx['weight_map']
    if set(weight_map)!={n+'.weight' for n in all_proj}|all_shared or set(weight_map.values())!=SHARDS.keys():
        raise ValueError('unexpected shard index')
    config=checked_git_blob(assets/'config.json','f4989f072a7f517d01d479eb1685c6e50e014f88')
    (out/'config.json').write_bytes(config)
    if full:
        for file,digest in TOKENIZER_FILES.items():
            if len(digest)==40: checked_git_blob(assets/file,digest)
            elif sha256_file(assets/file)!=digest: raise ValueError(f'changed tokenizer: {file}')
            shutil.copyfile(assets/file,out/file)
    selected={n+'.weight' for n in projections}|common
    needed={weight_map[n] for n in selected}
    if not full and needed!={next(iter(SHARDS))}: raise ValueError('unexpected first shard')
    shared,manifests={},{}
    for shard in sorted(needed):
        path=assets/shard; size,h=SHARDS[shard]
        if path.stat().st_size!=size or sha256_file(path)!=h: raise ValueError(f'wrong shard {shard}')
        with safe_open(path,framework='pt',device='cpu') as source:
            for key in sorted(n for n in selected if weight_map[n]==shard):
                name=key.removesuffix('.weight')
                dest=parts/name
                if name in prior:
                    if sha256_file(dest/'manifest.json')!=prior[name]: raise ValueError('changed extracted matrix')
                    manifests[name]=prior[name]
                    continue
                w=source.get_tensor(key)
                if key in common:
                    file='shared/'+key+'.safetensors'
                    dense=w.float()
                    save_file({key:dense},str(out/file))
                    shared[key]=dict(file=file,sha256=sha256_file(out/file),bytes=dense.nbytes)
                    del dense
                else:
                    q=quantize_aligned(w)
                    # Compare a real tile from every matrix and all four stages to portable NumPy.
                    tile=quantize_progressive(w[:128,:128].float().numpy())
                    for a,b in zip(q.stages,tile.stages,strict=True):
                        np.testing.assert_array_equal(a.packed_codes.reshape(w.shape[0],-1)[:128,:32].ravel(),b.packed_codes)
                        np.testing.assert_array_equal(a.scales[:1,:1].view('u2'),b.scales.view('u2'))
                    write_chunked_container(dest,{name:q},checksum=crc)
                    manifests[name]=sha256_file(dest/'manifest.json')
                    del q
                    if len(manifests)%7==0: print('packed',len(manifests),'/',len(projections),flush=True)
                del w
    if set(manifests)!=projections or set(shared)!=common: raise ValueError('incomplete export')
    m=merge_containers({n:parts/n for n in projections},out/'weights',checksum=crc)
    expected=47104 if full else 1472
    if m['packet_count']!=expected: raise ValueError('unexpected packet count')
    receipt=dict(revision=REVISION,full=full,parts=manifests,shared=shared,
                 source_sha256={s:SHARDS[s][1] for s in needed},config_sha256=sha256_file(out/'config.json'),
                 manifest_sha256=sha256_file(out/'weights'/'manifest.json'),packet_count=expected,
                 tokenizer_sha256={f:sha256_file(out/f) for f in TOKENIZER_FILES} if full else {})
    (out/'receipt.json').write_text(json.dumps(receipt,sort_keys=True)+'\n')
    print('verified',len(projections),'projections',expected,'packets',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path); p.add_argument('library',type=Path); p.add_argument('--full',action='store_true')
    a=p.parse_args(); prepare(a.root,a.library,a.full)
