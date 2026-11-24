"""Prepare the pinned TinyLlama pilot offline. No network or model refit."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from safetensors import safe_open
from safetensors.torch import save_file
from harpq.device_projection_evidence import CATALOG, checked_file
from harpq.integrity import sha256_file
from harpq.streamed_assets import merge_containers
from harpq.w4_artifacts import verify_files


def prepare(catalog, model, dest):
    data = json.loads(checked_file(catalog,CATALOG).read_text())
    snap = data['artifacts']['harpq-20261103']['snapshot']
    verify_files(snap)
    collection = data['evidence']['collection-20261103']
    h = collection['files']['collection.json']
    teacher = json.loads(checked_file(Path(collection['root'])/'collection.json',h).read_text())
    hashes = teacher['model_asset_sha256']
    verify_files(dict(root=str(model.resolve()), files=hashes))
    root = Path(snap['root'])
    inventory = json.loads((root/'inventory.json').read_text())
    matrices = inventory['matrices']
    sources = {e['name']:root/e['folder'] for e in matrices}
    if inventory['collection_sha256'] != h or len(matrices) != len(sources) or len(sources) != 154:
        raise ValueError('wrong inventory')
    dest.mkdir(mode=0o700)
    print('all pinned inputs verified', flush=True)
    manifest = merge_containers(sources,dest/'weights')
    if {e['id']:e['original_shape'] for e in manifest['matrices']} != {e['name']:e['shape'] for e in matrices}:
        raise ValueError('shape mismatch')
    (dest/'shared').mkdir()
    for filename in hashes.keys() - {'model.safetensors'}:
        checked_file(Path(shutil.copyfile(model/filename,dest/filename)),hashes[filename])
    shared = {}
    names = {'model.embed_tokens.weight','model.norm.weight','lm_head.weight'}
    names.update(f'model.layers.{i}.{n}.weight' for i in range(22)
                 for n in ('input_layernorm','post_attention_layernorm'))
    with safe_open(model/'model.safetensors',framework='pt',device='cpu') as original:
        if set(original.keys()) != names | {n+'.weight' for n in sources}:
            raise ValueError('unexpected source parameter set')
        for i,name in enumerate(sorted(names)):
            t = original.get_tensor(name)
            rel = f'shared/{i:02d}.safetensors'
            def digest(tensor): return hashlib.sha256(memoryview(tensor.numpy()).cast('B')).hexdigest()
            if str(t.dtype) != 'torch.float32': raise ValueError('expected F32')
            raw = digest(t)
            save_file({name:t},str(dest/rel))
            with safe_open(dest/rel,framework='pt') as check:
                v = check.get_tensor(name)
                if v.dtype != t.dtype or v.shape != t.shape or digest(v) != raw:
                    raise ValueError('shared tensor mismatch')
            shared[name] = dict(file=rel,shape=list(t.shape),sha256=sha256_file(dest/rel),
                                dtype='F32',payload_sha256=raw,bytes=t.nbytes)
    if sum(x['bytes'] for x in shared.values()) != 524656640: raise ValueError('wrong shared size')
    receipt = dict(catalog_sha256=CATALOG,seed=20261103,model_files=hashes,
                   manifest_sha256=sha256_file(dest/'weights'/'manifest.json'),shared=shared)
    (dest/'receipt.json').write_text(json.dumps(receipt,sort_keys=True)+'\n')
    print(f"prepared {len(sources)} matrices, {manifest['packet_count']} packets, {len(shared)} shared tensors")


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('catalog','model','output'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seed',type=int,choices=[20261103],default=20261103)
    a=p.parse_args()
    prepare(a.catalog,a.model,a.output)
