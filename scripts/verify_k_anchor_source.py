"""Independent pre-conversion HF/F16 witness for rotary row identity; CPU only."""
import argparse,json
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from safetensors import safe_open
import gguf
from harpq.integrity import sha256_file
from harpq.mistral_spec import SHARDS


def run(a):
    reader=gguf.GGUFReader(a.f16)
    values={t.name:t for t in reader.tensors}
    mapping={};count=wrong=0
    with ExitStack() as stack:
        for n,(size,h) in SHARDS.items():
            p=a.shards/n
            if p.stat().st_size!=size or sha256_file(p)!=h:raise ValueError('wrong original shard')
            f=stack.enter_context(safe_open(p,framework='pt',device='cpu'))
            for key in f.keys():mapping[key]=f
        for i in range(32):
            for role,heads in [('q',32),('k',8)]:
                name=f'model.layers.{i}.self_attn.{role}_proj.weight'
                original=mapping[name].get_tensor(name).half().numpy().reshape(heads,128,4096)
                t=values[f'blk.{i}.attn_{role}.weight']
                if t.tensor_type.name!='F16':raise ValueError('bad F16 conversion control')
                physical=t.data.reshape(original.shape)
                # Within each head the source's first and second half are interleaved in GGUF.
                if not (np.array_equal(original[:,:64],physical[:,::2]) and
                        np.array_equal(original[:,64:],physical[:,1::2])):
                    raise ValueError('wrong rotary row order: '+name)
                wrong+=int(np.count_nonzero(original!=physical));count+=original.size
    if count!=671088640 or not wrong:raise ValueError('incomplete or non-discriminating control')
    print(json.dumps(dict(weights=count,matrices=64,mismatches=0,without_reorder=wrong,
                          f16_gguf=sha256_file(a.f16),shards=SHARDS),sort_keys=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('shards',type=Path);p.add_argument('f16',type=Path)
    run(p.parse_args())
