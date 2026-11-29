"""Offline export of blocks 1,2 from exactly two verified shards; no model downloads."""
from contextlib import ExitStack
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from harpq.checkpoint_block import ATTN, SHARED, expert_names
from harpq.chunk_container import write_chunked_container
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum,quantize_aligned
from harpq.mixtral_depth import SECOND,SECOND_SIZE,SECOND_SHA,THIRD,THIRD_SIZE,THIRD_SHA,OLD_PINS,layer_keys
from harpq.mixtral_plan import CONFIG_SHA,FIRST,FIRST_SHA,FIRST_SIZE,INDEX_SHA,REVISION
from harpq.mixtral_wsl import TRACE_SHA,check_idle,gpu_lock,verify_cuda_mask
from harpq.moe_demand import seal_groups
from harpq.quantization import quantize_progressive
from mixtral_panel_inputs import RECEIPT,TABLE
from prepare_mixtral_block import dump,geometry,require


def sources(meta,first,second,stack,third=None):
    require(sha256_file(meta/'config.json')==CONFIG_SHA and sha256_file(meta/'index.json')==INDEX_SHA,'metadata digest')
    index=json.loads((meta/'index.json').read_bytes())['weight_map']
    files={}
    shards=[(first,FIRST,FIRST_SIZE,FIRST_SHA),(second,SECOND,SECOND_SIZE,SECOND_SHA)]
    if third is not None:shards.append((third,THIRD,THIRD_SIZE,THIRD_SHA))
    for path,name,size,digest in shards:
        require(path.name==name and path.stat().st_size==size and sha256_file(path)==digest,'wrong source shard')
        f=stack.enter_context(safe_open(path,framework='pt',device='cpu'))
        require(set(f.keys())=={k for k,v in index.items() if v==name},'shard inventory mismatch')
        files[name]=f
    return index,files


def export(layer,path,layout,index,files,crc):
    keys=layer_keys(index,layer)
    def weight(n):
        key=keys[n+'.weight'];w=files[index[key]].get_tensor(key)
        require(w.dtype==torch.bfloat16 and tuple(w.shape)==layout[n],'bad source tensor '+key)
        return w
    path.mkdir();(path/'experts').mkdir()
    save_file({n+'.weight':weight(n).float() for n in SHARED},str(path/'shared.safetensors'))
    catalog=[];hashes={}
    for group,names in [('attention',ATTN),*[(f'experts/expert-{i}',expert_names(i)) for i in range(8)]]:
        mats={}
        for n in names:
            w=weight(n);q=quantize_aligned(w);tile=quantize_progressive(w[:128,:128].float().numpy())
            for a,b in zip(q.stages,tile.stages,strict=True):
                np.testing.assert_array_equal(a.packed_codes.reshape(w.shape[0],-1)[:128,:32].ravel(),b.packed_codes)
                np.testing.assert_array_equal(a.scales[:1,:1].view('u2'),b.scales.view('u2'))
            mats[n]=q
        write_chunked_container(path/group,mats,checksum=crc)
        h=sha256_file(path/group/'manifest.json');hashes[group]=h
        if group!='attention':catalog.append(dict(matrices=list(names),manifest_sha256=h))
        print('packed',layer,group,flush=True)
    dump(path/'experts/expert-set.json',dict(version=1,experts=catalog))
    dump(path/'receipt.json',dict(layer=layer,revision=REVISION,shards=[FIRST_SHA,SECOND_SHA]+([THIRD_SHA] if layer>=3 else []),index=INDEX_SHA,
         source_keys=keys,attention=hashes['attention'],catalog=sha256_file(path/'experts/expert-set.json'),
         shared=sha256_file(path/'shared.safetensors')))
    receipt=sha256_file(path/'receipt.json')
    return dict(receipt=receipt,table=seal_groups(path,receipt))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('first','second','meta','lib','out','base-package'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--third',type=Path);p.add_argument('--prior-packs',type=Path)
    p.add_argument('--gpu',required=True);a=p.parse_args()
    require((a.third is None)==(a.prior_packs is None),'extension needs prior verified packages')
    require(sha256_file(a.lib)==TRACE_SHA and sha256_file(a.base_package/'receipt.json')==RECEIPT
            and sha256_file(a.base_package/'demand-set.json')==TABLE,'wrong runtime or block zero')
    with gpu_lock(a.gpu),ExitStack() as stack:
        check_idle(a.gpu);verify_cuda_mask(a.gpu)
        index,files=sources(a.meta,a.first,a.second,stack,a.third)
        layout=geometry(json.loads((a.meta/'config.json').read_bytes()))
        a.out.mkdir();pins=[dict(receipt=RECEIPT,table=TABLE)]
        if a.third:
            require(sha256_file(a.prior_packs/'pins.json')==OLD_PINS,'prior package pins')
            pins=json.loads((a.prior_packs/'pins.json').read_bytes())
            for i in (1,2):(a.out/str(i)).symlink_to((a.prior_packs/str(i)).resolve(),target_is_directory=True)
        for i in ((3,4) if a.third else (1,2)):pins.append(export(i,a.out/str(i),layout,index,files,native_checksum(a.lib)))
        dump(a.out/'pins.json',pins)
