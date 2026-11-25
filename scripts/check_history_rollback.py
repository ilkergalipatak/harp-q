"""CUDA-only adversarial KV witness, run outside timing. All comparisons take place on the device."""
import json

import torch
from transformers.cache_utils import DynamicCache


def check():
    if not torch.cuda.is_available():raise RuntimeError('requires a real CUDA device')
    def add(cache, ids):
        t=torch.tensor(ids,device='cuda',dtype=torch.float32).reshape(1,1,-1,1)
        for layer in range(32):
            key=(t+4096*layer).expand(1,8,-1,128).contiguous()
            cache.update(key,-key-1,layer)
    results=[]
    for n in range(1,5):
        serial=DynamicCache();trial=DynamicCache()
        for c in (trial,serial):add(c,list(range(16)))
        group=[17,18,19,20];add(trial,group)
        trial.crop(16+n);add(serial,group[:n])
        for c in (trial,serial):add(c,[256,257])
        if trial._seen_tokens!=18+n or trial.get_seq_length()!=18+n:raise RuntimeError('stale cache cursor')
        tensors=(*trial.key_cache,*trial.value_cache)
        if len(tensors)!=64 or any(not x.is_cuda or not torch.equal(x,y) for x,y in
                zip(tensors,(*serial.key_cache,*serial.value_cache),strict=True)):
            raise RuntimeError('rejected suffix polluted the next real token')
        results.append(dict(keep_trial_inputs=n,compared=len(tensors),length=trial.get_seq_length()))
    return dict(device=torch.cuda.get_device_name(),torch=torch.__version__,results=results)


if __name__=='__main__':
    with torch.inference_mode():print(json.dumps(check(),sort_keys=True))
