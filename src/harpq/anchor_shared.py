"""The exact unquantized auxiliary tensors needed alongside the 224 HQRA projections."""
import hashlib,math,os,stat
import numpy as np
from .mistral_spec import names

SHARED='29fac7cd33c7bb1bc0df6d39574736a5d455246683c63554f89c644bcc1e2b7c'


def shared_shapes():
    _,shared=names(True)
    return {n:([32000,4096] if n in ('model.embed_tokens.weight','lm_head.weight') else [4096])
            for n in sorted(shared)}


def verified_bf16(path,shape,digest):
    size=math.prod(shape)*2
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW),'rb') as f:
        info=os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size!=size:raise ValueError('invalid shared tensor size')
        words=np.fromfile(f,dtype='<u2',count=size//2)
    if words.nbytes!=size or hashlib.sha256(words).hexdigest()!=digest:raise ValueError('shared tensor SHA mismatch')
    return words.reshape(shape)
