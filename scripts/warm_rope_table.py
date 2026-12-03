"""Matched warm-only resource pilot. Tables contain architecture constants, not token inputs."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch as t
from certify_thin_common import GPU,admit,gpu_lock
from replay_mistral_original_wsl import original_config
from transformers.models.mistral.modeling_mistral import MistralRotaryEmbedding
from rope_window import validate_table,window


def dump(path,data):
    with path.open('x') as f:json.dump(data,f,sort_keys=True)


def fp(a):
    return sha256(a.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def prepare():
    with gpu_lock(GPU),t.inference_mode():
        cg,idle=admit()
        m=MistralRotaryEmbedding(original_config(),device='cuda')
        assert m.rope_type=='default' and m.attention_scaling==1 and m.inv_freq.shape==(64,)
        x=t.empty((1,1,128),device='cuda',dtype=t.float32)
        pos=t.arange(256,device='cuda',dtype=t.int64).view(1,-1)
        pair=t.stack(m(x,pos),dim=0)
        assert pair.shape==(2,1,256,128) and t.isfinite(pair).all().item()
        assert t.equal(pair[...,:64],pair[...,64:])
        for width in (1,16):
            for i in range(0,256,width):
                other=t.stack(m(x,pos[:,i:i+width]),dim=0)
                assert t.equal(pair[:,:,i:i+width].view(t.int32),other.view(t.int32))
        data=pair.cpu().contiguous().numpy().tobytes()
        pin=sha256(data).hexdigest();validate_table(data,pin)
        with open('rope.f32','xb') as f:f.write(data)
        dump(Path('prep.json'),dict(inv=fp(m.inv_freq),table=pin,bytes=len(data),rows=256,
                                    gpu=GPU,idle=idle,scope=cg.name,compared_windows=[256,16]))


class Done(Exception):
    pass


def trial(mode):
    import run_cold_loan
    import run_packed_thin as packed
    assert mode in ('base','table')
    prior=packed.history
    def warm(e,b,net,state,order,ids,old,**kwargs):
        assert old['warm'] and old['row']==4
        m=net.model.rotary_emb;stock=m.forward;uploaded=inv_check=pos_bytes=hits=fallback=0
        table=None;pin=None;freq=None
        if mode=='table':
            folder=Path(os.environ['QO'])/'rope-prep'
            report=json.loads((folder/'prep.json').read_bytes())
            data=bytearray((folder/'rope.f32').read_bytes())
            validate_table(data,report['table']);pin=report['table']
            assert type(m) is MistralRotaryEmbedding and m.rope_type=='default' and m.attention_scaling==1
            freq=m.inv_freq;assert fp(freq)==report['inv'];inv_check=freq.nbytes
            table=t.frombuffer(data,dtype=t.float32).reshape(2,1,256,128).to(freq.device)
            uploaded=table.nbytes;del data
        def lookup(x,position_ids):
            nonlocal pos_bytes,hits,fallback
            if (table is not None and m.inv_freq is freq and m.rope_type=='default' and m.attention_scaling==1
                    and x.device==table.device==position_ids.device and x.dtype==t.float32
                    and position_ids.dtype==t.int64 and position_ids.ndim==2 and position_ids.size(0)==1
                    and 0<position_ids.numel()<=256):
                actual=position_ids[0].cpu().tolist();pos_bytes+=position_ids.nbytes
                s=window(actual)
                if s is not None:
                    hits+=1;return table[0,:,s,:],table[1,:,s,:]
            fallback+=1;return stock(x,position_ids)
        from contextlib import nullcontext
        with (patch.object(m,'forward',lookup) if mode=='table' else nullcontext()):
            r=prior(e,b,net,state,order,ids,old,**kwargs)
        assert len(r['steps'])==9 and (hits,fallback,uploaded,inv_check,pos_bytes)==(
                (9,0,262144,256,192) if mode=='table' else (0,0,0,0,0))
        assert [s['hashes'] for s in r['steps']]==[s[11:13] for s in old['steps']]
        assert len(b.ram.values)==29 and b.ram.bytes==400490496 and b.cache.bytes==1073479680
        dump(Path('warm.json'),dict(mode=mode,row=4,hashes=[s['hashes'] for s in r['steps']],table=pin,
            hits=hits,fallback=fallback,extra_h2d=uploaded,extra_d2h=inv_check+pos_bytes,
            guest_observed=[s['guest'] for s in r['steps']],
            pack_bill=[[s['common'],s['gates'],s['projection_h2d']] for s in r['steps']]))
        raise Done()
    with patch.object(packed,'history',warm):
        try:run_cold_loan.run(0,'base',False)
        except Done:return
    raise ValueError('did not stop after warm control')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    if sys.argv[1:] == ['prepare']:prepare()
    elif len(sys.argv)==2:trial(sys.argv[1])
    else:raise ValueError('expected prepare/base/table')
