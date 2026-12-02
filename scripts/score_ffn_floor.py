"""GPU 0 full-model causal quality reference, layer-major; no serving timing."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear
from anchor_device import attach_shared
from audit_rank_budget import MANIFEST,read
from budget_scope import cgroup
from harpq import mixtral_wsl as wsl
from harpq.anchor_packets import decode_stripe,read_matrix
from harpq.ffn_floor import ARMS,NAMES,base_decode,framed_bill,select_rows
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from qgroup_study import CRC,GPU,write
from score_mistral_anchor import PacketLinear

INPUT='d6d9a69308688ad2ad52c7c459f628fe6c33898af9588351b8276b373d0cef5c'


class Layer:
    def __init__(self):
        self.shifts=torch.tensor([0,2,4,6],device='cuda',dtype=torch.uint8)
        self.proof={};self.routes={a:{} for a in ARMS};self.witness={}

    def load(self,n,m,root,crc,fit):
        ff=n in fit;r,c=m['shape'];d=2 if ff else 4
        ws={k:torch.empty((r,c),device='cuda') for k in (('stock','fit','full') if ff else ('attn',))}
        count=0
        for row,p,cost in read_matrix(root,n,m,d,crc):
            if len(p)!=d:raise ValueError('incomplete prefix')
            w=PacketLinear.expand(self,p,c)
            if not row and not np.array_equal(w.cpu().numpy(),decode_stripe(p,c)):raise ValueError('prefix oracle')
            sl=slice(row,row+128);count+=cost
            ws['full' if ff else 'attn'][sl].copy_(w)
            if ff:
                b,l=p
                if [sha256(z).hexdigest() for z in p]!=fit[n]['hashes'][row//128]:raise ValueError('fit ancestry')
                for k,cent in [('stock',[1.,5.]),('fit',fit[n]['c'])]:
                    ws[k][sl].copy_(torch.from_numpy(base_decode(b,c,cent)))
        if count!=sum(m['size'][:d]):raise ValueError('wrong physical reference bill')
        self.proof[n]=count;self.weights[n]=ws

    def linear(self,n,x,arm):
        w=self.weights[n]
        if 'attn' in w:return linear(x,w['attn'])
        codec,rule=ARMS[arm];rows,cols=w['full'].shape
        i=int(n.split('.')[2]);idx=NAMES.index(n);count=rows//128
        if x.shape!=(64,64,cols):raise ValueError('wrong development input')
        b=linear(x,w[codec]) if rule!='all' else None
        if rule=='none':y=b;k=0;receipt=None
        elif rule=='all':y=linear(x,w['full']);k=count;receipt=None
        else:
            k=count//4
            if rule=='energy':
                energy=b.reshape(64,64,count,128).double().square().sum(-1)
                selected=energy.argsort(dim=-1,descending=True,stable=True)[:,:,:k].sort(-1).values
            else:
                selected=torch.arange(i%4,count,4,device='cuda').expand(64,64,k)
            mask=torch.zeros((64,64,count),dtype=torch.bool,device='cuda').scatter_(-1,selected,True)
            y=torch.where(mask.repeat_interleave(128,-1),linear(x,w['full']),b)
            arr=selected.cpu().numpy().astype('u1')
            if arr[0,32].tolist()!=select_rows(b[0,32].cpu().numpy(),rule,i):raise ValueError('CPU selector')
            receipt=sha256(arr.tobytes()).hexdigest()
            if arm=='energy-fit':
                for key,v in [('x',x),('b',b),('y',y)]:self.witness[f'{key}{idx}']=v[0,32].cpu().numpy().copy()
                self.witness[f'i{idx}']=arr[0,32].copy()
        self.routes[arm][n]=[k,framed_bill(128,cols,list(range(k)),rows),receipt]
        return y


@torch.inference_mode()
def run(a,engine_type=Layer,arms=ARMS,catalog_check=None,*,input_pin=INPUT,input_rows=64,repeat_half=False):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if input_rows not in (16,32,64):raise ValueError('unknown scoring panel size')
    ids=np.frombuffer(bound_bytes(a.inputs,input_pin,input_rows*64*8),'<i8').reshape(input_rows,64)
    if repeat_half:
        from harpq.v4_language_map import double_half,FIRST,LAST
        if input_pin not in (FIRST,LAST):raise ValueError('not a registered calibration half')
        ids=double_half(ids);input_rows=len(ids)
    ix=read(a.pack/'manifest.json',MANIFEST)['matrices'];doc=read(a.fit,a.pin,3<<20)
    if ((doc['manifest']!=MANIFEST if catalog_check is None else not catalog_check(doc))
            or set(doc['matrices'])!=set(NAMES) or sha256_file(a.lib)!=CRC):raise ValueError('source identity')
    e=engine_type();crc=native_checksum(a.lib);net,st,order,_,_=attach_shared(a.shared,ix,e)
    layers=list(net.model.layers);norm=net.model.norm;net.model.norm=torch.nn.Identity();net.model.config.num_hidden_layers=1
    first=net.model.embed_tokens(torch.from_numpy(ids.copy()).cuda());hidden={arm:first for arm in arms}
    for i,layer in enumerate(layers):
        family=order[7*i:7*(i+1)];e.weights={}
        for n in family:e.load(n,ix[n],a.pack,crc,doc['matrices'])
        net.model.layers=torch.nn.ModuleList([layer]);layer.self_attn.layer_idx=0
        for arm in arms:
            st.names.clear();st.prefix=arm
            result=net.model(inputs_embeds=hidden[arm],use_cache=False)
            if result.past_key_values is not None or st.names!=family:raise ValueError('incomplete graph')
            hidden[arm]=result.last_hidden_state
        del e.weights
        print('quality layer',i,flush=True)
    pins={}
    for arm,h in hidden.items():
        known=[];last=[];lz=[];top=[]
        for j in range(0,input_rows,2):
            y=net.lm_head(norm(h[j:j+2]));z=y.double().logsumexp(-1).cpu().numpy()
            raw=y.cpu().numpy()
            if getattr(a,'export_logits',False):
                from harpq.v4_temperature import append_logits
                if arms!=('down60-twopass',):raise ValueError('unexpected export graph')
                append_logits(a.out/'vocabulary.f32',j,raw)
                if j+raw.shape[0]==input_rows:e.extra_receipt['raw_vocab']=sha256_file(a.out/'vocabulary.f32')
            if getattr(a,'phase','')=='reuse-gold' and j==0:
                if arms!=('down60-twopass',):raise ValueError('unregistered dense-prefix export')
                dest=a.out/'prefix.npy'
                with dest.open('xb') as f:np.save(f,raw[0,:22])
                e.extra_receipt['raw_prefix']=sha256_file(dest)
            v=raw.astype('f8');mx=v.max(-1);independent=mx+np.log(np.exp(v-mx[:,:,None]).sum(-1))
            if not np.isfinite(raw).all() or not np.allclose(z,independent,rtol=0,atol=1e-10):raise ValueError('log normalizer')
            known.extend(np.take_along_axis(raw[:,:63],ids[j:j+2,1:,None],-1)[:,:,0])
            lz.extend(independent);last.extend(raw[:,-1]);top.extend(raw.argmax(-1).astype('<u2'))
        file=a.out/(arm+'.npz')
        with file.open('xb') as f:np.savez_compressed(f,known=known,lz=lz,last=last,top=top)
        pins[arm]=sha256_file(file)
    f=a.out/'witness.npz'
    with f.open('xb') as stream:np.savez_compressed(stream,**e.witness)
    write(a.out/'result.json',dict(manifest=MANIFEST,fit=a.pin,inputs=input_pin,gpu=GPU,idle=idle,
          scope=cg.name,host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text(),
          gpu_peak=torch.cuda.max_memory_reserved(),reference_bytes=e.proof,routes=e.routes,pins=pins,witness=sha256_file(f),
          **getattr(e,'extra_receipt',{})))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out'):p.add_argument(n,type=Path)
    p.add_argument('pin');a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
