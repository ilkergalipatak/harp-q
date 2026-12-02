"""Frozen A-only FP32 reference worker for the private HQPAIR01 study.

Run from the study's eval directory in the documented input-only WSL scope.
Arguments: pinned ggml-base library, original Q4_K_M GGUF, sealed A input IDs.
The verified/ sibling holds the post-readback Q2 and Q4 packed endpoint rows;
no expanded full-model file, corpus labels or reference logits are required.
This is a quality control; it does not time a single-user decoder.
"""
from score_gguf_control import Weights,compact
from replay_mistral_original_wsl import original_config
from transformers import MistralForCausalLM
from transformers.models.mistral.modeling_mistral import MistralRotaryEmbedding
from harpq.mixtral_wsl import check_idle
import json,torch,numpy as np,os,sys,ctypes as C
from pathlib import Path
from harpq.integrity import sha256_file as H


def run():
    if not __debug__:
        raise RuntimeError('this frozen experiment requires its assertions; do not use -O')
    L,Q,I=map(Path,sys.argv[1:]);v=Path('../verified');assert H(v/'all.json')=='2450cb6809bbe9334e70cbc270ddc3dfc42978add6d7a0ef4151643401127e90'
    pins=json.load(open(v/'all.json'));lib=C.CDLL(str(L));g=os.environ['CUDA_VISIBLE_DEVICES'];ad=check_idle(g)
    def tensor(n,k):
     p=v/f'{i:02}.{n}';assert H(p)==pins[p.name];a=np.fromfile(p,'u1');out=np.empty((14336,4096),'f4')
     fn=getattr(lib,f'dequantize_row_q{k}_K');fn.argtypes=[C.c_void_p,C.c_void_p,C.c_int64];fn.restype=None;fn(a.ctypes.data,out.ctypes.data,out.size)
     return torch.from_numpy(out).cuda()
    def put(m,n,z):m.get_submodule(n).weight=torch.nn.Parameter(z,requires_grad=False)
    with torch.inference_mode():
     torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;cfg=original_config()
     with torch.device('meta'):net=MistralForCausalLM(cfg)
     net.eval();m=net.model;b=m.layers[0];m.layers=torch.nn.ModuleList([b]);cfg.num_hidden_layers=1;m.rotary_emb=MistralRotaryEmbedding(cfg,device='cuda')
     bank=Weights(Q,L);assert H(I)=='420142e0abc4fdba309afab79d8eaef6000a9864701364ac601aab1439278c2f'
     for n in ('model.embed_tokens','model.norm','lm_head'):put(net,n,bank.tensor(n+'.weight'))
     norm=m.norm;m.norm=torch.nn.Identity();ids=np.fromfile(I,'<i8').reshape(64,64);h=dict.fromkeys(('q4','flat','gate','selected'),m.embed_tokens(torch.from_numpy(ids).cuda()))
     assert H(Path('../choice.bits'))=='ff860fd34d3c88d1751bd82b5edd2344141439f1d68ec83651a899530101059d';mask=np.unpackbits(np.fromfile('../choice.bits','u1'),bitorder='little').reshape(32,112)
     for i in range(32):
      w={};tag=f'model.layers.{i}.'
      for n in [k for k in bank.spec if k.startswith(tag)]:
       z=bank.tensor(n);k=n[len(tag):].removesuffix('.weight');put(b,k,z)
       if k in ('mlp.up_proj','mlp.gate_proj'):w[k]=z
      G='mlp.gate_proj';U='mlp.up_proj';gi=tensor('gate',2);ui=tensor('up',2);lo=tensor('q2',2);hi=tensor('q4',4);sel=torch.from_numpy(mask[i].repeat(128).astype(bool)).cuda()[:,None]
      for arm,(gw,uw) in zip(h,[(w[G],w[U]),(w[G],ui),(gi,w[U]),(torch.where(sel,lo,hi),torch.where(sel,hi,lo))]):
       put(b,G,gw);put(b,U,uw);h[arm]=m(inputs_embeds=h[arm],use_cache=False).last_hidden_state
      print(i,flush=True)
     result={k:compact(net,norm,y,ids,Path(k+'.npz')) for k,y in h.items()}
     cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split(':')[-1].lstrip('/')
     json.dump(dict(pins=result,scope=cg.name,gpu=g,idle=ad,host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text(),gpu_peak=torch.cuda.max_memory_reserved()),open('result.json','x'))


if __name__ == '__main__':
    run()
