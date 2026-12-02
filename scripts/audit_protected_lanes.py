"""Recompute the preregistered protected-lane language gate from private WSL receipts.

From the original study root, set S to the fixed-three-bit bank and R to
the old ladder's 1904 score directory. No new weights or text are needed.
"""
import json
import os
from pathlib import Path as P
import numpy as np
from audit_ffn_floor import scope
from harpq.integrity import sha256_file as H
from learned_gate_external import GGUF, TOOL
from harpq.conditional_up import CAL_INPUT


def audit():
    read=lambda p:json.loads(p.read_bytes())
    s=P(os.environ['S'])/'quality';hist=P(os.environ['R']);q=hist.parent/'q4-native';tmp=P.cwd();rows={};pins={};sessions=[]
    for arm,p,fn,pin in [('static',s,'graph.npz','7fe2985a704f324d1a878b5d8a832f42cf72b406cca11f4bdfc60c3db7a79670'),('old',hist,'graph.npz','0d36e210cd8927e883d2b3bd034616d9cec4df688861b5f3e3ae437f1c6d2cc5'),('q4',q,'q4.npz','f2e4aa5cc32a074f416859c2a0018fe057f329677e33a7a10ff678eb1e2ef06d'),('learned',tmp/'learned/quality','graph.npz',None),('fixed',tmp/'fixed/quality','graph.npz',None)]:
     r=read(p/'result.json');scope(r);sessions.append(r['scope']);assert r['gguf']==GGUF and r['inputs']==CAL_INPUT and H(p/fn)==r['output']
     pins[arm]=H(p/'result.json');assert pin is None or pins[arm]==pin
     if arm=='q4':assert r['tool']==TOOL
     elif arm=='static':ref=r
     elif arm in ('learned','fixed'):
      v=read(p.parent/'oracle.json');assert len(r['tensors'])==291 and r['lib']==ref['lib'] and v['middle_cost']==1673908224
      assert read(p/'reads.json')==[[i,112*327680,112*139264,0] for i in range(32)]
      for k,val in r['tensors'].items():
       if k.endswith(('mlp.gate_proj','mlp.up_proj')):
        i=int(k.split('.')[2]);j=int(k.endswith('up_proj'));assert val==['HQLAN001',i,j,v['matrices'][i][j]]
       else:assert val==ref['tensors'][k]
     with np.load(p/fn) as z:d=z['lz'][:,16:63]-z['known'][:,16:63];assert d.shape==(64,47) and np.isfinite(d).all();rows[arm]=d.mean(1)
    assert len(set(sessions))==5
    ix=np.random.default_rng(620735).integers(64,size=(10000,64));pct=lambda x:float(100*np.expm1(x))
    def comp(other):
     d=rows['learned']-rows[other];return [pct(d.mean()),pct(np.quantile(d[ix].mean(1),.95)),*[pct(a.mean()) for a in np.split(d,2)]]
    effects={k:comp(k) for k in ('q4','fixed','static','old')}
    passed=max(effects['q4'][1:])<=1 and all(max(effects[k][1:])<0 for k in ('static','fixed'))
    v=dict(ppl={k:float(np.exp(a.mean())) for k,a in rows.items()},effects=effects,passed=passed,pins=pins)
    print(json.dumps(v,sort_keys=True))

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("evidence commands require assertions enabled")
    audit()
