"""Observe only after each production decision. Never feed a replay result to the model."""
import numpy as np
from harpq.integrity import sha256_file
from harpq.selector_witness import selected_sites


class Capture:
    def __init__(self,panel,length):
        self.sites=selected_sites(panel,length);self.rows={}

    def add(self,t,i,g,p,energy,bands):
        key=f't{t}l{i}'
        if key in self.rows or (t,i) not in self.sites:raise ValueError("unexpected selector capture")
        self.rows[key]=dict(gate=g.reshape(-1).cpu().numpy().copy(),perm=np.array(p,copy=True),
                            energy=np.array(energy,copy=True),bands=np.array(bands,copy=True))

    def save(self,out):
        if len(self.rows)!=len(self.sites):raise ValueError("incomplete selector witness")
        dest=out/'selector.npz'
        arrays={k+'_'+f:v for k,row in self.rows.items() for f,v in row.items()}
        with dest.open('xb') as stream:np.savez_compressed(stream,**arrays)
        return sha256_file(dest)
