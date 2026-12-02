"""Read verified compressed extents directly into bounded RAM; never retain streamed matrices."""
import json
import mmap
import os
from pathlib import Path

import torch as t
from harpq.integrity import sha256_file as digest
from harpq.mistral_gguf_control import layout
from thin_k_expand import emit

INDEX="f2928a17220bdb9fc3cce30a9f23cc9374872c270e48ff60cbde043390d9e303"
SEALS="d571e9fc92d2d31b29cd7d259bddd4c3db41eb3acd3955e69f2203cfedc7d1ca"


class StreamCommon:
    def __init__(self,root,seals,extents,checked_read):
        index=root/"common.json"
        if digest(index)!=INDEX or digest(seals)!=SEALS:
            raise ValueError("unexpected common index or derived seals")
        meta=json.loads(index.read_bytes())
        self.rows=meta["rows"];self.seals=json.loads(seals.read_bytes())
        self.extents=extents(self.rows,meta["size"])
        if set(self.seals)!=set(self.extents) or len(self.rows)!=227:
            raise ValueError("incomplete extent seals")
        self.spec=layout();self._read=checked_read
        self.buf=mmap.mmap(-1,max(n for _,n in self.extents.values()))
        self.fd=os.open(root/"common.pack",os.O_RDONLY|os.O_NOFOLLOW|os.O_DIRECT)
        if os.fstat(self.fd).st_size!=meta["size"]:
            raise OSError("common pack length changed")
        self.calls=self.paid=0
        self.names=[]

    def read(self,name):
        wire=self.spec[name][0]
        body=self._read(lambda off,view:os.preadv(self.fd,[view],off),self.buf,
                        self.extents[wire],self.seals[wire])
        self.paid+=len(body);self.calls+=1;self.names.append(name)
        return body

    def tensor(self,name,work=None):
        wire,shape,heads=self.spec[name]
        body=self.read(name)
        if len(shape)==1:
            return t.frombuffer(body,dtype=t.float32).cuda()
        rows,cols=shape
        weight=(t.empty(shape,device="cuda",dtype=t.float32) if work is None else
                work.view(-1)[:rows*cols].view(rows,cols))
        payload=t.frombuffer(body,dtype=t.uint8).cuda()
        emit[(rows*cols//1024,)](payload,weight,cols,self.rows[wire][3]=="Q6_K",bool(heads),1024,
                                  enable_fp_fusion=False)
        return weight

    def close(self):
        os.close(self.fd)
        self.buf.close()
