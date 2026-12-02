"""WSL-only HQGRP001 pilot: prepare, verify, or time a complete replacement child bank."""
import argparse
import fcntl
import itertools
import json
import os
from hashlib import sha256
from pathlib import Path

import torch

import clock_three_bit_decode as clock
from budget_scope import cgroup
from harpq.grouped_child import analyze, catalog, inverse_digest, open_catalog, reorder, sibling_order
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import check_idle, gpu_lock, verify_cuda_mask
from harpq.recoverable_pairs import CHILD, RECORD, checked_plan

PACK = "bdf23f03cc003744441f7b3e850013511d394d54b498c93610214f71cd4270dd"
CAT = "1130bc4a0680b2077e11781110319995d2c5c51738aacd17d837b7308814d07a"
ARMS = ("static","harp","group")


def parts():
    b=clock.env("B")
    return ((b/"manifest.json").read_bytes(),(b/"centers.f32").read_bytes(),
            checked_plan("stride",clock.env("M").read_bytes()))


def child_ok(index,crc,row,body):
    _,expected,parent,digest,dependency=RECORD.unpack_from(index,RECORD.size*row)
    if parent!=dependency or crc(body)!=expected or sha256(body).digest()!=digest:
        raise ValueError(f"invalid logical child {row}")


def prepare(root):
    cgroup(4)
    bank=clock.Banks()
    manifest,centers,mask=parts()
    src=clock.env("B")/"res.pack"
    grouped=root/"group.pack"
    with src.open("rb") as f, grouped.open("xb") as out:
        reorder(f,out,mask,CHILD)
    if sha256_file(grouped)!=PACK:
        raise ValueError("replacement pack hash mismatch")
    with grouped.open("rb") as f:
        old=inverse_digest(f,mask,CHILD,lambda i,b:child_ok(bank.ix[0],bank.crc,i,b))
    if old!=sha256_file(src):
        raise ValueError("inverse layout differs from original")
    with (root/"catalog.bin").open("xb") as f:
        f.write(catalog(manifest,centers,mask,PACK))
    if sha256_file(root/"catalog.bin")!=CAT:
        raise ValueError("catalog identity mismatch")


class GroupBanks(clock.Banks):
    def __init__(self):
        super().__init__()
        root=clock.env("EX")
        manifest,centers,self.mask=parts()
        p=root/"group.pack"
        if sha256_file(p)!=PACK or sha256_file(root/"catalog.bin")!=CAT:
            raise ValueError("unadmitted layout")
        open_catalog((root/"catalog.bin").read_bytes(),manifest,centers,self.mask,PACK)
        self.fd=os.open(p,os.O_RDONLY|os.O_DIRECT|os.O_NOFOLLOW)
        assert fcntl.fcntl(self.fd,fcntl.F_GETFL)&os.O_DIRECT
        self.todo=[]
        self.start=None
        self.group=False
        self.calls=0

    def read(self,name,row,count):
        if not self.group or name!="res.pack":
            if self.todo:
                raise ValueError("unfinished grouped read")
            self.calls+=1
            data=super().read(name,row,count)
            if self.group:
                assert name=="base.pack" and count==8 and row%8==0
                self.start=row
            return data
        if count!=1:
            raise ValueError("expected one logical child")
        if not self.todo:
            if self.start is None:
                raise ValueError("missing parent group")
            mask=self.mask[self.start//8]
            self.todo=[self.start+j for j in sibling_order(mask)[:mask.bit_count()]]
            if not self.todo or self.todo[0]!=row:
                raise ValueError("unexpected first child")
            n=CHILD*len(self.todo)
            with memoryview(self.buf)[:n] as view:
                if os.preadv(self.fd,[view],self.start*CHILD)!=n:
                    raise ValueError("short grouped direct read")
            self.total+=n
            self.calls+=1
            self.off=0
            self.start=None
        if self.todo.pop(0)!=row:
            raise ValueError("unexpected logical child")
        item=self.buf[self.off:self.off+CHILD]
        self.off+=CHILD
        child_ok(self.ix[0],self.crc,row,item)
        return bytearray(item)


def exact():
    gpu=clock.g.GPU
    with gpu_lock(gpu),torch.inference_mode(),torch.jit.optimized_execution(False):
        cg=cgroup(4)
        idle=check_idle(gpu)
        verify_cuda_mask(gpu)
        torch.cuda.set_per_process_memory_fraction((16<<30)/torch.cuda.get_device_properties(0).total_memory,0)
        engine=clock.Engine(GroupBanks)
        engine.arm="harp"
        for layer in range(32):
            engine.disk.group=False
            engine.fill(layer)
            expected=engine.w.clone()
            engine.disk.group=True
            engine.fill(layer)
            assert torch.equal(expected.view(torch.int32),engine.w.view(torch.int32))
            del expected
        assert not engine.disk.todo and engine.disk.calls==3248 and engine.disk.total==2*(1596<<20)
        with (clock.env("EX")/"exact.json").open("x") as f:
            json.dump(dict(gpu=gpu,scope=cg.name,matrices=64,scalars=engine.w.numel()*32,
                           calls=engine.disk.calls,bytes=engine.disk.total,idle=idle),f,sort_keys=True)


def trial(e,net,state,order,ids,refs,cg,live):
    witness=json.loads((clock.env("EX")/"exact.json").read_bytes())
    assert witness["gpu"]==clock.g.GPU and witness["scalars"]==3758096384 and witness["matrices"]==64
    permutations=list(itertools.permutations(ARMS))
    for row in range(-1,6):
        for arm in permutations[max(0,row)]:
            e.disk.group=arm=="group"
            ref=refs["harp" if e.disk.group else arm]
            rec=clock.request(e,net,state,order,ids,ref,arm,6 if row<0 else row,row<0,layout_witness=True)
            rec.update(peak=torch.cuda.max_memory_reserved(),scope=cg.name,common=live)
            with Path(f"{row}.{arm}.json").open("x") as f:
                json.dump(rec,f,sort_keys=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","exact","clock","audit"))
    mode=p.parse_args().mode
    if mode=="prepare":
        prepare(clock.env("EX"))
    elif mode=="exact":
        exact()
    elif mode=="clock":
        clock.run(disk_factory=GroupBanks,trial=trial)
    else:
        done=json.loads(Path("done.json").read_bytes())
        check=json.loads((clock.env("EX")/"exact.json").read_bytes())
        verify_admission(clock.g.GPU,done["idle"])
        events=dict(x.split() for x in done["events"].splitlines())
        assert events["oom"]==events["oom_kill"]=="0" and done["gpu"]==check["gpu"]==clock.g.GPU
        assert done["host"]<=4<<30 and done["device"]<=16<<30 and check["scalars"]==3758096384
        rows=[json.loads(Path(f"{r}.{a}.json").read_bytes()) for r in range(-1,6)
              for a in list(itertools.permutations(ARMS))[max(r,0)]]
        assert all(t["scope"]==done["scope"] and t["peak"]<=done["device"] for t in rows)
        print(json.dumps(analyze(rows),sort_keys=True))
