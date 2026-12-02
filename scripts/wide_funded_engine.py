"""Single-token joint reader for the 30/30/30/2 leaf allocation."""
import numpy as np
import torch
from harpq.leaf_ladder import leaf_span
from harpq.wide_live import CAPACITY, PrefixProof, layout, transfers, unpack_prefix
from replay_channel_bands import DirectGeometryError, ShortExtentError


def wide(base):
    class Wide(base):
        capacity=CAPACITY

        def setup(self,a,*args):
            super().setup(a,*args)
            self.proof=PrefixProof() if a.proof else None

        def select(self,power):
            return power.argsort(descending=True,stable=True)[:30].tolist()

        def gather(self,i,up,ids):
            parent=self.reader.ff.admitted[up,'g0'];down=up.replace('up_proj','down_proj')
            pages=self.cat[str(i)]['pages'];good=[];faults=[];guest=hits=0
            for slot,k in sorted(enumerate(ids),key=lambda v:v[1]):
                off,n,h=layout(slot)
                try:blob,z=self.direct(self.a.joint/f'L{i:02d}.joint',*leaf_span(k,h))
                except FileNotFoundError:faults.append([k,'missing']);continue
                except (DirectGeometryError,ShortExtentError):faults.append([k,'incomplete']);continue
                guest+=z;args=blob,pages[k],h,up,down,k,parent[k],self.crc
                if self.proof is None:part=unpack_prefix(*args)
                else:
                    part,hit=self.proof.open(*args);hits+=hit
                if part is None:faults.append([k,'invalid']);continue
                self.host_stage[off:off+n]=np.frombuffer(part,'u1');good.append(k)
            return good,faults,guest,hits

        def finish_children(self,i,ids,batch):
            good,faults,guest,hits=batch;slots,spans=transfers(ids,good)
            for off,n in spans:self.child[off:off+n].copy_(self.stage[off:off+n])
            self.slot.copy_(torch.from_numpy(slots))
            self.route.append(dict(layer=i,ids=ids,faults=faults,read=guest,
                                   h2d=sum(n for _,n in spans),slot_bytes=slots.nbytes,
                                   **(dict(proof_hits=hits) if self.proof is not None else {})))
    return Wide
