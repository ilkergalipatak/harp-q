"""Packed residual-only residence; arithmetic and actual verified reads stay shared."""
import numpy as np
import torch
from harpq.marian_band_cache import BandResidence, CAPS, CODE
from run_marian_bands import Projection


class CachedProjection(Projection):
    def __init__(self,a,i,bias,seal,fixed,cell):
        super().__init__(a,i,bias,seal,fixed)
        g,h=CAPS[cell]
        self.tags=BandResidence(g,h)
        self.host=torch.empty((h,CODE),dtype=torch.uint8,pin_memory=True)
        self.register_buffer("device_codes",torch.empty((g,CODE),dtype=torch.uint8,device="cuda"))
        if not self.host.is_pinned() or self.device_codes.get_device()!=0:
            raise RuntimeError("wrong retained-code arena")
        self.events=[]

    def _stage(self,slot,payload):
        self.host[slot].numpy()[:]=np.frombuffer(payload,"u1")

    def _upload(self,h,g):
        dst=self.device_codes[g]
        dst.copy_(self.host[h],non_blocking=False)
        return dst.numel()*dst.element_size()

    def get_codes(self,band,device):
        if device!=self.device_codes.device:raise ValueError("different activation device")
        slot,event=self.tags.resolve(band,self.reader.fetch,self._stage,self._upload)
        self.events.append(event)
        # Cache-specific transfers are recorded above, not by the legacy no-cache bill.
        return (None if slot is None else self.device_codes[slot]),[]
