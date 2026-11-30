"""Opt-in decode only. Keep split RAM weights in place; ship an activation in each direction."""
from time import perf_counter_ns

import torch
from harpq.k_host import eligible, HostDot
from harpq.integrity import sha256_file
from k_transfer_device import TransferResident


class HostResident(TransferResident):
    def __init__(self, *args, host_lib, host_sha, host_mode, **kwargs):
        if host_mode not in ("fp32", "q8", "q8x2") or sha256_file(host_lib) != host_sha:
            raise ValueError("unknown host dot mode or binary")
        self.mode, self.host_sha = host_mode, host_sha
        self.dot = HostDot(host_lib)
        super().__init__(*args, **kwargs)

    def reset(self):
        super().reset()
        self.host_calls = []

    def scheduled_linear(self, name, x, arm):
        key = self.mapping[name]
        if not eligible(key,self.host,x.numel()//x.shape[-1]):
            return super().scheduled_linear(name,x,arm)
        parts = self.host[key]
        m = self.index[key]
        if not x.is_cuda or x.dtype != torch.float32:
            raise ValueError("host path requires CUDA FP32 activations")
        start = perf_counter_ns()
        vec = x.reshape(-1).contiguous().cpu().numpy()
        copied = perf_counter_ns()
        out = self.dot(m["kind"],parts,*m["shape"],vec,self.mode)
        computed = perf_counter_ns()
        y = torch.from_numpy(out).to(device=x.device).reshape(*x.shape[:-1],-1)
        self.host_calls.append([key,vec.nbytes,out.nbytes,copied-start,computed-copied,perf_counter_ns()-computed])
        if hasattr(self,"warm_dot_start"):self.warm_dot_start=start
        self.traffic.append([key,len(parts),0,0])
        self.sources.append("ram")
        return y

    def stats(self):
        return dict(super().stats(), host=self.host_calls.copy(), host_mode=self.mode, host_sha=self.host_sha)
