"""Send only the requested projection's first quarter from resident RAM to an existing slot."""
from time import perf_counter_ns

import torch
from harpq.k_anchor import WIDTH
from harpq.k_host import eligible
from harpq.k_stripe import quarters
from k_host_device import HostResident
from k_transfer_device import TransferPair


class StripeResident(HostResident):
    def __init__(self, *args, stripe_mode, **kwargs):
        if stripe_mode not in ("serial", "overlap") or kwargs.get("host_mode") != "q8x2":
            raise ValueError("unknown striped FFN variant")
        self.stripe_mode = stripe_mode
        self.stripe_event = torch.cuda.Event()
        super().__init__(*args, **kwargs)

    def reset(self):
        super().reset()
        self.stripes = []

    def scheduled_linear(self, name, x, arm):
        key = self.mapping[name]
        if arm != "full" or not eligible(key, self.host, x.numel() // x.shape[-1]):
            return super().scheduled_linear(name, x, arm)
        kind, (rows, cols) = self.index[key]["kind"], self.index[key]["shape"]
        parts = self.host[key]
        if rows % 512 or cols % 256 or len(parts) != len(WIDTH[kind]):
            return super().scheduled_linear(name, x, arm)
        if not x.is_cuda or x.dtype != torch.float32:
            raise ValueError("expected single CUDA FP32 activation")
        gpu, host = quarters(kind, parts, rows, cols)
        if self.ring is None:
            self.ring = TransferPair(self.capacity, shared_stream=self.shared_stream)
        start = perf_counter_ns()
        vec = x.reshape(-1).contiguous().cpu().numpy()
        copied = perf_counter_ns()
        planes = self.ring.upload(gpu, WIDTH[kind])
        nr = rows // 4
        gy = self.project(kind, planes, nr, cols, x.contiguous())
        self.stripe_event.record()
        queued = perf_counter_ns()
        if self.stripe_mode == "serial":
            self.stripe_event.synchronize()
        pending = not self.stripe_event.query()
        begin = perf_counter_ns()
        out = self.dot(kind, host, rows - nr, cols, vec, self.mode)
        computed = perf_counter_ns()
        done = self.stripe_event.query()
        cy = torch.from_numpy(out).to(x.device).reshape(*x.shape[:-1], -1)
        y = torch.cat((gy, cy), dim=-1)
        size = sum(map(len, gpu))
        self.host_calls.append([key, vec.nbytes, out.nbytes, copied-start, computed-begin, perf_counter_ns()-computed])
        self.stripes.append([key, nr, rows-nr, size, pending, done, queued-copied, begin-queued])
        self.transfers.append(key)
        self.traffic.append([key, len(parts), 0, size])
        self.sources.append("ram")
        return y

    def stats(self):
        return dict(super().stats(), stripe_mode=self.stripe_mode, stripes=self.stripes.copy())
