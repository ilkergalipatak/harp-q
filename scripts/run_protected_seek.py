"""Same-input physical control: a bank that prebundles high endpoints for some groups."""
import json
import os
from pathlib import Path
import sys

from protected_seek import verify_seek_reads
from run_middle_seekable import SEEK, Seek, HDR, pad, decode_static, native_even
from run_protected_jit import (CAPTURE, FIT, GPU, POS, QUOTAS, LayerBuyer, ZERO, cgroup, check_idle,
    checked, decode_mid, decode_parent, device, digest, expand, gpu_lock, guard, inputs, np,
    pin_tensor, pinned, product, read_bytes, serve_layer, sha256, torch, verify_cuda_mask, write_json)


class SeekPaid:
    def __init__(self, bank):
        self.b = bank
        self.h2d = 0

    def upload(self, data):
        self.h2d += len(data)
        return device(data)

    def low(self, k, x):
        b = self.b
        i = k//14
        raw = b.extent(k,0)
        if b.mask[k]:
            data,n,pin = b.inner(k,3,raw,ZERO)
            v = self.upload(checked(decode_static(data,k,b.flag[i],b.codec),n,pin))
            low = (expand(v[:2621440],b.mu[i],b.flags[i]) if i%2 else native_even(v,b.flags[i],False))
            return (v,None,None,None), product(x,low)
        end = pad(HDR.size + HDR.unpack_from(raw)[4])
        if not 0 < end <= len(raw) or (end == len(raw)) != bool(i%2):
            raise ValueError("wrong seekable base boundary")
        fp = raw[:end]
        data,n,pin = b.inner(k,0,fp,ZERO)
        host = checked(decode_parent(data,b.codec),n,pin)
        v = self.upload(host)
        dep, mid = sha256(fp).digest(), None
        if i%2 == 0:
            fm = raw[end:]
            data,n,pin = b.inner(k,1,fm,dep)
            mid = self.upload(checked(decode_mid(data,host,b.codec),n,pin))
            dep, host = sha256(fm).digest(), None
        return (v,mid,dep,host), product(x,expand(v,b.mu[i],b.flags[i],mid))

    def high(self, k, ticket, x):
        b = self.b
        i = k//14
        v,mid,dep,host = ticket
        if b.mask[k]:
            w = (expand(v[:2621440],b.mu[i],b.flags[i],v[2621440:]) if i%2
                 else native_even(v,b.flags[i],True))
        else:
            data,n,pin = b.inner(k,1 if i%2 else 2,b.extent(k,1),dep)
            tail = None
            if i%2:
                mid = self.upload(checked(decode_mid(data,host,b.codec),n,pin))
            else:
                if data[:1] != bytes(1):
                    raise ValueError("wrong tail mode")
                tail = self.upload(checked(data[1:],n,pin))
            w = expand(v,b.mu[i],b.flags[i],mid,tail)
        return product(x,w)


def run(out, history, reference):
    fit, acts = inputs(out)
    allowed, opened = guard(Path("seekable").glob("*.pack"))
    bank = Seek("seekable")
    masks, products, records, traces = [], [], [], []
    try:
        for t,pos in enumerate(POS):
            buyer = LayerBuyer(*fit, QUOTAS, 1)
            reader = SeekPaid(bank)
            bank.trace.clear()
            before, g0 = bank.paid, read_bytes()
            bank.start(t)
            picks, ys = [], []
            for i, layer in enumerate(acts):
                x = layer[t:t+1]
                m,y = serve_layer(i,14,lambda k:reader.low(k,x),
                    lambda z:z.double().square().sum().item(),buyer.commit,
                    lambda k,ticket:reader.high(k,ticket,x))
                picks.append(m)
                ys.append([pin_tensor(v) for v in y])
            buyer.finish()
            torch.cuda.synchronize()
            guest = read_bytes()-g0
            m = np.stack(picks)
            trace = [r[1:] for r in bank.trace]
            bill = verify_seek_reads(m,bank.mask.reshape(m.shape),trace,bank.index,bank.idxsize,QUOTAS)
            if bill["total"] != bank.paid-before or guest < bill["total"] or bank.cache:
                raise ValueError("unaccounted seekable demand")
            traces.append(trace)
            masks.append(m)
            products.append(ys)
            records.append(dict(pos=pos,bill=bill,weight_h2d=reader.h2d,guest=guest))
            print("verified seek request",pos,bill,flush=True)
    finally:
        bank.close()
    if opened != allowed:
        raise ValueError("unverified bank source")
    # Neither decisions nor computations above have access to the split reader's result.
    cert = json.loads(pinned(history/"oracle.json",reference))
    if cert["checked_products"] != 4*448 or cert["fit"] != FIT or cert["capture"] != CAPTURE:
        raise ValueError("missing independent native endpoint certification")
    split = json.loads(pinned(history/"serve.json",cert["serve"]))
    for m,ys,rec,r in zip(masks,products,records,split["records"],strict=True):
        if rec["pos"] != r["pos"] or not np.array_equal(m,r["mask"]) or ys != r["products"]:
            raise ValueError("different paid mask or consumed output at same position")
        rec.update(split_file=r["bill"]["total"],split_h2d=sum(r["weight_h2d"]))
    write_json(out/"seek-reads.json",traces)
    return dict(records=records,trace=digest(out/"seek-reads.json"),bank=SEEK,
                opened=sorted(p.name for p in opened),native_receipt=reference,checked_products=4*448)


if __name__ == "__main__":
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != GPU:
        raise RuntimeError("requires pinned GPU and active checks")
    out = Path(os.environ["OUT"])
    with gpu_lock(GPU), torch.inference_mode():
        cg = cgroup(4)
        verify_cuda_mask(GPU)
        idle = check_idle(GPU)
        torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        r = run(out,Path(sys.argv[1]),sys.argv[2])
        r.update(gpu=GPU,idle=idle,fit=FIT,capture=CAPTURE,scope=cg.name,
                 gpu_reserved=torch.cuda.max_memory_reserved(),host_peak=int((cg/"memory.peak").read_text()),
                 cuda=torch.version.cuda,torch=str(torch.__version__),quality_scored=False)
        write_json(out/"seek.json",r)
