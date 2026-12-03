"""A complete greedy Mistral request: no teacher inputs, target tokens or future masks."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

from harpq.mistral_spec import PROMPT_IDS
from protected_generation import greedy
from run_online_lease import model, original
from run_protected_jit import (FIT, GPU, QUOTAS, Bank, LayerBuyer, PaidReader, cgroup, check_idle,
    digest, gpu_lock, guard, np, pin_tensor, pinned, read_bytes, serve_layer, torch, verify_cuda_mask,
    verify_reads, write_json)
from run_protected_seek import Seek, SeekPaid, verify_seek_reads

LIMIT = 4


def coefficients():
    directory = Path(os.environ["FITDIR"])
    prior = json.loads(pinned(directory/"fit.json",FIT))
    a = []
    for name in ("gain","energy"):
        path = directory/(name+".npy")
        if digest(path) != prior["arrays"][name]:
            raise ValueError("unrecognized fit")
        a.append(np.load(path,allow_pickle=False))
    return a


class Purchase:
    def __init__(self, fit):
        self.buyer = LayerBuyer(*fit,QUOTAS,1)
        self.masks, self.ins, self.outs = [], [], []

    def record(self, layer, x, m, y):
        if (len(self.masks) != layer or x.shape != (1,1,4096) or y.shape != (1,1,14336)
                or not x.is_cuda or not y.is_cuda or x.dtype != torch.float32 or y.dtype != torch.float32):
            raise ValueError("wrong layer order or projection shape")
        self.masks.append(m.copy())
        self.ins.append(pin_tensor(x))
        self.outs.append(pin_tensor(y))


class PaidMLP(torch.nn.Module):
    """Use the actual normalized hidden state and immediately forward to native down_proj."""
    def __init__(self, i, down, current):
        super().__init__()
        self.i, self.down, self.current = i, down, current

    def forward(self, x):
        p, reader = self.current
        x2 = x.reshape(1,4096)
        high = reader.refined if isinstance(reader,PaidReader) else reader.high
        monitor = getattr(reader,"direct",None)
        commit = p.buyer.commit
        if monitor is not None:
            monitor.begin(self.i)
            def commit(i, energy):
                monitor.finish()
                picks = p.buyer.commit(i,energy)
                monitor.begin(i,picks[0])
                return picks
        m, groups = serve_layer(self.i,14,lambda k:reader.low(k,x2),
                                lambda v:v.double().square().sum().item(),commit,
                                lambda k,ticket:high(k,ticket,x2))
        if monitor is not None:
            monitor.finish()
        prod = torch.cat(groups,dim=-1).reshape(1,1,14336)
        p.record(self.i,x,m,prod)
        return self.down(prod)


def history(kv,n):
    if len(kv.key_cache) != 32 or len(kv.value_cache) != 32:
        raise ValueError("incomplete GPU KV")
    h=sha256()
    for v in list(kv.key_cache)+list(kv.value_cache):
        if not v.is_cuda or v.shape != (1,8,n,128) or not torch.isfinite(v).all():
            raise ValueError("KV did not stay on GPU with the true context")
        h.update(v.contiguous().cpu().numpy())  # Verification copy only, never a backing store.
    return h.hexdigest()


def run(out,arm,io_mode=None):
    common_path = Path(os.environ["TWIN"])/"common.pack"
    native = arm == "native"
    paths = ([Path(os.environ["G"])] if native else list(Path(arm).glob("*.pack")))
    allowed, opened = guard([common_path,*paths])
    def deny_teacher(event,args):
        if event=="open" and isinstance(args[0],(str,bytes)):
            path=Path(os.fsdecode(args[0]))
            if path.suffix in (".bf16",".i64",".parquet") or path.name in ("mask.npy","ids.npy","errors.npy","scores.npy"):
                raise PermissionError("teacher/label/mask artifacts not allowed in generation")
    sys.addaudithook(deny_teacher)
    fit = coefficients()
    b,e,net,state,order = model(None)
    current = []
    bank = None
    monitor = None
    if io_mode is not None and (native or io_mode not in ("single","merged")):
        raise ValueError("live I/O requires a physical bank")
    if native:
        from native_protected_generation import NativeEngine
        state.one_matrix = NativeEngine(e,current,fit)
    else:
        bank = Bank("split") if arm=="split" else Seek("seekable")
        if io_mode is not None:
            from live_direct_bank import LiveDirect
            monitor = LiveDirect(bank,io_mode)
        for i,block in enumerate(net.model.layers):
            block.mlp = PaidMLP(i,block.mlp.down_proj,current)
    expected = order if native else [k for k in order if not k.endswith((".gate_proj",".up_proj"))]
    if len(expected)!=(224 if native else 160) or (b.calls,b.paid)!=(67,182312960):
        raise ValueError("wrong graph or startup cost")
    kv = original.DynamicCache()
    records, traces = [], []
    def step(j,token):
        start = perf_counter_ns()
        cp = b.paid
        p = Purchase(fit)
        current[:] = [p,None]
        state.names.clear()
        guest0 = read_bytes()
        if not native:
            before = bank.paid
            bank.trace.clear()
            if monitor is not None:
                monitor.calls.clear()
                monitor.io_ns = 0
            bank.start(j)
            reader = PaidReader(bank) if arm=="split" else SeekPaid(bank)
            reader.direct = monitor
            current[1] = reader
        y = net(input_ids=torch.tensor([[token]],device="cuda"),use_cache=True,past_key_values=kv)
        torch.cuda.synchronize()
        forward_ns = perf_counter_ns()-start
        guest = read_bytes()-guest0
        if y.past_key_values is not kv or state.names != expected or len(p.masks)!=32:
            raise ValueError("incomplete full decoder traversal")
        p.buyer.finish()
        logits = y.logits[0,-1].contiguous()
        if logits.shape != (32000,) or not torch.isfinite(logits).all():
            raise ValueError("incomplete vocabulary")
        mask = np.stack(p.masks)
        common = b.paid-cp
        if common != (597491712 if j else 2071461888):
            raise ValueError("unexpected common weight traffic")
        cache = e.common.receipt()
        if (cache["packed_cache"],cache["ram_bytes"]) != (1073479680,400490496):
            raise ValueError("unexpected common residency")
        rec = dict(pos=j,input=token,top=int(logits.argmax().item()),context=j+1,
                   logits=pin_tensor(logits),kv=history(kv,j+1),mask=sha256(mask.tobytes()).hexdigest(),
                   inputs=sha256(bytes.fromhex("".join(p.ins))).hexdigest(),
                   products=sha256(bytes.fromhex("".join(p.outs))).hexdigest(),
                   common=common,common_cache=cache,guest=guest)
        if not native:
            trace = [row[1:] for row in bank.trace]
            bill = (verify_reads(mask,trace,bank.index,bank.idxsize,QUOTAS) if arm=="split" else
                verify_seek_reads(mask,bank.mask.reshape(32,14),trace,bank.index,bank.idxsize,QUOTAS))
            if bank.paid-before != bill["total"] or guest < common+bill["total"] or bank.cache:
                raise ValueError("unaccounted request traffic")
            rec.update(gates=bill,gate_h2d=sum(reader.h2d) if arm=="split" else reader.h2d)
            traces.append(trace)
            if monitor is not None:
                if sum(v[2] for v in monitor.calls)!=bill["total"]:
                    raise ValueError("physical and logical traffic differ")
                rec.update(direct_calls=list(monitor.calls),io_ns=monitor.io_ns,forward_ns=forward_ns,
                           verified_step_ns=perf_counter_ns()-start)
        records.append(rec)
        print("full forward",arm,j,token,rec["top"],flush=True)
        return rec["top"]
    try:
        tokens = greedy(PROMPT_IDS,LIMIT,step)
        if opened!=allowed:
            raise ValueError("unexpected model sources")
        write_json(out/(arm+"-trace.json"),traces)
        return dict(arm=arm,steps=records,generated=tokens,prompt=PROMPT_IDS,fit=FIT,
                    startup=b.paid-sum(r["common"] for r in records),
                    sources=sorted(p.name for p in opened),trace=digest(out/(arm+"-trace.json")),
                    quality_scored=False)
    finally:
        b.close()
        if monitor is not None:
            monitor.close()
        if bank is not None:
            bank.close()


if __name__=="__main__":
    arm = sys.argv[1]
    if arm not in ("split","seekable","native") or not __debug__ or os.environ["CUDA_VISIBLE_DEVICES"]!=GPU:
        raise ValueError("invalid setup")
    out = Path(os.environ["OUT"])
    with gpu_lock(GPU), torch.inference_mode():
        cg=cgroup(4)
        verify_cuda_mask(GPU)
        idle=check_idle(GPU)
        torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
        mode=os.getenv("HARPQ_LIVE_IO")
        rec=run(out,arm,mode)
        if mode is not None:
            rec["io_mode"]=mode
        rec.update(gpu=GPU,idle=idle,cuda=torch.version.cuda,torch=str(torch.__version__),scope=cg.name,
                   host_peak=int((cg/"memory.peak").read_text()),gpu_reserved=torch.cuda.max_memory_reserved())
        write_json(out/(arm+".json"),rec)
