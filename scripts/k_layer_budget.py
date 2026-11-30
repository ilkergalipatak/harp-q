"""Choose a diagnostic llama.cpp layer count without looking at latency or token scores."""
import re
from audit_k_tail import MANIFEST, bounded, need
from harpq.k_resident import cost


def nearest(sizes,target):
    if not sizes or type(target)is not int or target<=0 or any(type(n)is not int or n<=0 for n in sizes):
        raise ValueError("invalid layer payload or target")
    choices=[(0,0)]
    for n in reversed(sizes):choices.append((len(choices),choices[-1][1]+n))
    return min(choices,key=lambda v:(abs(v[1]-target),v[0]))


def plan(manifest,ref):
    index=bounded(manifest,MANIFEST)["index"]
    size={n:cost(n,m)[1] for n,m in index.items() if n.startswith("blk.")}
    need(len(size)==224 and set(ref["slots"])==set(size),"incomplete full-residency inventory")
    by_layer=[sum(v for n,v in size.items() if n.startswith(f"blk.{i}.")) for i in range(32)]
    need(sum(by_layer)==sum(size.values()),"lost decoder layer")
    kept=sum(v for n,v in size.items() if ref["slots"][n]=="gpu")
    near,payload=nearest(by_layer,kept)
    cpu={v[0] for v in ref["steps"][1]["scope"]["transfer"]["host"]}
    gpu=set(ref["steps"][1]["scope"]["fused"])
    need(len(cpu)==80 and len(gpu)==144 and not cpu&gpu and cpu|gpu==size.keys(),"unmatched compute placement")
    return dict(target=kept,near=near,near_bytes=payload,primary_bytes=sum(by_layer[-14:]),
                harp_host_dot=sum(size[n] for n in cpu),harp_gpu_dot=sum(size[n] for n in gpu),
                decoder=sum(by_layer))


def verify_assignment(stderr,count):
    rows=re.findall(r"^load_tensors: layer\s+(\d+) assigned to device (\S+), is_swa = 0$",stderr,re.M)
    expected=[(str(i),"CUDA0" if 32-count<=i<32 else "CPU") for i in range(33)]
    need(rows==expected and f"load_tensors: offloaded {count}/33 layers to GPU" in stderr.splitlines(),
         "layer assignments not witnessed")


def design():
    modes=("plain","primary","near")
    for rep in (0,1):
        for i,(row,h) in enumerate(((1,"own"),(3,"common"))):
            order=modes[i:]+modes[:i]
            for m in (order if rep==0 else reversed(order)):
                yield f"u{rep}-g4-r{row}-{h}-{m}",f"w{rep}-g4-r{row}-{h}-packet",row,h,m
