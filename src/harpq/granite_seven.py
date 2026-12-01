"""Frozen sampling unit and period order for the Granite follow-up clock."""
from .granite_live_ready import clock_job

EXE={"tight":"73cb607b1a1c06b06f26f1b91a7a7c4a351df91ed3aaa728157784e3ed5bf122",
     "wide":"ffb50784f3ca63c4ef43c2b1d0d0cf9d59b1bee7196e754dc6b90440f81dbbcd"}

def pair_view(prompts,h):
    if type(h)!=int or h not in range(1,8) or len(prompts)!=16:raise ValueError("wrong replication pair/panel")
    return prompts[2*h:2*h+2],h//4,2+2*(h%4)

def jobs(clock):
    for i in (range(4) if clock else [None]):
        for h in (range(7,0,-1) if i in (1,3) else range(1,8)):
            for b in (("wide","tight") if (h+(i or 0))%2 else ("tight","wide")):
                arm,rev=clock_job(b,i) if clock else ("paired",False)
                yield h,b,i,arm,rev

def tag(h,arm,i):
    return (f"h{h}-" if h else "")+(arm if i is None else f"p{i}-{arm}")
