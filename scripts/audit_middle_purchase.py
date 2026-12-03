"""Audit the sealed decisions, relative projection SSE, and nine-forward storage ledger."""
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
from middle_purchase import pick, fit_fixed, unpaid, byte_range
from middle_dual import fixed_dual


def checked(path, pin):
    data=path.read_bytes()
    if sha256(data).hexdigest()!=pin: raise ValueError(f"wrong {path.name}")
    return json.loads(data)


def array(name, pin):
    assert sha256(Path(name).read_bytes()).hexdigest()==pin
    return np.load(name, allow_pickle=False)


def prices():
    census=checked(Path("../census.json"),"19c4033aa9f5cc26dfb065e00972014fc08e7ea3115210e2d9174c725689eab0")
    f=checked(Path("../frontier.json"),"a27c66343483f89bb53d97be8b4ad0dbc260aa26eeb76aa92040169cccefe52d")
    assert [r["k"] for r in census["records"]]==list(range(448))
    p,m,t,s=np.array([r["lengths"] for r in census["records"]],dtype="i8").reshape(32,14,4).transpose(2,0,1)
    even=(np.arange(32)%2==0)[:,None]
    assert np.array_equal(t>0,np.broadcast_to(even,(32,14)))
    extra=np.where(even,t,m)
    lo,hi=byte_range(f["full"],extra,7,5)
    return dict(stock=census["price"]["den"],flat=f["optimized"]["static"],full=f["full"],
                request_range=[lo,hi]),extra,s,np.where(even,p+m,p)


def audit():
    p=checked(Path("policy.json"),os.environ["POLICY_PIN"])
    o=checked(Path("error.json"),os.environ["ERROR_PIN"])
    assert o["policy"]==os.environ["POLICY_PIN"] and o["scope"]!=p["scope"]
    for v,n in ((p,[448,224,0]),(o,[448,448,224])):
        assert v["stage_reads"]==n and v["direct_bytes"]==sum(a*b for a,b in zip(n,(2621440,1114112,983040)))
        assert v["gpu"]=="GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"
        assert 0<v["host_peak"]<=4<<30 and 0<v["allocated_peak"]<=8<<30
        ev=dict(l.split() for l in v["events"].splitlines())
        assert ev["oom_kill"]==ev["oom"]=="0"
    assert o["native_stripe_endpoint_checks"]==128
    sco=array("scores.npy",p["scores"]);mask=array("choices.npy",p["choices"])
    err=array("errors.npy",o["errors"])
    assert err.shape==sco.shape==mask.shape==(32,2048,14) and np.isfinite(err).all() and err.min()>=0
    assert np.array_equal(pick(sco,7),mask)
    fit=np.stack([fit_fixed(a[:1024],7) for a in err])
    hold=err[:,1024:];dyn=mask[:,1024:];oracle=pick(hold,7)
    stride=((np.indices((32,14)).sum(0)%2)==0)
    almost=np.broadcast_to(np.arange(32)[:,None]%2==1,fit.shape)
    masks={"dynamic":dyn,"fitted":fit[:,None],"alternating":stride[:,None],
           "oracle":oracle,"old_all_middle":almost[:,None]}
    e={k:unpaid(hold,v) for k,v in masks.items()}
    assert all((e[k]>=e["oracle"]-1e-8).all() for k in ("dynamic","fitted","alternating"))
    wire,extra,s,small=prices();lo,hi=wire["request_range"]
    per={}
    for k,v in masks.items():
        # Marginal low-call rates projected on the fixed five-low/four-high
        # schedule, not actual batched-prefill reads or a causal decode trace.
        bill=wire["full"]-5*(~v*extra[:,None]).sum((0,2))
        per[k]=float(bill.mean())
        if k!="old_all_middle": assert lo<=bill.min()<=bill.max()<=hi
    fixed_bill,extra_storage=fixed_dual(wire["flat"],s,small,fit,5)
    a,b=e["dynamic"],e["fitted"]
    ratio=lambda x,y:float(1-x.sum()/y.sum())
    halves=[ratio(a[:,j:j+512],b[:,j:j+512]) for j in (0,512)]
    parity=[ratio(a[j::2],b[j::2]) for j in (0,1)]
    # A dynamic choice differs from the *entire* fixed mask at a given layer/position.
    return dict(wire=wire,marginal_bills=per,fixed_dual_bill=fixed_bill,extra_static_pack_bytes=extra_storage,
                pooled_sse={k:float(v.sum()) for k,v in e.items()},gain=ratio(a,b),halves=halves,parity=parity,
                changed_layer_positions=int(np.any(dyn!=fit[:,None],axis=2).sum()),
                total_layer_positions=32*1024,quality_screen_pass=bool(min(halves)>=.05 and min(parity)>=0),
                all_masks_byte_screen=bool(hi*100<=95*min(wire["stock"],wire["flat"])),
                source_reads=[p["stage_reads"],o["stage_reads"]],native_checks=o["native_stripe_endpoint_checks"])


if __name__=="__main__":
    if not __debug__: raise RuntimeError("evidence requires checks")
    import sys
    print(json.dumps(prices()[0] if sys.argv[1:]==["price"] else audit(),sort_keys=True,allow_nan=False))
