"""Cross-trace, same-layer opportunity; never convert its estimate to a speed claim."""
def cost(records,request_ns,worse_p95,*,layers=32):
    if request_ns<=0 or len(records)!=layers:raise ValueError('incomplete history')
    total=service=matched=prev=0
    for i,(l,dt,a,b,owned) in enumerate(records):
        if i!=l or dt<=0 or not prev<=a<b or type(owned)!=bool:
            raise ValueError('wrong layer or overlapping windows')
        prev=b;total+=min(b-a,dt);service+=dt;matched+=owned
    return dict(cover_ns=total,service_ns=service,owned=matched,five_pct_ns=request_ns/20,
                qualifies=matched==layers and total>request_ns/20 and not worse_p95)
