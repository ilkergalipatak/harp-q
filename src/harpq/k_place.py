"""Frozen dense-layout alternative: maximize attention bytes on GPU at exact old payload costs."""
from functools import reduce
from math import gcd
import re


def attention_layout(costs,base):
    if not costs or set(costs)!=set(base) or set(base.values())!={"ram","gpu"}:
        raise ValueError("requires a fully placed two-tier model")
    for n,v in costs.items():
        if (not re.fullmatch(r"blk\.\d+\.(attn_(q|k|v|output)|ffn_(down|up|gate))\.weight",n)
                or type(v)!=int or v<=0):raise ValueError("invalid dense payload")
    unit=reduce(gcd,costs.values())
    budget=sum(v for n,v in costs.items() if base[n]=="gpu")//unit
    if budget>262144 or len(costs)>1024:raise ValueError("unsupported exact placement geometry")
    mask=(1<<(budget+1))-1
    def table(names):
        history=[1]
        for n in names:
            w=costs[n]//unit
            prev=history[-1]
            history.append(prev|((prev<<w)&mask) if w<=budget else prev)
        return history
    def possible(bits,k):return bool(bits & (1<<k))
    a,f=([n for n in sorted(costs) if marker in n] for marker in (".attn_",".ffn_"))
    ah,fh=table(a),table(f)
    amount=next(k for k in range(min(budget,sum(costs[n] for n in a)//unit),-1,-1)
                if possible(ah[-1],k) and possible(fh[-1],budget-k))
    out=dict.fromkeys(costs,"ram")
    for names,h,remaining in ((a,ah,amount),(f,fh,budget-amount)):
        for i in reversed(range(len(names))):
            if not possible(h[i],remaining):
                n=names[i];out[n]="gpu";remaining-=costs[n]//unit
        if remaining:raise ArithmeticError("impossible placement traceback")
    return out
