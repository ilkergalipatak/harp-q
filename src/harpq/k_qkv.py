"""Dense attention grouping guards; no I/O, placement decision or persistent activation cache."""
from collections import deque
import re


def triplet(key,host):
    m=re.fullmatch(r"(blk\.\d+\.attn_)[qkv]\.weight",key)
    if not m:return ()
    keys=tuple(m[1]+role+".weight" for role in "qkv")
    return keys if all(n in host for n in keys) else ()


def rotary_rows(role,y):
    if role=="v":return y
    if role not in ("q","k") or y.ndim!=1 or y.size%128:raise ValueError("invalid rotary layout")
    return y.reshape(-1,64,2).transpose(0,2,1).reshape(-1)


class OrderedResults:
    def __init__(self,width=3):
        self.width=width
        self.items=deque()
        self.input=None

    def require_empty(self):
        if self.items:raise ValueError("incomplete attention group")

    def begin(self,x,keys,values):
        self.require_empty()
        if len(keys)!=self.width or len(set(keys))!=self.width or len(values)!=self.width:raise ValueError("invalid projection group")
        self.items.extend(zip(keys,values))
        self.input=x

    def take(self,x,key):
        if not self.items or self.items[0][0]!=key or x is not self.input:
            raise ValueError("attention input or order changed")
        _,v=self.items.popleft()
        if not self.items:self.input=None
        return v
