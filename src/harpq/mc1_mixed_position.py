"""A late lane may share a weight without sharing its attention position or history."""
from .mc1_delayed import LateLanes
from .two_ready import Lanes

SCREEN='0604795d3556db24e612b8aafeb3f3b8f8622cc9de43858cae2b6e70f60b8947'


def check_layers(rows,widths,ends):
    if (len(widths)!=2 or len(ends)!=2 or any(w<=0 or end<w for w,end in zip(widths,ends))
            or rows!=[[[w,end-w,end] for w,end in zip(widths,ends)]]*32):
        raise ValueError('incorrect physical query, historical KV or attended key length')


class MixedPosition(LateLanes):
    def next(self,policy):
        if self.prompts[1] is None:
            return super().next(policy)
        return Lanes.next(self,policy)
