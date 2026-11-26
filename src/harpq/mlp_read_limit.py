"""Experimental Mistral-only split, payable only when the ordinary full W6 quote fits."""
from contextlib import contextmanager
from types import MappingProxyType

from .forward_read_limit import ForwardReadLimit
from .mistral_spec import names
from .repaired_envelope import PACKAGE

# Verified physical stage lengths for this one immutable package, not a model-size estimate.
STAGE=1897922560
SAVED=32*(16056320-15728640)
PREFIXES=MappingProxyType({n:2 if n.endswith('.gate_proj') else 4 if n.endswith('.down_proj') else 3
                           for n in names(True)[0]})


@contextmanager
def _split(state):
    if hasattr(state,'matrix_prefixes'):raise RuntimeError('nested projection precision override')
    state.matrix_prefixes=PREFIXES
    try:yield
    finally:del state.matrix_prefixes


class DownReadLimit(ForwardReadLimit):
    def __init__(self,limit,package_sha):
        if package_sha!=PACKAGE:raise ValueError('split quote requires the sealed repaired package')
        super().__init__(limit,(2,3))

    def stable_for_draft(self,session):
        return False

    def _admit(self,costs,combined,state):
        # Native quotes are supported only for zero cache or verified base-only retention.
        if not 1<=len(costs)<=4 or any(b-a!=STAGE for a,b in zip(costs,costs[1:])):
            raise ValueError('unexpected native residual cost')
        charge,choice,scope=super()._admit(costs,combined,state)
        if choice['prefix']!=3 or len(costs)<4:
            return charge,choice,scope
        return charge-SAVED,dict(prefix=None,policy='gate4_up6_down8',ordinary_packet_quote=charge),_split(state)
