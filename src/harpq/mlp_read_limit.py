"""Experimental Mistral-only split, payable only when the ordinary full W6 quote fits."""
from contextlib import contextmanager
from types import MappingProxyType

from .forward_read_limit import ForwardReadLimit, check_layer_profile
from .mistral_spec import names
from .repaired_envelope import PACKAGE

# Verified physical stage lengths for this one immutable package, not a model-size estimate.
STAGE=1897922560
SAVED=32*(16056320-15728640)
PREFIXES=MappingProxyType({n:2 if n.endswith('.gate_proj') else 4 if n.endswith('.down_proj') else 3
                           for n in names(True)[0]})


def check_down_profile(a,cohort):
    """Public opt-in: do not silently extrapolate the two measured placements."""
    if getattr(a,'second_stage_ram',False) and not getattr(a,'redistribute_mlp_w6',False):
        raise ValueError('second-stage RAM requires the verified redistribute-mlp-w6 profile')
    check_layer_profile(a,cohort=cohort,bounded_history=getattr(a,'second_stage_ram',False))
    if (a.prefix!=2 or a.aligned_read_budget_bytes!=4<<30 or a.budget is not None
            or tuple(a.cache_mib or ()) not in ((1152,256),(1152,1280))
            or not getattr(a,'compact_ram',False) or not getattr(a,'stream_output_head',None)
            or getattr(a,'spread_w6_layers',False)):
        raise ValueError('MLP W6 redistribution requires the 4 GiB joint read limit, streamed head, '
                         'compact cache 1152/256 or 1152/1280 MiB and no layer spreading')


@contextmanager
def _split(state):
    if hasattr(state,'matrix_prefixes'):raise RuntimeError('nested projection precision override')
    state.matrix_prefixes=PREFIXES
    try:yield
    finally:del state.matrix_prefixes


class DownReadLimit(ForwardReadLimit):
    def __init__(self,limit,package_sha,*,second_ram=False):
        if package_sha!=PACKAGE:raise ValueError('split quote requires the sealed repaired package')
        super().__init__(limit,(2,3))
        self.second_ram=second_ram

    def stable_for_draft(self,session):
        # Each pinned 16 KiB row occupies at most five 4 KiB pages. From one
        # through four columns the entire authenticated head is paid just once.
        if not self.second_ram or not self.steps:return False
        last=self.steps[-1];q=last['quotes'];head=32000*4096*2
        if (last['fallback_projections'] or 'row_io' not in last or last.get('head_io',{}).get('charged')!=head
                or len(q)!=4 or q!=list(session.aligned_read_quotes())):return False
        def ordinary(rows):
            return next((p for p in self.prefixes if q[p-1]+head+rows<=self.limit),None)
        # The ordinary choice gates the MLP split, not the slightly cheaper
        # resulting split. Never merge positions across an admission boundary.
        expected=3 if last.get('policy')=='gate4_up6_down8' else last['prefix']
        return expected in (2,3) and expected==ordinary(0)==ordinary(4*5*4096)

    def _admit(self,costs,combined,state):
        # All compared schedules include W4. Only its increment may carry second-stage credit.
        diffs=[b-a for a,b in zip(costs,costs[1:])]
        if (not 1<=len(costs)<=4 or any(d!=STAGE for d in diffs[1:]) or diffs and
            (not 0<=diffs[0]<=STAGE or diffs[0]%4096 or (not self.second_ram and diffs[0]!=STAGE))):
            raise ValueError('unexpected native residual cost')
        charge,choice,scope=super()._admit(costs,combined,state)
        if choice['prefix']!=3 or len(costs)<4:
            return charge,choice,scope
        return charge-SAVED,dict(prefix=None,policy='gate4_up6_down8',ordinary_packet_quote=charge),_split(state)
