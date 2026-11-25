"""Optional batch-one prompt controller for the Mistral research adapter, never a default."""
from contextlib import contextmanager
import math
import torch
from .mistral_mixed import block_schedule
from .mistral_signal import MID,STRIDE,WARM,choose


def token_signal(h):
    z=h.double()
    return z.abs().amax(-1)/z.square().mean(-1).sqrt()


class CausalPromptPolicy:
    """One latch per request; reset alongside GPU KV, not when the weight cache warms."""
    def __init__(self,rule):
        if (rule['low'] not in ('mid','stride') or rule['high'] not in ('mid','stride')
                or (rule['cut'] is None and rule['low']!=rule['high'])
                or (rule['cut'] is not None and not math.isfinite(rule['cut']))):
            raise ValueError('invalid prompt rule')
        self.rule=dict(rule);self.active=False;self.reset()

    def reset(self):
        if self.active:raise RuntimeError('cannot reset during a forward')
        self.steps=0;self.feature_reads=0;self.feature=None;self._samples=[];self._next='w4'

    def next_rows(self,remaining,limit=8):
        """Only expose positions whose precision is already known before this forward."""
        if type(remaining) is not int or remaining<1 or type(limit) is not int or not 1<=limit<=8:
            raise ValueError('invalid prefill window')
        n=min(remaining,limit)
        return min(n,WARM-self.steps) if self.steps<WARM else n

    @contextmanager
    def step(self,layers,state,*,rows=1):
        if self.active or not torch.is_inference_mode_enabled():raise RuntimeError('invalid prompt step')
        if self.next_rows(rows)!=rows:raise ValueError('cannot cross a pending prompt decision')
        arm=self._next;pending=[];self.active=True
        def capture(module,args,out):
            h=out[0] if isinstance(out,tuple) else out
            if pending or h.ndim!=3 or h.shape[:2]!=(1,rows) or not h.is_cuda or h.dtype!=torch.float32:
                raise ValueError('expected one GPU signal per scheduled prompt token')
            pending.append(token_signal(h).reshape(rows))
        try:
            with block_schedule(layers,state,{'w4':(),'mid':MID,'stride':STRIDE}[arm]):
                hook=layers[1].register_forward_hook(capture) if self.steps<WARM else None
                try:yield arm
                finally:
                    if hook is not None:hook.remove()
            if self.steps<WARM:
                if len(pending)!=1:raise ValueError('missing block 1 observation')
                if self.steps+rows==WARM:
                    # The eighth token is complete. Weight by tokens, not by number of forwards.
                    value=torch.cat([*self._samples,*pending]).mean().item()
                    self._next=choose(self.rule,value);self.feature=value;self.feature_reads+=1
                    self._samples.clear()
                else:self._samples.extend(pending)
            self.steps+=rows
        finally:self.active=False
