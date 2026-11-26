"""A Mixtral expert linear driven only by already-routed CUDA activations."""
import torch
from contextlib import ExitStack

from .routed_experts import expert_spans
from .streamed_tinyllama import PacketLinear


class GuardedMixtralMoE(torch.nn.Module):
    """Optional single-token admission guard; delegate routing, arithmetic and accumulation to HF."""
    def __init__(self,moe,sessions):
        super().__init__();self.moe=moe;self.sessions=sessions;self.decisions=0
        if moe.num_experts!=8 or moe.top_k!=2:raise ValueError('expected Mixtral top-2 of 8')

    def forward(self,hidden):
        if self.moe.training or not torch.is_inference_mode_enabled():
            raise RuntimeError('expert guarding requires inference')
        if hidden.ndim!=3 or hidden.shape[:2]!=(1,1):
            return self.moe(hidden)  # grouped prefill can exceed the two-session bound
        before=self.decisions
        with ExitStack() as stack:
            def observe(_gate,_inputs,logits):
                if logits.shape!=(1,8) or not logits.is_cuda or logits.dtype!=torch.float32:
                    raise ValueError('unexpected single-token gate')
                # Same softmax/topk as the pinned Mixtral implementation; no activation moves to host.
                ids=logits.softmax(1,dtype=torch.float32).topk(2,dim=-1).indices[0].tolist()
                stack.enter_context(self.sessions.protect_current(ids))
                self.decisions+=1
            stack.callback(self.moe.gate.register_forward_hook(observe).remove)
            output=self.moe(hidden)
            if self.decisions!=before+1:raise RuntimeError('missing single-token gate decision')
            return output


class RoutedPacketLinear(torch.nn.Module):
    def __init__(self, name, rows, cols, owner):
        super().__init__()
        self.packet = PacketLinear(name, rows, cols, owner)

    def forward(self, x):
        p = self.packet
        if (x.ndim != 2 or x.shape[1] != p.cols or not x.is_cuda or
                x.dtype != torch.float32 or x.device.index != p.owner.session.device or
                not torch.is_inference_mode_enabled()):
            raise ValueError('expected routed CUDA FP32 inference rows')
        if not x.shape[0]:
            # Some Transformers versions call all experts even for zero selected tokens.
            return x.new_empty((0,p.rows))
        outputs = []
        for lo,hi in expert_spans(x.shape[0]):
            outputs.append(p(x[lo:hi].contiguous().unsqueeze(0)).squeeze(0))
        return outputs[0] if len(outputs)==1 else torch.cat(outputs,dim=0)
